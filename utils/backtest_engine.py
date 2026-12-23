"""
utils/backtest_engine.py
─────────────────────────
Walk-forward backtest — fully synced with scanner via scoring_core.compute_bar().

v4 changes:
  - PERF-1/2: Replaced per-symbol Ticker.history() with yf.download() batch fetch
    (same approach as scanner_engine). All data pre-fetched before worker threads
    start — threads do zero network I/O, only CPU scoring work.
  - PERF-3: Symbol deduplication before fetch.
  - PERF-4: Nifty cached with @st.cache_data(ttl=3600).
  - PERF-5: simulate_trades inner loop vectorized with numpy where possible.
  - BUG-1: Gap-up T1/T2 check on entry bar open.
  - BUG-2: blocked_until uses strict < comparison.
  - BUG-3: SL/target conflict resolved by comparing gap distances, not abs() tie.
  - BUG-5: compute_stats column existence checked properly.
  - LOGIC-1: Min 3-bar cooldown between signals on same symbol.
  - UX-1: Elite tier cumulative PnL overlay added in page.
  - UX-2/3/5: Fixed in page (elite gold row, default symbols, IST filename).
"""

import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
import yfinance as yf
import streamlit as st
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
import time
import threading
import logging

_log = logging.getLogger(__name__)

from utils.scanner_engine import _strip_tz, nifty_regime, nifty_regime_series, ema, yf_download_with_retry
from utils.settings_defaults import DEFAULTS
from utils.decision_engine import _extension as _ext_fn
from utils.conviction_score_v1 import (
    compute_conviction_v4, classify_tier_v4, _classify_v4,
    gate_scores_with_experimental_modifier,
)
from utils.scoring_core   import ScoringParams, IndicatorArrays, build_indicators, compute_bar
from utils.adaptive_target_engine import AdaptiveTargetParams, compute_adaptive_targets, check_momentum_exit, target_category, compute_traded_geometry
from utils.trade_levels import evaluate_bar_crossing, LevelCheck
from utils.structural_levels import structural_ceiling
from utils.regime_engine  import (
    build_regime_context, RegimeContext,
    build_regime_context_series,
    bar_result_to_row, compute_composite, _classify_tier,
)

_BT_BATCH_SIZE = 50   # symbols per yf.download() call


# ══════════════════════════════════════════════════════════════════
#  DATA FETCH  — batch download, no per-symbol HTTP
# ══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_bt_batch(symbols: tuple, years: int = 3) -> dict:
    """
    Batch-download OHLCV for a chunk of symbols using yf.download().
    Returns {symbol: DataFrame} for all symbols with sufficient history.
    Same pattern as scanner_engine.fetch_batch_ohlcv() but with a longer
    look-back window for backtesting.
    """
    if not symbols:
        return {}
    end   = datetime.now(timezone.utc) + timedelta(days=1)
    start = end - timedelta(days=years * 365 + 10)

    # Idempotent: a symbol that already carries ".NS" must not become
    # "X.NS.NS" (silent 404s, empty frame, then a pointless retry cooldown).
    tickers = [s if str(s).upper().endswith(".NS") else f"{s}.NS" for s in symbols]
    raw = yf_download_with_retry(
        tickers,
        start       = start.strftime("%Y-%m-%d"),
        end         = end.strftime("%Y-%m-%d"),
        interval    = "1d",
        auto_adjust = True,
        group_by    = "ticker",
        threads     = True,
        progress    = False,
    )
    if raw.empty:
        return {}

    result = {}
    single = len(tickers) == 1
    for sym, ticker in zip(symbols, tickers):
        try:
            df = raw if single else raw[ticker]
            df = df.dropna(how="all")
            if df.empty or len(df) < 210:
                continue
            df.index   = _strip_tz(pd.to_datetime(df.index))
            df.columns = [c.lower() for c in df.columns]
            result[sym] = df[["open", "high", "low", "close", "volume"]]
        except Exception:
            continue
    return result


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_bt_nifty(years: int = 3, source: str = "yfinance") -> pd.Series:
    """
    Fetch Nifty 50 for the backtest window. Cached 1h — backtest data is
    historical.

    2026-07-17: added `source`, mirroring scanner_engine.fetch_nifty() —
    Relative Strength/regime must use the same provider as the stock data
    being backtested. Defaults to "yfinance" so existing callers are
    unaffected; run_backtest() passes through whatever the Scanner Data
    Source setting resolved to for this run.
    """
    if source == "upstox":
        try:
            from utils.upstox_client import fetch_index_ohlcv_upstox
            _period = "5y" if years >= 5 else ("2y" if years >= 2 else "1y")
            df = fetch_index_ohlcv_upstox("NIFTY", _period)
            if not df.empty:
                return df["close"].rename("nifty")
        except Exception:
            pass
        # fall through to yfinance below
    try:
        end   = datetime.now(timezone.utc) + timedelta(days=1)
        start = end - timedelta(days=years * 365 + 10)
        ndf   = yf.Ticker("^NSEI").history(
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True,
        )
        nifty = pd.Series(ndf["Close"].values,
                          index=_strip_tz(pd.to_datetime(ndf.index)))
        return nifty
    except Exception:
        return pd.Series(dtype=float)


def fetch_all_bt_data(symbols: list, years: int = 3, progress_cb=None,
                       source: str = "yfinance") -> dict:
    """
    Pre-fetch all backtest data. Called ONCE before spawning workers —
    workers do dict lookups only.

    2026-07-16: back on utils.history_store, now with Supabase disabled
    (see history_store._supabase_storage()) instead of removed outright —
    the Supabase round trip was the actual bottleneck, not the local
    parquet caching. Without any cache a 500-symbol/3-year backtest
    re-downloads everything from scratch on every run; the local tier
    gets same-session reuse back (tail-fetch only) with zero Supabase
    involvement. _fetch_bt_batch/_BT_BATCH_SIZE are kept below for any
    direct callers that want the old uncached behaviour.

    progress_cb(batch_i, n_batches, symbols_so_far): optional, fired after
    each network batch.
    """
    seen   = set()
    unique = [s for s in symbols if not (s in seen or seen.add(s))]

    from utils.history_store import get_history

    def _cb(done, total):
        if progress_cb:
            progress_cb(done, total, done)  # symbols_so_far not tracked mid-batch here

    return get_history(unique, years=float(years), min_bars=210, progress_cb=_cb, source=source)


# ══════════════════════════════════════════════════════════════════
#  SIGNAL GENERATION — delegates 100% to scoring_core.compute_bar
# ══════════════════════════════════════════════════════════════════

def _target_category_for_backtest(leadership: int, conviction: int,
                                   entry_quality: int, extension: int,
                                   thresholds: dict | None = None) -> str:
    """Thin wrapper over utils.adaptive_target_engine.target_category() — the
    single CV4-aligned definition (audit P0 #7, 2026-10-05). Anything reaching
    this has already cleared the admission gate, so the floor tier is "Setup
    Building" (Actionable's base multiples), never "Avoid"."""
    return target_category(leadership, conviction, entry_quality, extension, thresholds)


def generate_signals_historical(
    df:              pd.DataFrame,
    nifty:           pd.Series,
    settings:        dict | None = None,
    cci_len:         int   = 20,
    cci_ob:          int   = 100,
    cci_os:          int   = -100,
    min_score:       int   = 70,
    tier_filter:     str   = "Both",
    buy_type_filter: list  | None = None,
    rs_positive_only: bool = False,
    regime_ctx:      "RegimeContext | None" = None,   # REMOVED for history -- see below
    regime_ctx_series: "pd.Series | None" = None,     # [causal] per-bar RegimeContext
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Walk-forward signal scan over full history.
    Uses compute_bar() — identical to the live scanner's score_stock().
    No scoring logic lives here; this is pure loop + filter.

    Returns
    -------
    signals_df   : pd.DataFrame — one row per admitted signal bar
    rejections_df: pd.DataFrame — one row per bar that was rejected by an
                   admission gate (WEAK_LEADERSHIP, WEAK_CONVICTION,
                   POOR_RR, LOW_ENTRY_QUALITY, etc.)
    """
    if df.empty or len(df) < 210:
        return pd.DataFrame(), pd.DataFrame()

    if regime_ctx is not None:
        # build_regime_context() is a single "whole scan run" object derived
        # from the FINAL Nifty bar plus today's VIX/ADX. Using it to classify
        # historical bars is lookahead. Callers must pass regime_ctx_series
        # (utils.regime_engine.build_regime_context_series) instead.
        raise ValueError(
            "generate_signals_historical(regime_ctx=...) is not causal for "
            "historical bars; pass regime_ctx_series=build_regime_context_series(nifty)"
        )
    _rctx_arr = None
    if regime_ctx_series is not None and len(regime_ctx_series) > 0:
        # as-of alignment: each stock bar takes the context of the latest Nifty
        # bar <= its own date (forward-fill only -- never backwards).
        _rctx_arr = regime_ctx_series.reindex(df.index, method="ffill").to_numpy(dtype=object)

    if settings:
        params    = ScoringParams.from_settings(settings)
        min_score = settings.get("min_score", min_score)
    else:
        params = ScoringParams(cci_len=cci_len, cci_ob=cci_ob, cci_os=cci_os)

    ia      = build_indicators(
        df, nifty, params,
        nifty_regime_series=(settings or {}).get("_nifty_regime_series"),
    )
    signals   = []
    rejections = []   # v10: admission gate rejection log
    last_signal_bar = -999  # LOGIC-1: min cooldown between signals

    # ── CV4/SMC inputs [2026-09-09, SG request: "align backtest with
    # CV4"] ───────────────────────────────────────────────────────────
    # The live Scanner cut over to compute_conviction_v4()/
    # classify_tier_v4() on 2026-09-01 (Phase 7, see scanner_engine.py
    # ~line 2174); this backtest was still admitting on CV3, so it was
    # validating a formula production no longer uses — exactly the same
    # class of drift the 2026-07 CV1 fix already corrected once before.
    #
    # CV4 needs two extra inputs CV3 didn't: an SMCState and a swing
    # label, both per-bar. compute_smc_state()/compute_swing_labels()
    # are computed ONCE over the full history here (they're vectorised
    # and expensive per-call), then indexed per-bar inside the loop.
    #
    # CAUSALITY — this is the part that matters for a backtest: both
    # series are causal by construction (compute_smc_state walks bars
    # forward; causal_pivot_series/compute_swing_labels use only
    # backward-looking pivots + ffill), so element [i] reflects only
    # data available AT bar i. The live Scanner takes [-1] because
    # "now" is its last bar; here we take [i] for the bar being
    # evaluated. Taking [-1] in this loop would leak the future into
    # every historical bar and silently inflate results.
    #
    # Wrapped defensively exactly as the live Scanner wraps it: any
    # failure degrades to None, which compute_conviction_v4() handles
    # as its documented SMC-NEUTRAL path — never an error, never a gate.
    # [2026-12-02] SMC removed from the scores: stamp which CV4 regime produced every
    # row, so a trades CSV is self-describing (no guessing SMC constants afterwards).
    # Same resolver the live Scanner and compute_conviction_v4() use -> parity.
    from utils.conviction_score_v1 import _smc_mode as _cv4_smc_mode
    _bt_smc_scoring, _bt_smc_rescaled = _cv4_smc_mode(settings)
    _bt_smc_states  = None
    _bt_swing_labels = None
    try:
        from utils.smc_engine import compute_smc_state, resolve_conflict_mode
        from utils.swing_structure import compute_swing_labels
        from utils.structural_levels import causal_pivot_series
        _pvt_lb = params.pvt_lb if hasattr(params, "pvt_lb") else 20
        _bt_smc_states = compute_smc_state(
            df, lb=_pvt_lb,
            conflict_mode=resolve_conflict_mode(settings),
        )
        _ph, _pl = causal_pivot_series(df["high"], df["low"], lb=_pvt_lb)
        _swing_df = compute_swing_labels(_ph, _pl)
        _bt_swing_labels = _swing_df["label_ffill"] if len(_swing_df) else None
    except Exception:
        _bt_smc_states  = None
        _bt_swing_labels = None

    # [2026-10-12] OPT-IN live-parity SMC structural gate (default OFF).
    # The live Scanner applies scanner_engine.apply_smc_structural_gate() to
    # final_tier (invalidation -> Skip, zone-failed/ambiguous-conflict ->
    # Watch, wait-for-retest -> Developing); the backtest never did, so that
    # live-default-ON mechanism was unmeasured. detect_order_blocks() returns
    # the freshest unmitigated OB as-of every bar (truncation-invariance is
    # asserted in tests/test_backtest_smc_structural_gate.py), so indexing it
    # at bar i is causal -- same value live sees on its final bar.
    _bt_bull_obs = None
    if bool((settings or {}).get("bt_apply_smc_structural_gate", False)):
        try:
            from utils.smc_engine import detect_order_blocks as _detect_obs
            _bt_bull_obs, _ = _detect_obs(df, lb=(params.pvt_lb if hasattr(params, "pvt_lb") else 20))
        except Exception:
            _bt_bull_obs = None   # fails open, exactly like the live gate

    def _cv4_for_bar(_r, _i):
        """CV4 for bar _i, with that bar's own SMC state/swing label.
        Mirrors scanner_engine.py's live call (thesis_direction="BULLISH"
        — this backtest, like the Live Scanner, is long-only; see
        compute_conviction_v4()'s docstring on that constraint)."""
        _smc = None
        if _bt_smc_states is not None and _i < len(_bt_smc_states):
            _smc = _bt_smc_states[_i]
        _swing = None
        if _bt_swing_labels is not None and _i < len(_bt_swing_labels):
            _swing = _bt_swing_labels.iloc[_i]
        return compute_conviction_v4(
            _r, thesis_direction="BULLISH",
            smc_state=_smc, swing_label=_swing,
            current_price=(_r.entry_ref or _r.entry), settings=settings,
        )

    def _cv5_for_bar(_r, _i):
        """CV5 shadow columns for bar _i; {} unless cv5_shadow_enabled."""
        if not (settings or {}).get("cv5_shadow_enabled"):
            return {}
        try:
            from utils.cv5_shadow import compute_cv5
            _smc = _bt_smc_states[_i] if _bt_smc_states is not None and _i < len(_bt_smc_states) else None
            _swing = (_bt_swing_labels.iloc[_i]
                      if _bt_swing_labels is not None and _i < len(_bt_swing_labels) else None)
            return compute_cv5(ia, _i, _r, smc_state=_smc, swing_label=_swing,
                               pvt_lb=getattr(params, "pvt_lb", 20))
        except Exception:
            _log.exception("cv5 shadow failed at bar %s", _i)
            return {}

    # ── Dispatch state for signal_dispatch mode ───────────────────
    # A single mutable dict shared across all bar iterations for this symbol.
    # compute_bar() updates "dispatch_bar" and "prev_buy_active" in-place.
    # In legacy mode this dict is passed but ignored inside compute_bar().
    _dispatch_state: dict = {"dispatch_bar": 0, "prev_buy_active": False}

    for i in range(210, len(df)):
        r = compute_bar(ia, i, params, dispatch_state=_dispatch_state)
        if r is None:
            continue

        # [Audit P1 #4 -- live/backtest wiring defect] The live Scanner sets
        # r.smc_state BEFORE decision_engine._extension() runs
        # (scanner_engine.score_stock: "r.smc_state = _cv4_smc_state"), and
        # _extension() reads it for the FVG/extension penalty that feeds the
        # target category and the traded R:R below. The backtest never set it,
        # so every historical bar was extension-scored SMC-neutral. SMC state
        # at [i] is verified as-of-bar-i causal (tests/test_backtest_causality).
        if _bt_smc_states is not None and i < len(_bt_smc_states):
            r.smc_state = _bt_smc_states[i]

        # LOGIC-1: enforce minimum 3-bar cooldown between signals on same symbol
        if i - last_signal_bar < 3:
            continue

        # ── ENTRY GATE — strict tier + buy signal required ────────
        if tier_filter == "Elite":
            if not r.elite_tier:
                continue

        elif tier_filter == "Tier 1":
            if not r.tier1_prime:
                continue

        elif tier_filter == "Tier 2":
            if r.tier1_prime:
                continue
            if not (r.tier2_momentum or r.any_buy):
                continue
            allow_cloud = r.above_cloud or (r.inside_cloud and r.norm_score >= 65)
            if r.norm_score < min_score or not allow_cloud:
                continue

        else:  # "Both" — Elite/T1 free; T2 needs buy + score; bare score → skip
            if r.elite_tier or r.tier1_prime:
                pass
            elif r.tier2_momentum or r.any_buy:
                allow_cloud = r.above_cloud or (r.inside_cloud and r.norm_score >= 65)
                if r.norm_score < min_score or not allow_cloud:
                    continue
            else:
                continue

        # ── RS positive filter ────────────────────────────────────
        if rs_positive_only and not r.rs_positive:
            continue

        # ── Regime filter (v8.2) ──────────────────────────────────
        # Mirror the scanner's apply_regime_layer: compute composite score
        # for this bar and classify its regime tier.  Block signals that the
        # regime engine would mark as "Skip" — these are the same signals that
        # the scanner suppresses at live scan time.  Wiring this here ensures
        # backtest population matches scanner population for threshold calibration.
        _ctx_i = _rctx_arr[i] if _rctx_arr is not None else None
        if _ctx_i is not None and not (isinstance(_ctx_i, float) and _ctx_i != _ctx_i):
            _rd              = bar_result_to_row(r)
            _, _, _composite = compute_composite(_rd, _ctx_i.regime, _ctx_i)
            _rtier           = _classify_tier(_rd, _ctx_i.regime, _composite,
                                              _ctx_i.execute_threshold,
                                              force_execute=_ctx_i.force_execute)
            if _rtier == "Skip":
                continue   # regime says avoid — do not create trade signal
        if buy_type_filter and r.buy_type not in buy_type_filter:
            continue

        # ══════════════════════════════════════════════════════════
        #  ADMISSION GATE v13 — hard pre-score filters
        #  These are BINARY rejects; they do not reduce score.
        #  A stock that fails any gate is never added to signals.
        #
        #  Leadership / Conviction / Entry Quality now come from CV1
        #  (utils/conviction_score_v1.py) — the same Quality engine the
        #  live Scanner recommends off of. This backtest previously ran
        #  admission through utils/decision_engine.py's legacy, differently-
        #  weighted _leadership/_conviction/_entry_quality functions, which
        #  meant backtest results validated a formula the Scanner no longer
        #  uses. Risk:Reward is computed here directly from entry/sl/t1/t2
        #  (CV1's entry_quality does not return an RR figure).
        #
        #  FIXED (2026-07): admission now calls classify_tier_v3() /
        #  _classify_v3() directly — the same functions the live Scanner's
        #  Recommendation funnel uses (utils/scanner_engine.py) — instead
        #  of independently re-derived Leadership/Conviction/EntryQuality
        #  floors. The old hardcoded floors here (Leadership>=65,
        #  Conviction>=20, EntryQuality>=60) didn't match classify_tier_v3's
        #  actual floors (Leadership>=40, Conviction>=55, composite>=65) in
        #  either direction — Leadership was stricter, Conviction far more
        #  lenient — so this gate silently validated a different population
        #  than the Scanner actually recommends. _classify_v3's natural
        #  EXECUTE/ELITE is OR'd in too, since that can independently fire
        #  from a Developing base_tier (composite 60-64 band — see
        #  scanner_engine.py's Recommendation funnel for why).
        #
        #  Gate order (cheapest checks first):
        #    1. ATR band / staleness / extension  — field lookups, free
        #    2. CV1 tier admission                 — requires engine call
        #    3. Risk:Reward                        — backtest-specific bar,
        #                                             independent of CV1
        #                                             (classify_tier_v3 has
        #                                             no R:R component)
        #  Engine calls are skipped entirely if an early gate already fires.
        # ══════════════════════════════════════════════════════════
        _rejection_reason: str = ""
        # Diagnostics persisted on every signal/trade row (defaults so rows that
        # are rejected before CV4 runs still carry well-defined values).
        _base_tier:   str = ""
        _natural_cls: str = ""
        _promo_bypass = None

        # ── Gate 1: structural extension / staleness ──────────────
        if r.atr_band == "Extended":
            _rejection_reason = "EXTENDED_ATR"
        elif r.bars_since_setup_actual > 7:
            _rejection_reason = "STALE_SETUP"
        elif r.extension_score_atr >= 2:
            _rejection_reason = "HIGH_EXTENSION_SCORE"

        # ── Gates 2–3: CV4-scored gates (only if gate 1 passed) ────
        # Compute CV4 once; reuse values for signal dict.
        # Initialise here so the rejection-log append below always has values.
        _eq_val, _rr, _ls_val, _cv_val = 0, 0.0, 0, 0
        _cv1 = None
        _exp_admit = False   # admitted only via the experimental CONFLICT modifier
        if not _rejection_reason:
            _cv1    = _cv4_for_bar(r, i)
            _ls_val = _cv1.leadership
            _cv_val = _cv1.conviction
            _eq_val = _cv1.entry_quality

            _entry    = r.entry if r.entry > 0 else 0.0
            _sl       = r.sl    if r.sl    > 0 else 0.0
            _t1       = r.t1    if r.t1    > 0 else 0.0
            _t2       = r.t2    if r.t2    > 0 else 0.0
            _risk_amt = max(_entry - _sl, 0.001)
            _reward   = _t2 - _entry if _t2 > _entry else (_t1 - _entry if _t1 > _entry else 0)
            _rr       = round(_reward / _risk_amt, 2) if _risk_amt > 0 else 0.0
            _rr_fixed = _rr
            # [Audit P0 #3, 2026-10-05] Gate 3 below used to test scoring_core's
            # fixed T2 geometry (R:R >= 3.08 by construction => POOR_RR could
            # never fire), while the trade below is simulated on the ADAPTIVE
            # targets. Gate on the traded geometry instead; fall back to the
            # fixed value only when no valid traded geometry exists (adaptive
            # disabled / entry <= SL), which is then the geometry actually used.
            try:
                _tg = compute_traded_geometry(
                    entry_ref=round(r.entry * 1.005, 2), sl=r.sl,
                    leadership=_ls_val, conviction=_cv_val, entry_quality=_eq_val,
                    extension=_ext_fn(r, settings)[0], trend_age_bars=r.trend_age_bars,
                    extension_score_atr=r.extension_score_atr,
                    ema20_pct_dist=r.ema20_pct_dist, settings=settings or {},
                )
            except Exception:
                _tg = None
            if _tg is not None:
                _rr = _tg.rr_t2

            # Gate 2: admission — same verdict the live Scanner would show.
            # base_tier=="Actionable" is the base funnel's own floor; the
            # natural-score OR covers the band base_tier alone would miss.
            # Thresholds come from the same settings keys the live Scanner
            # passes to classify_tier_v4(), so a backtest run against
            # custom thresholds validates exactly what that configuration
            # would have recommended.
            #
            # [2026-09-09] v3 -> v4. NOTE the funnel shape changed with it:
            # classify_tier_v4() has no "Developing" rung (only Skip/Watch
            # below Actionable — see its docstring), so the v3-era comment
            # about "the Developing-but-natural-EXECUTE/ELITE band" no
            # longer describes a real tier here. The natural-score OR is
            # kept anyway — _classify_v4() can still fire EXECUTE/ELITE
            # independently of base_tier, same structural reason as before.
            _base_tier   = classify_tier_v4(_ls_val, _cv_val, _eq_val, thresholds=settings)
            _natural_cls = _classify_v4(_ls_val, _cv_val, _eq_val, thresholds=settings)
            _raw_below   = (_base_tier != "Actionable"
                            and _natural_cls not in ("EXECUTE", "ELITE"))
            # [2026-09-21] OPT-IN A/B: CONFLICT sweep+break modifier applied
            # to the admission floors. Off unless settings sets both
            # SMC_CONFLICT_SWEEP_BREAK_MODIFIER_ENABLED and
            # ..._GATE_TARGET, so the default path is byte-for-byte the
            # gate above. _exp_admit marks trades that ONLY the modifier
            # let through (raw verdict was BELOW_ACTIONABLE) — that set is
            # the incremental population the A/B is meant to measure.
            if _raw_below and _cv1.experimental_modifier_pts:
                _g_ls, _g_cv, _g_eq = gate_scores_with_experimental_modifier(
                    _ls_val, _cv_val, _eq_val, _cv1.experimental_modifier_pts, settings)
                _adj_base = classify_tier_v4(_g_ls, _g_cv, _g_eq, thresholds=settings)
                _adj_nat  = _classify_v4(_g_ls, _g_cv, _g_eq, thresholds=settings)
                if _adj_base == "Actionable" or _adj_nat in ("EXECUTE", "ELITE"):
                    _raw_below   = False
                    _exp_admit   = True
            if _raw_below:
                _rejection_reason = f"BELOW_ACTIONABLE (base={_base_tier}, natural={_natural_cls})"
            # Gate 3: Risk/Reward — independent backtest-specific quality
            # bar; classify_tier_v3/_classify_v3 have no R:R component.
            # "backtest_min_rr" in settings overrides the 2.0 default in
            # either direction (this is a backtest population choice, not
            # a live trade-safety floor like Promotion Engine's R:R gates).
            elif _rr < (settings or {}).get("backtest_min_rr", DEFAULTS["backtest_min_rr"]):
                _rejection_reason = "POOR_RR"

        # ── UNIVERSE-WIDE PROMO BYPASS [2026-07-29] ──────────────────
        # Mirrors the live Scanner's bypass (utils/promotion_engine.py
        # evaluate_promotion(..., bypass_tier_gate=True)): a bar CV1
        # rejected (BELOW_ACTIONABLE) can still be admitted on timing
        # signals alone (Stoch/VWAP/LL/Institutional) — no Leadership/
        # Conviction/Entry Quality floor. This is the SAME admission
        # rule the live Scanner now applies, so this backtest can
        # actually validate it before it's trusted live.
        #
        # CRITICAL — causal OBV slicing: evaluate_promotion()'s
        # Institutional Confirmation leg calls obv_new_high(obv, 10),
        # which reads obv.iloc[-1] — "the last row of whatever series
        # you pass it." The live Scanner's `ia` is naturally sliced to
        # "as of today," so -1 means today. This backtest's `ia` is
        # built ONCE for the full historical range and reused across
        # every bar in this loop — passing it in unsliced would let
        # obv_new_high() see OBV values from bars AFTER i, a lookahead
        # bug identical in kind to the VIX-snapshot and
        # rolling(center=True) bugs already fixed in this engine. We
        # build a causally-sliced ia (ia.c/.v truncated to :i+1) just
        # for this call so "today" inside evaluate_promotion() really
        # means bar i, not the end of the dataset.
        _bypass_promoted = False
        # [Audit P0 #1] same Leadership floor / kill-switch as the live Scanner
        # (utils.scanner_engine.PROMO_BYPASS_MIN_LEADERSHIP_DEFAULT).
        _bp_cfg = settings or {}
        _bypass_allowed = (
            bool(_bp_cfg.get("promo_bypass_enabled", True))
            and _cv1 is not None
            and _cv1.leadership >= _bp_cfg.get("promo_bypass_min_leadership", 50)
        )
        if _rejection_reason.startswith("BELOW_ACTIONABLE") and _bypass_allowed:
            from utils.promotion_engine import evaluate_promotion as _eval_promo_bypass

            class _CausalIA:
                __slots__ = ("c", "v")

            _ia_causal = _CausalIA()
            _ia_causal.c = ia.c.iloc[: i + 1]
            _ia_causal.v = ia.v.iloc[: i + 1]

            _promo_bypass = _eval_promo_bypass(
                r, _base_tier, ia=_ia_causal, settings=settings or {},
                bypass_tier_gate=True,
                risk_reward_override=_rr if _rr and _rr > 0 else None,
            )
            if _promo_bypass.promoted:
                _bypass_promoted = True
                _rejection_reason = ""   # admit — timing alone qualified it

        # ── Shadow diagnostic: Entry-Quality component audit ─────────
        # Default OFF — zero production behavior change. When explicitly
        # enabled via settings["shadow_no_admission_gate"], gate 2/3
        # rejections are logged but NOT enforced, so the resulting trade
        # population spans the full EQ range instead of only the top
        # decile the live gate normally admits. This exists purely to
        # break the restricted-range problem that flattened the EQ
        # component correlations in the 165-trade audit (2026-07-14) —
        # it must never be on for a real/live-facing backtest run.
        # Safe because gate 1 (above) is fully disabled/commented, so
        # _cv1 is always computed by the time we reach this point —
        # there is no code path where a rejection fires before CV1 runs.
        _shadow_no_gate = bool((settings or {}).get("shadow_no_admission_gate", False))

        # ── OPT-IN: live SMC structural gate (default OFF) ───────────
        # Applied AFTER promotion/bypass, to bars that would otherwise be
        # admitted, with the same downgrade-only caps and the same
        # smc_conflict_caps_tier default (False) as the live Scanner. A bar is
        # rejected when the capped tier falls below Actionable. The state is
        # written to the `smc_structural_state` column of every candidate that
        # reaches this point while the gate is ON; with the flag OFF the
        # column is blank and behaviour is byte-identical to before.
        _smc_struct_state = ""
        if (not _rejection_reason) and (settings or {}).get("bt_apply_smc_structural_gate", False):
            from utils.scanner_engine import apply_smc_structural_gate as _gate_fn, RECOMMENDATION_RANK as _RR
            _pre_tier = (str(_promo_bypass.tier) if _bypass_promoted
                         else ("Actionable" if _base_tier == "Actionable"
                               else str(_natural_cls).title()))
            _ob_i = (_bt_bull_obs[i] if (_bt_bull_obs is not None and i < len(_bt_bull_obs)) else None)
            _gated_tier, _decision = _gate_fn(
                _pre_tier, getattr(r, "smc_state", None), _ob_i,
                conflict_caps_tier=bool((settings or {}).get("smc_conflict_caps_tier", False)),
            )
            if _decision is not None:
                _smc_struct_state = str(_decision.state)
            if _RR.get(_gated_tier, 0) < _RR["Actionable"]:
                _rejection_reason = f"SMC_STRUCTURAL ({_smc_struct_state} -> {_gated_tier})"

        _passed_gate    = not bool(_rejection_reason)

        if _rejection_reason:
            rejections.append({
                "date":                   df.index[i],
                "entry_rejection_reason": _rejection_reason,
                "atr_band":               r.atr_band,
                "bars_since_setup_actual":r.bars_since_setup_actual,
                "bars_since_setup_band":  r.bars_since_setup_band,
                "extension_score_atr":    r.extension_score_atr,
                "entry_quality_score":    _eq_val,
                "risk_reward":            _rr,
                "norm_score":             r.norm_score,
                "leadership_score":       _ls_val,
                "conviction_score":       _cv_val,
            })
            if not _shadow_no_gate:
                continue   # hard reject — do not create a trade signal
            # shadow mode: fall through and still score/simulate this
            # setup so its outcome joins the diagnostic dataset, tagged
            # passed_gate=False below. Defensive: if a future gate 1 fired
            # before CV4 was computed above, compute it now rather than
            # let signals.append() below hit an undefined _cv1.
            if _cv1 is None:
                _cv1 = _cv4_for_bar(r, i)

        last_signal_bar = i

        # ── v12: Adaptive targets ────────────────────────────────
        _at_params   = AdaptiveTargetParams.from_settings(settings or {})
        _ext_score   = _ext_fn(r, settings)[0]
        _category    = _target_category_for_backtest(_ls_val, _cv_val, _eq_val, _ext_score, settings)
        if _at_params.enabled:
            _entry_pad = round(r.entry * 1.005, 2)
            _risk      = max(_entry_pad - r.sl, 0.01)
            _at = compute_adaptive_targets(
                entry               = _entry_pad,
                risk                = _risk,
                category            = _category,
                leadership          = _ls_val,
                conviction          = _cv_val,
                entry_quality       = _eq_val,
                extension           = _ext_score,
                trend_age_bars      = r.trend_age_bars,
                extension_score_atr = r.extension_score_atr,
                ema20_pct_dist      = r.ema20_pct_dist,
                params              = _at_params,
            )
            _sig_t1, _sig_t2, _sig_t3 = _at.t1, _at.t2, _at.t3
            _t1m, _t2m, _t3m          = _at.t1_mult, _at.t2_mult, _at.t3_mult
            _tgt_cat, _tgt_adj        = _at.category, _at.adjustment
            _tgt_notes                = "; ".join(_at.reasons)
        else:
            _sig_t1, _sig_t2, _sig_t3 = r.t1, r.t2, r.t3
            _t1m, _t2m, _t3m          = 1.5, 3.0, 5.0
            _tgt_cat, _tgt_adj, _tgt_notes = "Actionable", 0.0, ""

        # ── Dimension 2: structural ceiling (diagnostic, not yet enforced) ──
        # Logged alongside the tier-based T1/T2/T3 above so it can be joined
        # against mfe_ceiling_table()'s empirical dimension-1 percentiles once
        # the bigger-sample run is in. NOT used to cap _sig_t1/t2/t3 yet —
        # dimension 1's calibrated per-quality-tier values aren't finalized
        # (see mfe_ceiling_table() thin_sample flags), and capping against an
        # uncalibrated dimension 1 would just substitute one guess for another.
        # Once dimension 1 is calibrated, T1 becomes
        # min(quality-modulated pause_r target, structural_ceiling_r).
        _sc = structural_ceiling(
            ph_causal = ia.ph_causal,
            pl_causal = ia.pl_causal,
            i         = i,
            price     = r.entry,
            atr_val   = r.atr_at_setup,
            risk      = max(r.entry - r.sl, 0.01),
        )

        signals.append({
            "date":            df.index[i],
            "score":           r.norm_score,
            "entry":           r.entry,
            "sl":              r.sl,
            "t1":              _sig_t1,
            "t2":              _sig_t2,
            # ── Shadow diagnostic: EQ component audit (additive only) ──
            # [2026-09-09] CV3 -> CV4. CV3's raw-distance EQ diagnostics
            # (eq_ema20_dist/eq_ema50_dist/eq_pivot_dist/
            # eq_move_since_setup/eq_bars_since_setup) do not exist on
            # ConvictionV4 — v4's Entry Quality is built from six scored
            # sub-components instead of raw distances (§1.1), so those
            # field names would AttributeError here. Swapped for v4's
            # actual sub-scores, which serve the same audit purpose
            # (attributing an EQ number to its parts). Any downstream
            # consumer keying on the old names needs updating with this;
            # grep showed the shadow-diagnostic CSV is the only reader.
            "passed_gate":         _passed_gate,
            "gate_rejection_reason": _rejection_reason,
            "admitted_via_promo_bypass": _bypass_promoted,
            # [Audit P1 #3] promotion/admission provenance -- one name per
            # concept, carried unchanged signal dict -> trade row -> CSV.
            #   base_tier          classify_tier_v4(): Skip|Watch|Actionable|...
            #   natural_cv4_class  _classify_v4(): the class the L/C/E earn on
            #                      their own, before any promotion bypass
            #   cv4_signal_class   (existing) ConvictionV4.signal_class
            #   final_tier         tier the trade was actually admitted at:
            #                      the promotion tier when the bypass admitted it,
            #                      else base_tier / natural class, "Rejected" when
            #                      the gate rejected it (shadow rows)
            "base_tier":              _base_tier,
            "natural_cv4_class":      _natural_cls,
            "promo_score":            int(_promo_bypass.promo_score) if _promo_bypass is not None else 0,
            "promo_rr":               float(_promo_bypass.risk_reward) if _promo_bypass is not None else 0.0,
            "promo_rr_basis":         str(_promo_bypass.risk_reward_basis) if _promo_bypass is not None else "",
            "final_tier":             ("Rejected" if not _passed_gate else
                                       (str(_promo_bypass.tier) if _bypass_promoted else
                                        (_base_tier if _base_tier == "Actionable" else
                                         str(_natural_cls).title()))),
            "eq_trend_alignment":     _cv1.eq_trend_alignment,
            "eq_momentum_timing":     _cv1.eq_momentum_timing,
            "eq_smc_entry_structure": _cv1.eq_smc_entry_structure,
            "eq_price_location":      _cv1.eq_price_location,
            "eq_volume_execution":    _cv1.eq_volume_execution,
            "eq_extension_chase_risk": _cv1.eq_extension_chase_risk,
            # SMC context this bar was scored against — new under v4,
            # and the thing that makes a v4 backtest result explainable
            # (an EQ swing is usually an SMC state/tier swing).
            "smc_state_label":     _cv1.smc_state_label,
            "smc_evidence_tier":   _cv1.smc_evidence_tier,
            "smc_direction":       _cv1.smc_direction,
            "smc_fvg_retest":      _cv1.smc_fvg_retest,
            # [2026-09-21, SG request] CONFLICT recency/composition —
            # None on every non-CONFLICT row. Added specifically so a
            # backtest export can test whether "fresher side" (or
            # sweep-vs-break composition) differentiates CONFLICT
            # winners from losers, which smc_evidence_tier/smc_direction
            # can't (both flat across every CONFLICT row).
            "smc_conflict_bull_age_bars": _cv1.smc_conflict_bull_age_bars,
            "smc_conflict_bear_age_bars": _cv1.smc_conflict_bear_age_bars,
            "smc_conflict_bull_kind":     _cv1.smc_conflict_bull_kind,
            "smc_conflict_bear_kind":     _cv1.smc_conflict_bear_kind,
            "smc_conflict_fresher_side":  _cv1.smc_conflict_fresher_side,
            "smc_structural_state":       _smc_struct_state,
            "cv4_smc_scoring":            bool(_bt_smc_scoring),
            "cv4_smc_rescaled":           bool(_bt_smc_rescaled and not _bt_smc_scoring),
            "exp_conflict_sb_pts":        _cv1.experimental_modifier_pts,
            "admitted_via_exp_modifier":  _exp_admit,
            "cv4_composite_experimental": _cv1.composite_experimental,
            "cv4_composite":       _cv1.composite,
            "cv4_signal_class":    _cv1.signal_class,
            **_cv5_for_bar(r, i),
            "t3":              _sig_t3,
            "t1_mult":         _t1m,
            "t2_mult":         _t2m,
            "t3_mult":         _t3m,
            "target_category": _tgt_cat,
            "target_adj":      _tgt_adj,
            "target_notes":    _tgt_notes,
            # Dimension 2 diagnostics — see note above compute() call.
            "structural_ceiling":        _sc.ceiling,
            "structural_ceiling_r":      _sc.ceiling_r,
            "structural_ceiling_source": _sc.ceiling_source,
            "cci":             round(r.cur_cci),
            "rsi":             round(r.cur_rsi, 1),
            "tier1_prime":     r.tier1_prime,
            "tier2_momentum":  r.tier2_momentum,
            "elite_tier":      r.elite_tier,
            "squeeze_release": r.squeeze_release,
            "setup":           r.setup,
            "buy_type":        r.buy_type,
            "tier":            r.tier,
            "structural_entry": r.structural_entry,
            "rs_positive":     r.rs_positive,
            "rs_val":          r.rs_val,
            "rs3":             r.rs3,
            "rs_composite":    r.rs_composite,
            # [Audit 2026-10-05, additive diagnostics — no scoring effect] raw
            # inputs needed by scripts/cv4_validation_audit.py to test the
            # "validate before removal" items (#16 rs_vs_sector, #17 EMA/cloud).
            "rs_vs_sector":        r.rs_vs_sector,
            "rs_sector_available": r.rs_sector_available,
            "sector_weekly_available": r.sector_weekly_available,
            "sector_weekly_strength": r.sector_weekly_strength,
            "sector_weekly_rr": r.sector_weekly_rr,
            "sector_weekly_rm": r.sector_weekly_rm,
            "sector_dir": r.sector_dir,
            "sector_dir_net": r.sector_dir_net,
            "trend_up":            r.trend_up,
            "ema_alignment":       r.ema_alignment,
            "above_cloud":         r.above_cloud,
            "inside_cloud":        r.inside_cloud,
            "rs_top_decile":   r.rs_top_decile,
            "fresh_base":      r.fresh_base_breakout,
            "trend_age_bars":  r.trend_age_bars,
            "trend_freshness": r.trend_freshness,
            "adx_val":         r.adx_val,
            "ema20_slope":     r.ema20_slope,
            "trend_phase":     r.trend_phase,
            # ── Entry Quality / Extension measurements (v8) ──────
            "ema20_pct_dist":        r.ema20_pct_dist,
            "ema50_pct_dist":        r.ema50_pct_dist,
            "pivot_high_dist":       r.pivot_high_dist,
            "price_move_since_setup":r.price_move_since_setup,
            "bars_since_setup":      r.bars_since_setup,
            # [FIX v9.1] -1 sentinel = no active setup — keep it out of "Actionable".
            "bars_band":             (
                "No Signal"  if r.bars_since_setup < 0  else
                "Actionable" if r.bars_since_setup <= 3 else
                "Late"       if r.bars_since_setup <= 7 else
                "Extended"
            ),
            # ── ATR-normalised extension (v9 PRIMARY) ─────────────────
            "atr_at_setup":       r.atr_at_setup,
            "extension_atr":      r.extension_atr,
            "extension_score_atr":r.extension_score_atr,
            "atr_band":           r.atr_band,           # primary freshness label
            # pct_band: percentage-based classification for comparison report
            "pct_band":           (
                "Actionable" if r.price_move_since_setup <= 2.0 else
                "Late"       if r.price_move_since_setup <= 6.5 else
                "Extended"
            ),
            # ── Admission diagnostics (v10) ────────────────────────────
            "bars_since_setup_actual": r.bars_since_setup_actual,
            "bars_since_setup_band":   r.bars_since_setup_band,
            "entry_quality_score":     _eq_val,
            "entry_quality_band":      (
                "Good"       if _eq_val >= 75 else
                "Acceptable" if _eq_val >= 60 else
                "Poor"       if _eq_val >= 40 else
                "Reject"
            ),
            "entry_rejection_reason":  "",   # empty = admitted; populated only in rejection log
            "leadership_score":        _ls_val,
            "conviction_score":        _cv_val,
        })

    signals_df   = pd.DataFrame(signals)
    rejections_df = pd.DataFrame(rejections)
    return signals_df, rejections_df


# ══════════════════════════════════════════════════════════════════
#  PRE-BREAKOUT SIGNAL GENERATOR
#  Entry : trend_up AND (squeeze_on OR squeeze_release) AND 45<=RSI<=70
#          — exactly pages/scanner.py's _is_pre_breakout() gate, evaluated
#          bar-by-bar instead of only on the latest bar of a live scan.
#  SL/T1/T2/T3: read straight off compute_bar()'s BarResult (r.sl/r.t1/
#          r.t2/r.t3) — the same swing/ATR-anchored trade levels the live
#          Pre-Breakout tab already displays for these stocks (see
#          _render_pre_breakout_tab in pages/scanner.py), not a separate
#          formula invented just for this backtest.
#  Exit  : no native exit signal (unlike CCI Master) — simulate_trades'
#          default SL/T1/TIMEOUT model applies.
# ══════════════════════════════════════════════════════════════════

def generate_signals_pre_breakout(
    df:       pd.DataFrame,
    nifty:    pd.Series,
    settings: dict | None = None,
) -> pd.DataFrame:
    """
    Walk-forward signal scan for the Pre-Breakout setup.

    Unlike CCI Master/Five Pillars (which run their own independent
    scoring engines), Pre-Breakout is just a boolean filter over the same
    scoring_core.compute_bar() output every other Scanner tab uses — so
    this reuses build_indicators()/compute_bar() directly rather than
    recomputing EMA/RSI/Bollinger/Keltner from scratch. That also means
    entry/SL/T1/T2/T3 and every diagnostic column below (RS, ADX, trend
    age, extension, etc.) are the real values compute_bar() produced for
    that bar, not stand-ins.

    Returns one row per admitted signal bar — same shape as
    generate_signals_cci_master()/generate_signals_five_pillars(), so it
    plugs into simulate_trades()/compute_stats() unmodified.
    """
    if df.empty or len(df) < 210:
        return pd.DataFrame()

    if settings:
        params = ScoringParams.from_settings(settings)
    else:
        params = ScoringParams()

    ia = build_indicators(
        df, nifty, params,
        nifty_regime_series=(settings or {}).get("_nifty_regime_series"),
    )
    signals = []
    last_signal_bar = -999  # same 3-bar cooldown as every other generator

    for i in range(210, len(df)):
        r = compute_bar(ia, i, params)
        if r is None:
            continue
        if i - last_signal_bar < 3:
            continue

        # ── The exact _is_pre_breakout() gate from pages/scanner.py ────
        if not (r.trend_up and (r.squeeze_on or r.squeeze_release) and 45 <= r.cur_rsi <= 70):
            continue
        if r.sl >= r.entry or r.t1 <= r.entry:
            continue

        last_signal_bar = i
        signals.append({
            "date":            df.index[i],
            "score":           r.norm_score,
            "entry":           r.entry,
            "sl":              r.sl,
            "t1":              r.t1,
            "t2":              r.t2,
            "t3":              r.t3,
            "t1_mult":         1.5,
            "t2_mult":         3.0,
            "t3_mult":         5.0,
            "target_category": "Pre-Breakout",
            "target_adj":      0.0,
            "target_notes":    f"squeeze_on={r.squeeze_on} squeeze_release={r.squeeze_release} RSI={r.cur_rsi:.1f}",
            "cci":             round(r.cur_cci),
            "rsi":             round(r.cur_rsi, 1),
            "tier1_prime":     r.tier1_prime,
            "tier2_momentum":  r.tier2_momentum,
            "elite_tier":      r.elite_tier,
            "squeeze_on":      r.squeeze_on,
            "squeeze_release": r.squeeze_release,
            "vol_ratio":       r.vol_ratio,
            "setup":           "PRE_BREAKOUT",
            "buy_type":        r.buy_type,
            "tier":            r.tier,
            "structural_entry": r.structural_entry,
            "rs_positive":     r.rs_positive,
            "rs_val":          r.rs_val,
            "rs3":             r.rs3,
            "rs_composite":    r.rs_composite,
            "rs_top_decile":   r.rs_top_decile,
            "fresh_base":      r.fresh_base_breakout,
            "trend_age_bars":  r.trend_age_bars,
            "trend_freshness": r.trend_freshness,
            "adx_val":         r.adx_val,
            "ema20_slope":     r.ema20_slope,
            "trend_phase":     r.trend_phase,
            "ema20_pct_dist":        r.ema20_pct_dist,
            "ema50_pct_dist":        r.ema50_pct_dist,
            "pivot_high_dist":       r.pivot_high_dist,
            "price_move_since_setup":r.price_move_since_setup,
            "bars_since_setup":      r.bars_since_setup,
            "bars_band": (
                "No Signal"  if r.bars_since_setup < 0  else
                "Actionable" if r.bars_since_setup <= 3 else
                "Late"       if r.bars_since_setup <= 7 else
                "Extended"
            ),
            "atr_at_setup":       r.atr_at_setup,
            "extension_atr":      r.extension_atr,
            "extension_score_atr":r.extension_score_atr,
            "atr_band":           r.atr_band,
            "pct_band": (
                "Actionable" if r.price_move_since_setup <= 2.0 else
                "Late"       if r.price_move_since_setup <= 6.5 else
                "Extended"
            ),
            "bars_since_setup_actual": r.bars_since_setup_actual,
            "bars_since_setup_band":   r.bars_since_setup_band,
            "entry_quality_score":     0,
            "entry_quality_band":      "Acceptable",
            "entry_rejection_reason":  "",
            "leadership_score":        0,
            "conviction_score":        0,
        })

    return pd.DataFrame(signals)


# ══════════════════════════════════════════════════════════════════
#  CCI MASTER SIGNAL GENERATOR
#  Entry: CCI crosses UP through os_level (crossover from BEAR → BUY signal)
#  Exit signal: CCI crosses DOWN through 0 or OB level
#  SL   : entry - 1.5× ATR14
#  T1/T2: entry + 1.5× ATR14 / entry + 3× ATR14
# ══════════════════════════════════════════════════════════════════

def generate_signals_cci_master(
    df:       pd.DataFrame,
    params=None,          # CCIMasterParams or None → defaults
) -> pd.DataFrame:
    """
    Walk-forward signal scan using CCI Master logic (Pine Script port).

    Entry : CCI crosses UP through os_level (cci_signal == "BUY")
    SL    : swing low of last 10 bars (floored at entry − 3×ATR)
    T1    : swing high resistance of last 20 bars (ATR fallback)
    T2    : T1 + 1R above T1
    T3    : entry + 3R
    Exit  : native EXIT signal stored as "cci_exit_bar" on the signal row
            so simulate_trades can check it alongside SL/T1/T2.

    Returns one row per BUY signal bar with entry/sl/t1/t2/t3 pre-computed.
    """
    from utils.cci_master_engine import compute_cci_master, CCIMasterParams, compute_cci_trade_levels
    from utils.scanner_engine import atr as _atr_fn

    if params is None:
        params = CCIMasterParams()

    result = compute_cci_master(df, params)
    if result is None or result.empty:
        return pd.DataFrame()

    atr_s = _atr_fn(df["high"], df["low"], df["close"], 14)

    signals = []
    last_signal_bar = -999

    for i in range(params.cci_length + 5, len(result)):
        if result["cci_signal"].iloc[i] != "BUY":
            continue
        if i - last_signal_bar < 3:
            continue

        close_price = float(result["close"].iloc[i])
        atr_val     = float(atr_s.iloc[i]) if not pd.isna(atr_s.iloc[i]) else close_price * 0.02

        # Measured-move SL and target: pass CCI series + os_level
        levels = compute_cci_trade_levels(
            df, i, atr_val,
            cci      = result["cci"],
            os_level = float(params.os_level),
        )
        entry  = levels["entry"]
        sl     = levels["sl"]
        t1     = levels["t1"]
        t2     = levels["t2"]
        t3     = levels["t3"]

        if sl >= entry or t1 <= entry:
            continue

        # Find next EXIT signal bar index (for backtest to use as hard exit)
        next_exit_bar = None
        for j in range(i + 1, min(i + 60, len(result))):
            if result["cci_signal"].iloc[j] == "EXIT":
                next_exit_bar = j
                break

        last_signal_bar = i
        signals.append({
            "date":            result.index[i],
            "score":           float(result["cci_score"].iloc[i]),
            "entry":           entry,
            "sl":              sl,
            "t1":              t1,
            "t2":              t2,
            "t3":              t3,
            "t1_mult":         levels["rr"] if levels["rr"] > 0 else 1.5,
            "t2_mult":         3.0,
            "t3_mult":         5.0,
            "target_category": "CCI Master",
            "target_adj":      0.0,
            "target_notes":    (
                f"SL={levels['sl_source']} T1={levels['t1_source']} "
                f"ATR={levels['atr']} RR={levels['rr']}"
            ),
            # Native exit signal date — simulate_trades will hard-exit on this bar
            "cci_exit_bar":    result.index[next_exit_bar] if next_exit_bar is not None else None,
            "cci":             round(float(result["cci"].iloc[i]), 1),
            "rsi":             0.0,
            "tier1_prime":     False,
            "tier2_momentum":  False,
            "elite_tier":      result["cci_rating"].iloc[i] == "STRONG BUY",
            "squeeze_release": False,
            "setup":           "CCI_MASTER",
            "buy_type":        "CCI",
            "tier":            "CCI",
            "structural_entry": False,
            "rs_positive":     False,
            "rs_val":          0.0,
            "rs3":             0.0,
            "rs_composite":    0.0,
            "rs_top_decile":   False,
            "fresh_base":      False,
            "trend_age_bars":  0,
            "trend_freshness": 0,
            "adx_val":         0.0,
            "trend_phase":     "BULL" if result["cci_state"].iloc[i] == "OB" else "BULL",
            "ema20_pct_dist":       0.0,
            "ema50_pct_dist":       0.0,
            "pivot_high_dist":      0.0,
            "price_move_since_setup": 0.0,
            "bars_since_setup":     0,
            "bars_band":            "Actionable",
            "atr_at_setup":         round(atr_val, 2),
            "extension_atr":        0.0,
            "extension_score_atr":  0,
            "atr_band":             "Actionable",
            "pct_band":             "Actionable",
            "entry_quality_score":  0,
            "entry_quality_band":   "Acceptable",
            "entry_rejection_reason": "",
            "leadership_score":     0,
            "conviction_score":     0,
        })

    return pd.DataFrame(signals)


# ══════════════════════════════════════════════════════════════════
#  FIVE PILLARS SIGNAL GENERATOR
#  Entry: FP final_score crosses ≥ 90 (Execute class)
#  Exit signal: FP final_score drops below 65 (falls out of Watch class)
#  SL   : entry - 1.5× ATR14
#  T1/T2: entry + 1.5× ATR14 / entry + 3× ATR14
# ══════════════════════════════════════════════════════════════════

def generate_signals_five_pillars(
    df:    pd.DataFrame,
    nifty: pd.Series,
    cfg:   dict | None = None,
) -> pd.DataFrame:
    """
    Walk-forward signal scan using Five Pillars scoring.
    Computes FP score bar-by-bar (rolling windows) and fires entry when
    the score crosses from Watch → Execute (≥ 90). Exits on reversion
    below Watch threshold (< 65) within the simulation window.

    cfg (optional): the ic_* "Institutional Continuation (VWAP Reclaim)"
    settings dict -- passed straight through to pillar_engine.compute_pillars
    so this backtest path uses the exact same VWAP Reclaim tuning as the
    live scanner (utils.scanner_engine calls compute_pillars_from_ia with
    the same settings dict). Without this the two engines silently drift.

    Each signal record now carries full VWAP Reclaim / Reversal (LL Spring)
    diagnostics, sourced from PillarResult's real fields (previously pulled
    via getattr() with defaults against attribute names that no longer
    existed on PillarResult -- every VWAP Reclaim diagnostic column was
    silently populated with its default rather than a real value).

    PERF FIX (2026-07): this used to call pillar_engine.compute_pillars()
    fresh on a re-sliced 200-bar window for EVERY bar, which recomputes
    EMA20/50/200, RSI14, ATR14, the pivot series, and the volume average
    from scratch ~len(df) times per symbol -- O(n * window) pandas work
    per symbol. That's the actual cause of multi-symbol backtests
    stalling after the Five Pillars / Promotion Engine work landed (the
    "scanner" mode never had this problem because build_indicators()
    already computes everything once via IndicatorArrays). Indicators
    are now built ONCE per symbol here too, and each bar just slices
    into the precomputed series -- O(1) amortized per bar instead of
    O(window).

    The one indicator that genuinely depends on window position is the
    pivot series: build_pivot_series() uses a *centered* rolling window
    (looks `lb` bars forward), so a pivot at bar j is only confirmable
    once bar j+lb exists. The old per-bar-window version naturally left
    the most recent `lb` bars of every window unconfirmed (NaN) for
    exactly this reason -- if we don't replicate that when slicing a
    globally-precomputed pivot series, "future" pivot confirmations leak
    into bar i's score (look-ahead bias). So the last `lb` bars of every
    slice are explicitly blanked out below, same as the old behaviour.
    """
    from utils.pillar_engine import compute_pillars_from_ia
    from utils.scanner_engine import ema, rsi, atr, _strip_tz
    from utils.pivot_engine import build_pivot_series
    from utils.swing_structure import compute_swing_labels

    if df.empty or len(df) < 60:
        return pd.DataFrame()

    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    open_ = df["open"] if "open" in df.columns else close

    _PIVOT_LB = 20   # matches pillar_engine.compute_pillars()'s build_pivot_series(lb=20)

    # ── Build every indicator ONCE for the full symbol history ─────────
    e20   = ema(close, 20)
    e50   = ema(close, 50)
    e200  = ema(close, 200)
    rsi_s = rsi(close, 14)
    atr_s = atr(high, low, close, 14)
    ph_full, pl_full = build_pivot_series(high, low, lb=_PIVOT_LB)
    vol_avg = volume.rolling(20, min_periods=1).mean()

    # compute_swing_labels() is a single chronological O(n) walk over the
    # full pivot series -- it does NOT need to be re-walked from scratch
    # per bar. find_active_ll() (called deep inside the Reversal/LL pillar,
    # which directly feeds the Promotion Engine's "ll_opportunity" gate)
    # used to do exactly that: recompute the full label history on every
    # bar's re-sliced window, which is the second O(bars²) hotspot in this
    # path (profiled at ~22% of total time, on top of the indicator-
    # recompute fix above). Walking it once here and truncating per bar
    # below (via precomputed_labels) is exactly equivalent -- the walk is
    # causal, so a label at position j only ever depends on pivots at or
    # before j, never on anything later.
    swing_labels_full = compute_swing_labels(ph_full, pl_full)

    c_idx = _strip_tz(close.index)
    nf = nifty.copy()
    nf.index = _strip_tz(nf.index)
    nifty_aligned = nf.reindex(c_idx, method="ffill")

    # ── Convert to numpy ONCE for the per-bar loop below ────────────────
    # Slicing an *indexed* pandas Series 700 times/symbol (e20.iloc[lo:i+1])
    # profiles heavily in pandas-internal overhead unrelated to the actual
    # math: __finalize__ (attrs/flags propagation), index slicing/copy,
    # and the Series.__init__ path it triggers on the way out. None of the
    # _score_*() functions below ever read .index or rely on real dates
    # (verified: only compute_pillars(), the standalone/non-hot-path
    # wrapper, touches .index) -- they only use positional access
    # (.iloc[-1], .iloc[idx]) and windowed pandas ops that work the same
    # on a fresh RangeIndex. So each bar now slices plain numpy arrays
    # (a view, not a copy) and wraps the view in a bare pd.Series with a
    # default index -- same data, same downstream behaviour, without
    # re-propagating the original DatetimeIndex machinery every bar.
    # Safe to share the underlying view (no .copy() needed) because
    # nothing in pillar_engine.py mutates these Series in place -- checked
    # via grep for any `.iloc[...] =` / `[...] =` write against these
    # names; only ph/pl_series get masked in-place, and those already get
    # an explicit .copy() below for exactly that reason.
    c_np, h_np, l_np, v_np, o_np = (
        close.to_numpy(), high.to_numpy(), low.to_numpy(),
        volume.to_numpy(), open_.to_numpy(),
    )
    e20_np, e50_np, e200_np = e20.to_numpy(), e50.to_numpy(), e200.to_numpy()
    rsi_np, atr_np = rsi_s.to_numpy(), atr_s.to_numpy()
    ph_np, pl_np   = ph_full.to_numpy(), pl_full.to_numpy()
    vol_avg_np     = vol_avg.to_numpy()
    nifty_np       = nifty_aligned.to_numpy()

    class _IA:
        pass

    # Compute FP score + pillar result on a rolling 200-bar window.
    fp_scores: list[float] = []
    fp_results: list = []     # store full PillarResult per bar
    for i in range(len(df)):
        if i < 59:
            fp_scores.append(float("nan"))
            fp_results.append(None)
            continue

        lo = max(0, i - 199)

        # Blank out the last _PIVOT_LB bars of the pivot slice so a pivot
        # can't be "confirmed" before it would have been in the original
        # windowed computation (see PERF FIX note above).
        _ph_slice = ph_np[lo:i + 1].copy()
        _pl_slice = pl_np[lo:i + 1].copy()
        _mask_n = min(_PIVOT_LB, len(_ph_slice))
        if _mask_n > 0:
            _ph_slice[-_mask_n:] = float("nan")
            _pl_slice[-_mask_n:] = float("nan")

        # Same confirmation cutoff as the pivot masking above, applied to
        # the label walk: truncate (not mask-to-NaN) so find_active_ll
        # never sees a pivot/label beyond what bar i would actually know.
        # (swing_labels_full stays a DataFrame slice -- it carries named
        # columns find_active_ll/_score_structure read by label, and it's
        # already O(1) per bar since the PERF FIX above, so there's no
        # index-propagation cost worth avoiding here.)
        _labels_slice = swing_labels_full.iloc[lo: i + 1 - _mask_n]

        ia = _IA()
        ia.c, ia.h, ia.l, ia.v, ia.o = (
            pd.Series(c_np[lo:i + 1]), pd.Series(h_np[lo:i + 1]),
            pd.Series(l_np[lo:i + 1]), pd.Series(v_np[lo:i + 1]),
            pd.Series(o_np[lo:i + 1]),
        )
        ia.e20, ia.e50, ia.e200 = (
            pd.Series(e20_np[lo:i + 1]), pd.Series(e50_np[lo:i + 1]), pd.Series(e200_np[lo:i + 1]),
        )
        ia.rsi_s, ia.atr_s = pd.Series(rsi_np[lo:i + 1]), pd.Series(atr_np[lo:i + 1])
        ia.nifty_aligned = pd.Series(nifty_np[lo:i + 1])
        ia.ph_series, ia.pl_series = pd.Series(_ph_slice), pd.Series(_pl_slice)
        ia.vol_avg = pd.Series(vol_avg_np[lo:i + 1])
        ia.swing_labels = _labels_slice

        try:
            # df is accepted but never read inside compute_pillars_from_ia
            # (verified: grepped the function body) -- passing the full,
            # unsliced df avoids re-slicing all OHLCV columns every bar
            # for a value that was always thrown away.
            r = compute_pillars_from_ia(df, ia, cfg=cfg)
            fp_scores.append(float(r.final_score) if not r.error else float("nan"))
            fp_results.append(r)
        except Exception:
            fp_scores.append(float("nan"))
            fp_results.append(None)

    fp_arr = pd.Series(fp_scores, index=df.index)
    prev_fp = fp_arr.shift(1)

    signals   = []
    last_signal_bar = -999

    for i in range(60, len(df)):
        cur  = fp_arr.iloc[i]
        prev = prev_fp.iloc[i]

        if pd.isna(cur) or pd.isna(prev):
            continue

        # Entry: score crosses up into Execute (≥ 90) from below
        if not (prev < 90 and cur >= 90):
            continue
        if i - last_signal_bar < 3:
            continue

        close_price = float(df["close"].iloc[i])
        atr_val     = float(atr_s.iloc[i]) if not pd.isna(atr_s.iloc[i]) else close_price * 0.02

        entry = round(close_price, 2)
        sl    = round(entry - 1.5 * atr_val, 2)
        t1    = round(entry + 1.5 * atr_val, 2)
        t2    = round(entry + 3.0 * atr_val, 2)
        t3    = round(entry + 5.0 * atr_val, 2)

        if sl >= entry or t1 <= entry:
            continue

        # Extract VWAP Reclaim + Reversal (LL Spring) diagnostics from the
        # PillarResult at this bar. These attribute names now genuinely
        # exist on PillarResult (see utils/pillar_engine.py) -- previously
        # this getattr()-with-default block referenced names that were
        # removed in the v3 pillar refactor, so every column below was
        # silently populated with its default instead of a real value.
        _pr = fp_results[i]
        _vr_vwap_touch        = bool(getattr(_pr, "m_vwap_touch_found",   False)) if _pr else False
        _vr_reaction_strength = float(getattr(_pr, "m_reaction_strength", 0.0))   if _pr else 0.0
        _vr_reaction_score    = float(getattr(_pr, "m_reaction_score",    0.0))   if _pr else 0.0
        _vr_touch_bar         = int(getattr(_pr,   "m_touch_bar",         -1))    if _pr else -1
        _vr_cross_bar         = int(getattr(_pr,   "m_cross_bar",         -1))    if _pr else -1
        _vr_confluence        = bool(getattr(_pr,  "m_confluence",        False)) if _pr else False
        _vr_pattern_age       = int(getattr(_pr,   "m_pattern_age",       -1))    if _pr else -1
        _vr_close_pos         = float(getattr(_pr, "m_close_position_score", 0.0)) if _pr else 0.0
        _vr_acceptance        = int(getattr(_pr,   "acceptance_score",    0))     if _pr else 0
        _vr_touch_dist_atr    = float(getattr(_pr, "m_touch_distance_atr", 0.0))  if _pr else 0.0
        _vr_returned          = bool(getattr(_pr,  "m_returned_above_vwap", False)) if _pr else False
        _vr_stoch_cross_found = bool(getattr(_pr,  "m_stoch_cross_found",  False)) if _pr else False
        _vr_vwap_rising       = bool(getattr(_pr,  "m_vwap_rising",       False)) if _pr else False

        # Reversal pillar (LL Spring) diagnostics -- the v3 refactor
        # replaced the old "VWAP Reclaim as reversal signal" concept with
        # a dedicated Lower-Low spring / failed-breakdown pillar. Backtest
        # never captured any of it before; the scanner's FP_* columns did.
        _ll_reclaimed    = bool(getattr(_pr, "r_actionable_ll",             False)) if _pr else False
        _ll_defended     = bool(getattr(_pr, "r_ll_defended",               False)) if _pr else False
        _ll_dist_atr_ok  = bool(getattr(_pr, "r_distance_atr_ok",           False)) if _pr else False
        _ll_dist_atr     = float(getattr(_pr, "r_distance_atr",             0.0))   if _pr else 0.0
        _ll_vol_confirm  = bool(getattr(_pr, "r_high_volume_confirmation",  False)) if _pr else False
        _ll_bars_reclaim = int(getattr(_pr,   "r_bars_to_reclaim",          -1))    if _pr else -1
        _ll_confidence   = int(getattr(_pr,   "r_confidence",               0))     if _pr else 0
        _ll_price        = float(getattr(_pr, "r_ll_price",                 0.0))   if _pr else 0.0

        last_signal_bar = i
        signals.append({
            "date":            df.index[i],
            "score":           float(cur),
            "entry":           entry,
            "sl":              sl,
            "t1":              t1,
            "t2":              t2,
            "t3":              t3,
            "t1_mult":         1.5,
            "t2_mult":         3.0,
            "t3_mult":         5.0,
            "target_category": "Five Pillars",
            "target_adj":      0.0,
            "target_notes":    f"FP={int(cur)} ATR={round(atr_val,2)}",
            "cci":             0.0,
            "rsi":             float(getattr(_pr, "rsi_val", 0.0)) if _pr else 0.0,
            "tier1_prime":     False,
            "tier2_momentum":  False,
            "elite_tier":      cur >= 95,
            "squeeze_release": False,
            "setup":           "FIVE_PILLARS",
            "buy_type":        "FP",
            "tier":            "FP Execute",
            "structural_entry": True,
            "rs_positive":     False,
            "rs_val":          float(getattr(_pr, "rs_3m", 0.0)) if _pr else 0.0,
            "rs3":             float(getattr(_pr, "rs_3m", 0.0)) if _pr else 0.0,
            "rs_composite":    0.0,
            "rs_top_decile":   False,
            "fresh_base":      False,
            "trend_age_bars":  0,
            "trend_freshness": 0,
            "adx_val":         0.0,
            "trend_phase":     "EXECUTE",
            "ema20_pct_dist":         float(getattr(_pr, "dist_from_ema20_pct", 0.0)) if _pr else 0.0,
            "ema50_pct_dist":         0.0,
            "pivot_high_dist":        0.0,
            "price_move_since_setup": 0.0,
            "bars_since_setup":       0,
            "bars_band":              "Actionable",
            "atr_at_setup":           round(atr_val, 2),
            "extension_atr":          float(getattr(_pr, "atr_extension", 0.0)) if _pr else 0.0,
            "extension_score_atr":    0,
            "atr_band":               "Actionable",
            "pct_band":               "Actionable",
            "entry_quality_score":    int(cur),
            "entry_quality_band":     "Good" if cur >= 90 else "Acceptable",
            "entry_rejection_reason": "",
            "leadership_score":       int(getattr(_pr, "leadership_score", 0)) if _pr else 0,
            "conviction_score":       0,
            # ── VWAP Reclaim diagnostics (for VWAP Reclaim Analysis report) ──
            "vwap_touch":             _vr_vwap_touch,
            "reaction_strength":      _vr_reaction_strength,
            "reaction_score":         _vr_reaction_score,
            "touch_bar":              _vr_touch_bar,
            "cross_bar":              _vr_cross_bar,
            "confluence":             _vr_confluence,
            "pattern_age":            _vr_pattern_age,
            "close_position_score":   _vr_close_pos,
            "acceptance_score":       _vr_acceptance,
            "overall_score":          int(cur),
            "touch_distance_atr":     _vr_touch_dist_atr,
            "returned_above_vwap":    _vr_returned,
            "stoch_cross_found":      _vr_stoch_cross_found,
            "vwap_rising":            _vr_vwap_rising,
            # ── Reversal pillar (LL Spring) diagnostics ──────────────────
            "ll_reclaimed":           _ll_reclaimed,
            "ll_defended":            _ll_defended,
            "ll_distance_atr_ok":     _ll_dist_atr_ok,
            "ll_distance_atr":        _ll_dist_atr,
            "ll_volume_confirmed":    _ll_vol_confirm,
            "ll_bars_to_reclaim":     _ll_bars_reclaim,
            "ll_confidence":          _ll_confidence,
            "ll_price":               _ll_price,
        })

    return pd.DataFrame(signals)




def simulate_trades(
    symbol:    str,
    df_full:   pd.DataFrame,
    signals:   pd.DataFrame,
    hold_days: int  = 20,
    momentum_exit_enabled: bool = False,   # kept for call-site compatibility;
                                            # unused now that trades close in
                                            # full at T1 (see docstring).
    geometry: str = "signal_time",
    allow_overlap: bool = False,
) -> pd.DataFrame:
    """
    Single-target exit model: each trade closes in full the moment T1 is
    touched ("T1 HIT"), or is stopped out at SL ("SL HIT"), or times out
    after `hold_days` bars ("TIMEOUT"). T1 itself is the adaptive,
    entry-criteria-driven level computed upstream (tier, trend age,
    EMA distance, extension, conviction/leadership — see
    utils/adaptive_target_engine.py). T2/T3 are still computed and kept on
    the trade row for reference only; they no longer drive any exit
    decision, and there is no breakeven-trail-and-hold-for-T2 step.

    geometry (Scanner / Five-Pillars signals; CCI-Master always uses its own
    absolute swing levels):
      "signal_time" (default)  the plan the signal published at the close of the
                               signal bar -- SL / T1 / T2 / T3 are the signal's
                               absolute price levels, untouched. Execution is
                               still the NEXT OPEN, so risk-per-share for R is
                               measured from that open; a gap through SL skips
                               the trade and a gap at/over T1 skips it (no
                               margin left). Faithful to what the live plan
                               would have shown.
      "rescaled_open"          LEGACY. Re-derives SL (half the entry gap) and
                               T1/T2 (= open + risk x multiple) from the next
                               open. This moves the published levels with the
                               gap, so a gap-up inflates T1 in price terms and a
                               gap-down tightens SL -- the backtest then trades
                               a plan the live scanner never showed.
    """
    # allow_overlap: every signal is simulated independently of the symbol's
    # other trades. REQUIRED for cohort A/B work (e.g. Norm vs CV4): with the
    # default one-open-trade-per-symbol rule, whether a CV4-Actionable signal
    # becomes a trade depends on an earlier, possibly lower-quality, signal's
    # trade still being open -- so cohorts would not be the same opportunities.
    if geometry not in ("signal_time", "rescaled_open"):
        raise ValueError(f"simulate_trades: unknown geometry {geometry!r}")
    if signals.empty or df_full.empty:
        return pd.DataFrame()

    trades        = []
    blocked_until = pd.Timestamp.min   # tracks exit_date of last trade

    # ── Perf: avoid rescanning df_full for every signal ──────────────────
    # df_full's index must be sorted+unique for searchsorted to give correct
    # positions. This holds for the OHLCV frames as loaded today, but assert
    # defensively rather than trust callers silently.
    if not df_full.index.is_monotonic_increasing:
        raise ValueError("simulate_trades: df_full.index must be sorted ascending")
    if df_full.index.has_duplicates:
        raise ValueError("simulate_trades: df_full.index has duplicate timestamps")

    idx = df_full.index
    n   = len(idx)

    for _, sig in signals.iterrows():
        entry_signal_date = sig["date"]

        # BUG-2 fix: strict < so a signal on the exact exit date is NOT blocked
        if not allow_overlap and entry_signal_date < blocked_until:
            continue

        # searchsorted("right") gives the first position strictly after
        # entry_signal_date, equivalent to the old `index > entry_signal_date`
        # boolean mask but without scanning/copying the whole frame.
        start_pos = idx.searchsorted(entry_signal_date, side="right")
        if n - start_pos < 2:
            continue

        future = df_full.iloc[start_pos:]

        entry_bar   = future.index[0]
        entry_price = float(future["open"].iloc[0])
        sig_sl  = float(sig["sl"])
        sig_t1  = float(sig["t1"])
        sig_t2  = float(sig["t2"])
        sig_t3  = float(sig.get("t3", sig_t2))
        sig_en  = float(sig["entry"])   # signal close (the padded anchor)

        # ── CCI Master mode: use swing-based levels as-is, no rescaling ──
        # Swing SL and resistance T1 are absolute price levels anchored to
        # actual bar structure, not to a scored close+0.5% pad.
        # We also respect the native CCI EXIT signal as a hard exit date.
        _is_cci_mode = sig.get("setup", "") == "CCI_MASTER"
        _cci_exit_date = sig.get("cci_exit_bar", None)

        if _is_cci_mode:
            # SL stays as absolute swing-low price level (bar structure, not a multiple).
            # T1 also stays as absolute pivot-high price level.
            # Recompute rk from actual entry open so the risk unit is accurate.
            # T2 and T3 shift with actual entry, keeping 1R-above-T1 and 3R intact.
            sl   = sig_sl                              # absolute swing low — unchanged
            t1   = sig_t1                              # absolute pivot high — unchanged
            rk   = max(entry_price - sl, 0.01)         # risk from ACTUAL open, not signal close
            t2   = round(t1 + rk, 2)                  # 1R above T1, recalculated from actual rk
            _t1m = float(sig.get("t1_mult", 1.5))
            _t2m = float(sig.get("t2_mult", 3.0))
            _t3m = float(sig.get("t3_mult", 5.0))
        elif geometry == "signal_time":
            # ── Scanner / Five Pillars: the signal-time plan, as published ──
            sl   = round(sig_sl, 2)
            t1   = round(sig_t1, 2)
            t2   = round(sig_t2, 2)
            rk   = max(entry_price - sl, 0.01)     # realised risk from the actual open
            _t1m = float(sig.get("t1_mult", 1.5))
            _t2m = float(sig.get("t2_mult", 3.0))
            _t3m = float(sig.get("t3_mult", 5.0))
        else:
            # ── LEGACY "rescaled_open": rescale from padded-close to open ──
            scale = (entry_price - sig_sl) / (sig_t1 - sig_sl) if (sig_t1 - sig_sl) > 0 else 1.0
            sl = sig_sl + (entry_price - sig_en) * 0.5   # shift SL by half the gap
            sl = round(min(sl, sig_sl + abs(entry_price - sig_en)), 2)  # cap shift
            rk   = max(entry_price - sl, 0.01)
            _t1m = float(sig.get("t1_mult", 1.5))
            _t2m = float(sig.get("t2_mult", 3.0))
            _t3m = float(sig.get("t3_mult", 5.0))
            t1   = round(entry_price + rk * _t1m, 2)
            t2   = round(entry_price + rk * _t2m, 2)

        # Gap-down: open already below SL
        if entry_price <= sl:
            blocked_until = entry_bar
            continue

        # Gap-up beyond T1: skip — chasing, no margin of safety left to the
        # only target we now trade for.
        if entry_price >= t1:
            continue

        exit_price  = float(future["close"].iloc[min(hold_days, len(future) - 1)])
        exit_date   = future.index[min(hold_days, len(future) - 1)]
        exit_reason = "TIMEOUT"

        # T2/T3 are no longer used as exit targets — the trade is closed in
        # full the moment T1 is hit. t2/t3 are still computed and recorded
        # on the trade row purely for reference/analysis (e.g. "how much
        # further could this have run"), never for the exit decision.
        t3 = (round(sig_t3, 2) if (geometry == "signal_time" and not _is_cci_mode)
              else round(entry_price + rk * _t3m, 2))

        # CCI Master: cap window at native EXIT signal if it arrives before hold_days
        if _is_cci_mode and _cci_exit_date is not None:
            _exit_ts = pd.Timestamp(_cci_exit_date)
            future_cci = future[future.index <= _exit_ts]
            window = future_cci.iloc[: hold_days + 1] if not future_cci.empty else future.iloc[: hold_days + 1]
        else:
            window = future.iloc[: hold_days + 1]

        # numpy views over the window — avoids a per-row Series + float()
        # conversion for every bar (window is typically ~20 rows, but this
        # runs once per signal, so it adds up fast at scale).
        w_low   = window["low"].to_numpy()
        w_high  = window["high"].to_numpy()
        w_open  = window["open"].to_numpy()
        w_close = window["close"].to_numpy()
        w_index = window.index

        _exit_ts_cmp = pd.Timestamp(_cci_exit_date) if (_is_cci_mode and _cci_exit_date is not None) else None

        for i in range(len(window)):
            dt       = w_index[i]
            bar_low  = w_low[i]
            bar_high = w_high[i]
            bar_open = w_open[i]

            # CCI Master native EXIT signal: hard exit at close of this bar
            if _exit_ts_cmp is not None and dt >= _exit_ts_cmp:
                exit_price  = float(w_close[i])
                exit_date   = dt
                exit_reason = "CCI_EXIT"
                break

            # [Architecture review C1/C2 fix, 2026-07-25] Shared with the
            # live lifecycle engine (utils/setup_persistence.py) via
            # utils.trade_levels.evaluate_bar_crossing() — same bar-range
            # crossing test, same "distance from open" tie-break (this
            # function's own prior "BUG-3" fix, now generalized into the
            # shared primitive) — so Backtest and Live can no longer
            # silently diverge on what counts as a stop/target hit.
            _cross = evaluate_bar_crossing(
                bar_low, bar_high,
                # T1 listed first: on an exact equidistant-from-open tie,
                # the original "BUG-3" fix favored T1 (`dist_t1 <= dist_sl`)
                # — evaluate_bar_crossing() keeps first-in-list-order on an
                # exact tie, so this ordering reproduces that exactly.
                checks=[
                    LevelCheck("T1 HIT", "above", t1),
                    LevelCheck("SL HIT", "below", sl),
                ],
                tie_break_reference=bar_open,
            )
            if _cross.triggered:
                exit_price  = sl if _cross.label == "SL HIT" else t1
                exit_reason = _cross.label
                exit_date   = dt
                break

        pnl_pct = round((exit_price - entry_price) / entry_price * 100, 2)

        # ── True MFE / MAE (v14) ──────────────────────────────────
        # Model-independent of the T1/SL exit above: this is the actual
        # best/worst excursion price reached anywhere in the same
        # `window` (entry → min(hold_days, natural exit-cap)), regardless
        # of whether the single-target model would have already closed
        # the position. This is the raw material for an empirical MFE
        # ceiling (dimension 1 of the target-engine redesign) — it must
        # NOT be contaminated by T1/SL/target logic, or it just re-derives
        # the same heuristic it's meant to replace.
        run_high    = float(np.max(w_high)) if len(w_high) else entry_price
        run_low     = float(np.min(w_low))  if len(w_low) else entry_price
        bars_to_mfe = int(np.argmax(w_high)) if len(w_high) else 0
        mfe_r       = round((run_high - entry_price) / rk, 3) if rk > 0 else 0.0
        mfe_pct     = round((run_high - entry_price) / entry_price * 100, 2)
        mae_r       = round((entry_price - run_low) / rk, 3) if rk > 0 else 0.0
        mae_pct     = round((entry_price - run_low) / entry_price * 100, 2)

        # "First meaningful pause" — the run-up actually captured *before*
        # the first pullback of >=1 ATR (or >=50% giveback of the run-up
        # so far) from the running high, using bars up to bars_to_mfe.
        # This targets the reframed question directly: not "how far can
        # an Elite stock go" but "how far does price usually run before it
        # first pauses". Falls back to the full-window MFE when no pause
        # is detected inside the window (i.e. price ran clean to its high).
        _atr0 = float(sig.get("atr_at_setup", 0.0)) or (rk * 0.5)   # crude ATR proxy if missing
        pause_r = mfe_r
        if bars_to_mfe > 0 and _atr0 > 0:
            running_peak = entry_price
            for j in range(bars_to_mfe + 1):
                running_peak = max(running_peak, w_high[j])
                giveback = running_peak - w_low[j]
                if giveback >= _atr0 and running_peak > entry_price:
                    pause_r = round((running_peak - entry_price) / rk, 3) if rk > 0 else 0.0
                    break

        trades.append({
            "symbol":          symbol,
            "entry_date":      entry_bar.date(),
            "entry_price":     round(entry_price, 2),
            "exit_date":       exit_date.date(),
            "exit_price":      round(exit_price, 2),
            "exit_reason":     exit_reason,
            "pnl_pct":         pnl_pct,
            "pnl_abs":         round(exit_price - entry_price, 2),
            "score_at_entry":  sig["score"],
            "cci_at_entry":    sig["cci"],
            # For CCI mode: sl/t1 are absolute price levels reused as-is;
            # t2 was recalculated from actual entry rk above — use local vars.
            "sl":              round(sl, 2),
            "t1":              round(t1, 2),
            "t2":              round(t2, 2),
            "setup":           sig.get("setup", "-"),
            "setup_type":      sig.get("setup", "-"),   # alias of "setup", added on request
            "buy_type":        sig.get("buy_type", "-"),
            "tier":            sig.get("tier", "-"),
            # ── Quality scores (were computed upstream but dropped before
            # export — now carried through onto the trade row) ──────────
            "leadership_score":    int(sig.get("leadership_score",    0)),
            "conviction_score":    int(sig.get("conviction_score",    0)),
            "entry_quality_score": int(sig.get("entry_quality_score", 0)),
            # ── Shadow diagnostic: EQ component audit (additive only) ──
            # [2026-09-09] CV3 -> CV4 sub-score names — see the matching
            # comment in generate_signals_historical()'s signals.append().
            "passed_gate":           bool(sig.get("passed_gate", True)),
            "gate_rejection_reason": str(sig.get("gate_rejection_reason", "")),
            "eq_trend_alignment":     int(sig.get("eq_trend_alignment",     0)),
            "eq_momentum_timing":     int(sig.get("eq_momentum_timing",     0)),
            "eq_smc_entry_structure": int(sig.get("eq_smc_entry_structure", 0)),
            "eq_price_location":      int(sig.get("eq_price_location",      0)),
            "eq_volume_execution":    int(sig.get("eq_volume_execution",    0)),
            "eq_extension_chase_risk": int(sig.get("eq_extension_chase_risk", 0)),
            "smc_state_label":        str(sig.get("smc_state_label",  "") or ""),
            "smc_evidence_tier":      int(sig.get("smc_evidence_tier", 0) or 0),
            "smc_direction":          str(sig.get("smc_direction",    "") or ""),
            "smc_fvg_retest":         str(sig.get("smc_fvg_retest",   "") or ""),
            "smc_conflict_bull_age_bars": sig.get("smc_conflict_bull_age_bars"),
            "smc_conflict_bear_age_bars": sig.get("smc_conflict_bear_age_bars"),
            "smc_conflict_bull_kind":     sig.get("smc_conflict_bull_kind"),
            "smc_conflict_bear_kind":     sig.get("smc_conflict_bear_kind"),
            "smc_conflict_fresher_side":  sig.get("smc_conflict_fresher_side"),
            "smc_structural_state":       str(sig.get("smc_structural_state", "") or ""),
            "cv4_smc_scoring":            bool(sig.get("cv4_smc_scoring", False)),
            "cv4_smc_rescaled":           bool(sig.get("cv4_smc_rescaled", False)),
            "exp_conflict_sb_pts":        float(sig.get("exp_conflict_sb_pts", 0) or 0),
            "admitted_via_exp_modifier":  bool(sig.get("admitted_via_exp_modifier", False)),
            "cv4_composite_experimental": float(sig.get("cv4_composite_experimental", 0) or 0),
            "cv4_composite":          float(sig.get("cv4_composite",   0) or 0),
            "cv4_signal_class":       str(sig.get("cv4_signal_class", "") or ""),
            **{k: v for k, v in sig.items() if k.startswith("cv5_")},
            "admitted_via_promo_bypass": bool(sig.get("admitted_via_promo_bypass", False)),
            "base_tier":              str(sig.get("base_tier", "") or ""),
            "natural_cv4_class":      str(sig.get("natural_cv4_class", "") or ""),
            "promo_score":            int(sig.get("promo_score", 0) or 0),
            "promo_rr":               float(sig.get("promo_rr", 0.0) or 0.0),
            "promo_rr_basis":         str(sig.get("promo_rr_basis", "") or ""),
            "final_tier":             str(sig.get("final_tier", "") or ""),
            "structural_entry": bool(sig.get("structural_entry", False)),
            "tier1_prime":     bool(sig.get("tier1_prime",    False)),
            "tier2_momentum":  bool(sig.get("tier2_momentum", False)),
            "elite_tier":      bool(sig.get("elite_tier",     False)),
            "squeeze_release": bool(sig.get("squeeze_release", False)),
            "rs_positive":     bool(sig.get("rs_positive", False)),
            "rs_val":          float(sig.get("rs_val", 0.0)),
            "rs3":             float(sig.get("rs3", 0.0)),
            "rs_composite":    float(sig.get("rs_composite", 0.0)),
            "rs_vs_sector":        float(sig.get("rs_vs_sector", 0.0) or 0.0),
            "rs_sector_available": bool(sig.get("rs_sector_available", False)),
            "sector_weekly_available": bool(sig.get("sector_weekly_available", False)),
            "sector_weekly_strength": float(sig.get("sector_weekly_strength", 50.0) or 50.0),
            "sector_weekly_rr": float(sig.get("sector_weekly_rr", 100.0) or 100.0),
            "sector_weekly_rm": float(sig.get("sector_weekly_rm", 100.0) or 100.0),
            "sector_dir": int(sig.get("sector_dir", 0) or 0),
            "sector_dir_net": float(sig.get("sector_dir_net", 0.0) or 0.0),
            "trend_up":            bool(sig.get("trend_up", False)),
            "ema_alignment":       bool(sig.get("ema_alignment", False)),
            "above_cloud":         bool(sig.get("above_cloud", False)),
            "inside_cloud":        bool(sig.get("inside_cloud", False)),
            "rs_top_decile":   bool(sig.get("rs_top_decile", False)),
            "fresh_base":      bool(sig.get("fresh_base", False)),
            "trend_age_bars":  int(sig.get("trend_age_bars", 0)),
            "trend_freshness": int(sig.get("trend_freshness", 0)),
            "trend_phase":     str(sig.get("trend_phase", "NONE")),
            "adx_val":         float(sig.get("adx_val", 0.0)),
            # ── Entry Quality / Extension measurements (v8) ──────
            "ema20_pct_dist":         float(sig.get("ema20_pct_dist",         0.0)),
            "ema50_pct_dist":         float(sig.get("ema50_pct_dist",         0.0)),
            "pivot_high_dist":        float(sig.get("pivot_high_dist",        0.0)),
            "price_move_since_setup": float(sig.get("price_move_since_setup", 0.0)),
            "bars_since_setup":       int(sig.get("bars_since_setup",         0)),
            "bars_band":              str(sig.get("bars_band",                "Actionable")),
            # ATR-normalised extension (v9)
            "atr_at_setup":           float(sig.get("atr_at_setup",          0.0)),
            "extension_atr":          float(sig.get("extension_atr",         0.0)),
            "extension_score_atr":    int(sig.get("extension_score_atr",     0)),
            "atr_band":               str(sig.get("atr_band",                "Actionable")),
            "pct_band":               str(sig.get("pct_band",                "Actionable")),
            # ── v12: adaptive target provenance ─────────────────
            "t1_mult":         float(sig.get("t1_mult",         1.5)),
            "t2_mult":         float(sig.get("t2_mult",         3.0)),
            "t3_mult":         float(sig.get("t3_mult",         5.0)),
            "target_category": str(sig.get("target_category",  "Actionable")),
            "target_adj":      float(sig.get("target_adj",      0.0)),
            "target_notes":    str(sig.get("target_notes",      "")),
            # Dimension 2 diagnostic — carried through from the signal row.
            # NaN/"none" for CCI Master and Five Pillars signals, since
            # structural_ceiling() is currently only computed in
            # generate_signals_historical() (the main scanner path).
            "structural_ceiling":        sig.get("structural_ceiling",        None),
            "structural_ceiling_r":      sig.get("structural_ceiling_r",      None),
            "structural_ceiling_source": sig.get("structural_ceiling_source", "n/a"),
            # Actual RR at entry (from real open, not signal close) — this is
            # the PLANNED reward:risk of the T1 target, fixed at entry time.
            "rr_actual":       round((t1 - entry_price) / rk, 2) if rk > 0 else 0.0,
            # Realized R-multiple — the ACTUAL outcome of the trade, in units
            # of initial risk (pnl_abs ÷ rk). +t1_mult on a T1 HIT, -1.0 on an
            # SL HIT, whatever fraction of R was banked/lost on a TIMEOUT.
            "r_multiple":      round((exit_price - entry_price) / rk, 2) if rk > 0 else 0.0,
            # ── True MFE/MAE (v14) — model-independent excursion data,
            # the raw input for the empirical MFE ceiling table below.
            "mfe_r":           mfe_r,
            "mfe_pct":         mfe_pct,
            "mae_r":           mae_r,
            "mae_pct":         mae_pct,
            "bars_to_mfe":     bars_to_mfe,
            "pause_r":         pause_r,   # run-up captured before first >=1ATR giveback
            # ── VWAP Reclaim trade diagnostics (from signal, preserved on trade) ──
            "vwap_touch":             bool(sig.get("vwap_touch",           False)),
            "reaction_strength":      float(sig.get("reaction_strength",   0.0)),
            "reaction_score":         float(sig.get("reaction_score",      0.0)),
            "touch_bar":              int(sig.get("touch_bar",             -1)),
            "cross_bar":              int(sig.get("cross_bar",             -1)),
            "confluence":             bool(sig.get("confluence",           False)),
            "pattern_age":            int(sig.get("pattern_age",           -1)),
            "close_position_score":   float(sig.get("close_position_score", 0.0)),
            "acceptance_score":       int(sig.get("acceptance_score",      0)),
            "overall_score":          int(sig.get("overall_score",         int(sig.get("score", 0)))),
            "touch_distance_atr":     float(sig.get("touch_distance_atr",  0.0)),
            "vwap_rising":            bool(sig.get("vwap_rising",          False)),
            # ── Reversal pillar (LL Spring) trade diagnostics ─────────────
            "ll_reclaimed":           bool(sig.get("ll_reclaimed",         False)),
            "ll_defended":            bool(sig.get("ll_defended",          False)),
            "ll_distance_atr_ok":     bool(sig.get("ll_distance_atr_ok",   False)),
            "ll_distance_atr":        float(sig.get("ll_distance_atr",     0.0)),
            "ll_volume_confirmed":    bool(sig.get("ll_volume_confirmed",  False)),
            "ll_bars_to_reclaim":     int(sig.get("ll_bars_to_reclaim",    -1)),
            "ll_confidence":          int(sig.get("ll_confidence",         0)),
        })

        blocked_until = exit_date

    return pd.DataFrame(trades)


# ══════════════════════════════════════════════════════════════════
#  RUNNER
# ══════════════════════════════════════════════════════════════════

def _score_symbol_worker(
    sym:                    str,
    df:                     pd.DataFrame,
    nifty:                  pd.Series,
    mode:                   str,
    effective_settings:     dict,
    cci_len:                int,
    cci_ob:                 int,
    cci_os:                 int,
    min_score:              int,
    tier_filter:            str,
    buy_type_filter:        list | None,
    rs_positive_only:       bool,
    regime_ctx_series:      "pd.Series | None",
    hold_days:              int,
    momentum_exit_enabled:  bool,
    fp_cfg:                 dict,
) -> tuple:
    """
    Score + simulate ONE symbol. Module-level (not a closure) and only takes
    plain-picklable arguments (str/DataFrame/Series/dict/dataclass-of-
    primitives) so it can run under ProcessPoolExecutor — CPU-bound scoring
    across ~500 symbols x ~750 bars does not benefit from ThreadPoolExecutor
    in CPython (the GIL serializes it; only I/O-bound work parallelizes with
    threads). Real multiprocessing is what actually cuts wall-clock time.
    """
    # ── Route to the correct signal generator based on mode ───────────
    if mode == "cci_master":
        from utils.cci_master_engine import CCIMasterParams
        _cci_params = CCIMasterParams(
            cci_length  = int(effective_settings.get("bt_cci_len", 14)),
            ob_level    = int(effective_settings.get("bt_cci_ob",  100)),
            os_level    = int(effective_settings.get("bt_cci_os",  -100)),
            strong_score= int(effective_settings.get("bt_cci_strong_score", 4)),
            buy_score   = int(effective_settings.get("bt_cci_buy_score",    2)),
        )
        sigs = generate_signals_cci_master(df, params=_cci_params)
        rejs = pd.DataFrame()

    elif mode == "five_pillars":
        sigs = generate_signals_five_pillars(df, nifty, cfg=fp_cfg)
        rejs = pd.DataFrame()

    elif mode == "pre_breakout":
        sigs = generate_signals_pre_breakout(df, nifty, settings=effective_settings)
        rejs = pd.DataFrame()

    else:  # default: "scanner"
        sigs, rejs = generate_signals_historical(
            df, nifty,
            settings         = effective_settings,
            cci_len          = cci_len,
            cci_ob           = cci_ob,
            cci_os           = cci_os,
            min_score        = min_score,
            tier_filter      = tier_filter,
            buy_type_filter  = buy_type_filter,
            rs_positive_only = rs_positive_only,
            regime_ctx_series = regime_ctx_series,
        )

    trades = simulate_trades(sym, df, sigs, hold_days=hold_days,
                             momentum_exit_enabled=momentum_exit_enabled,
                             geometry=str(effective_settings.get("bt_geometry_mode", "signal_time")),
                             # Shadow runs exist for cohort studies; independent
                             # opportunities (no open-trade blocking) are the
                             # default there. Explicit bt_allow_overlap wins.
                             allow_overlap=bool(effective_settings.get(
                                 "bt_allow_overlap",
                                 effective_settings.get("shadow_no_admission_gate", False))))
    if not rejs.empty:
        rejs.insert(0, "symbol", sym)
    if not trades.empty:
        trades["rejection_log"] = None
    return sym, trades, rejs


def run_backtest(
    symbols:          list,
    settings:         dict | None = None,
    cci_len:          int  = 20,
    cci_ob:           int  = 100,
    cci_os:           int  = -100,
    min_score:        int  = 70,
    hold_days:        int  = 20,
    workers:          int  = 10,
    tier_filter:      str  = "Both",
    buy_type_filter:  list | None = None,
    rs_positive_only: bool = False,
    progress_cb            = None,
    mode:             str  = "scanner",
    extra_pillar_cfg: dict | None = None,
    checkpoint_cb          = None,
    checkpoint_every: int  = 25,
    use_processes:    bool = False,
    source:           str  = "yfinance",
) -> tuple:
    """
    Walk-forward backtest.

    mode="scanner"      — default; scoring_core.compute_bar() (full engine)
    mode="cci_master"   — CCI Master crossover signals
    mode="five_pillars" — Five Pillars FP score crossover signals
    mode="pre_breakout" — Pre-Breakout setup: trend_up AND (squeeze_on OR
                           squeeze_release) AND 45<=RSI<=70 — same
                           compute_bar() engine as "scanner" mode, just a
                           different entry gate (see generate_signals_
                           pre_breakout's docstring)

    source: "yfinance" (default) or "upstox" — which provider fetch_all_bt_data()
    and the Nifty benchmark (_fetch_bt_nifty()) pull from. 2026-07-17: added
    so Backtesting respects the Scanner Data Source setting the same way
    the live scanner does — the benchmark and stock data must come from the
    same provider (see scanner_engine.fetch_nifty()'s docstring). Defaults
    to "yfinance" so existing callers (e.g. the Five Pillars parameter
    sensitivity sweep) are unaffected unless they explicitly opt in.

    extra_pillar_cfg (mode="five_pillars" only): overrides for the ic_*
    "Institutional Continuation (VWAP Reclaim)" settings, layered on top
    of whatever `settings` already carries. Used by the Parameter
    Sensitivity sweep on the Backtest page to test one knob at a time
    without needing a full settings dict.

    checkpoint_cb(trades_df_so_far, rejections_df_so_far, completed, total):
    optional callback fired every `checkpoint_every` completed symbols (and
    once at the end) with the trades/rejections accumulated SO FAR. Callers
    (e.g. the Streamlit page) should use this to persist partial state
    (session_state + Supabase) as the run progresses, so a mid-run kill
    (host timeout, browser disconnect) doesn't lose the whole run — only
    whatever completed since the last checkpoint.

    use_processes: score+simulate is pure CPU work (no network I/O). CPython
    threads don't parallelize CPU-bound code (GIL), so ThreadPoolExecutor
    runs close to single-threaded despite N "workers" — that's the
    ThreadPoolExecutor tradeoff and it's a known, accepted cost.

    Default is now False (changed back 2026-07-15 PM). Earlier the same
    day this was flipped to True (ProcessPoolExecutor) to fix a different
    problem — Phase 2 scoring running effectively single-threaded — but
    that reintroduced a worse failure: ProcessPoolExecutor defaults to
    `fork` on Linux, and forking a process that already has multiple
    threads running (which every Streamlit app does — tornado/session/
    cache threads) can deadlock a child worker on a lock it inherited
    mid-acquisition. Unlike an OOM kill, this doesn't raise
    BrokenProcessPool — the worker just never returns, and as_completed()
    waits on it forever. Confirmed in practice: a 500-symbol run stalled
    at ~32% (mid-scoring) after 20+ minutes with no error, matching this
    failure mode exactly, not the OOM one.

    It also wasn't buying anything: Streamlit Community Cloud provisions
    a single shared vCPU, so multiple processes have no real cores to
    parallelize across — only fork overhead and this deadlock risk, for
    zero wall-clock benefit. If this app ever moves to a host with
    multiple dedicated cores, ProcessPoolExecutor could be revisited, but
    it MUST use `mp_context=multiprocessing.get_context("spawn")`
    (not the fork default) to avoid this exact deadlock — spawn starts a
    fresh interpreter per worker instead of forking the live threaded
    process. Do not just flip this back to True without also setting
    that context.
    """
    if settings:
        hold_days        = settings.get("hold_days",            hold_days)
        workers          = settings.get("workers",              workers)
        min_score        = settings.get("min_score",            min_score)
        tier_filter      = settings.get("bt_tier_filter",       tier_filter)
        buy_type_filter  = settings.get("bt_buy_type_filter",   buy_type_filter)
        rs_positive_only = bool(settings.get("bt_rs_positive_only", rs_positive_only))
        mode             = settings.get("bt_mode",              mode)

    # v13: momentum failure exit and adaptive targets — read from settings
    momentum_exit_enabled = bool((settings or {}).get("momentum_exit_enabled", False))

    # Five Pillars VWAP Reclaim tuning: start from whatever ic_* keys are in
    # `settings` (so backtest matches the live scanner by default), then
    # layer any explicit per-run override on top.
    _fp_cfg = {k: v for k, v in (settings or {}).items() if k.startswith("ic_")}
    if extra_pillar_cfg:
        _fp_cfg.update(extra_pillar_cfg)

    # `workers` is shared with the scanner's I/O-bound ThreadPoolExecutor,
    # where 10 threads is cheap and reasonable. It is NOT a safe value for
    # ProcessPoolExecutor: each process pays a full interpreter start +
    # pandas/numpy/every utils module import, independent of how much work
    # it actually does. 2026-07-15: this exact mismatch (10 processes on a
    # memory-capped host) OOM-killed the app silently mid-run. Cap process
    # workers much lower regardless of what the shared UI setting says;
    # thread workers keep the original wider range.
    if use_processes:
        workers = max(2, min(workers, 4))
    else:
        workers = max(4, min(workers, 20))

    # ── Phase 1: Batch-fetch all data (main thread, no concurrency) ──
    # All HTTP happens here. Workers below do zero network I/O.
    if progress_cb:
        progress_cb(0.0, "Fetching historical data…")

    def _fetch_progress(batch_i, n_batches, n_fetched):
        if progress_cb:
            # Fetch phase occupies 0%–15% of the overall bar.
            pct = 0.15 * (batch_i / n_batches)
            progress_cb(pct, f"Fetching data — batch {batch_i}/{n_batches} ({n_fetched} symbols so far)")

    all_data = fetch_all_bt_data(symbols, years=3, progress_cb=_fetch_progress, source=source)

    nifty = _fetch_bt_nifty(years=3, source=source)    # cached 1h
    # [FIX 2026-09-22] Was: nifty_regime(nifty) -- ONE scalar read from the
    # last bar (effectively "today"), stamped onto every trade regardless
    # of entry date. A trade entered 2024-07-29 was being gated by today's
    # regime, not the regime as of 2024-07-29. See investigation:
    # tier1_prime/elite_tier were 0/558 on a run where they should have
    # tracked ~45% like every prior run -- traced to this line.
    # nifty_regime_val is kept (as the neutral fallback for the live
    # scanner code path, unchanged) but the backtest now passes the full
    # per-date series through so build_indicators() can gate each bar by
    # ITS OWN date's regime. See IndicatorArrays._nifty_regime_arr.
    regime_val          = nifty_regime(nifty)
    nifty_regime_series_ = nifty_regime_series(nifty)
    effective_settings  = dict(settings) if settings else {}
    effective_settings["nifty_regime_val"]      = regime_val
    effective_settings["_nifty_regime_series"]  = nifty_regime_series_

    # [v8.2] Build regime context once so every symbol's signals are filtered
    # by the same regime rules the live scanner applies.  Avoids calibration
    # mismatch between scanner population (regime-filtered) and backtest
    # population (previously unfiltered).
    _apply_regime = bool(effective_settings.get("bt_regime_filter", True))
    # [causal fix] One RegimeContext PER Nifty bar, each built from nifty[:k+1]
    # only (build_regime_context_series). The previous single
    # build_regime_context(nifty) used the final bar + today's VIX/ADX to gate
    # every historical bar. Optional historical VIX can be supplied through
    # settings["_vix_series"]; without it the as-of VIX is the neutral default.
    _regime_ctx_series: "pd.Series | None" = None
    if _apply_regime:
        try:
            _regime_ctx_series = build_regime_context_series(
                nifty, vix_series=effective_settings.get("_vix_series"),
            )
        except Exception:
            _log.exception("run_backtest: as-of regime series failed -- regime filter OFF")
            _regime_ctx_series = None

    if progress_cb:
        progress_cb(0.15, f"Data ready — {len(all_data)} symbols")

    # ── Phase 2: Score + simulate in parallel (CPU-only, no network) ─
    valid_symbols = [s for s in symbols if s in all_data]
    total         = len(valid_symbols)
    completed     = [0]
    c_lock        = threading.Lock()
    all_trades    = []
    t_lock        = threading.Lock()

    all_rejections = []
    _since_checkpoint = 0
    _new_since_checkpoint = []   # trade-frames completed since last checkpoint (delta)

    def _fire_checkpoint(n, force=False):
        """Report whatever has accumulated so far. checkpoint_cb receives
        BOTH the full running trades_df (for UI/session_state display) and
        delta_df (only rows completed since the previous checkpoint — use
        this for appending to Supabase so repeated checkpoints don't
        re-insert the same trades)."""
        nonlocal _since_checkpoint, _new_since_checkpoint
        if checkpoint_cb is None:
            return
        if not force and _since_checkpoint < checkpoint_every:
            return
        _since_checkpoint = 0
        _t = pd.concat(all_trades,     ignore_index=True) if all_trades     else pd.DataFrame()
        _r = pd.concat(all_rejections, ignore_index=True) if all_rejections else pd.DataFrame()
        _delta = pd.concat(_new_since_checkpoint, ignore_index=True) if _new_since_checkpoint else pd.DataFrame()
        _new_since_checkpoint = []
        try:
            checkpoint_cb(_t, _r, _delta, n, total)
        except Exception:
            import logging
            logging.getLogger(__name__).warning("checkpoint_cb failed at %d/%d", n, total, exc_info=True)

    # Defaults to ThreadPoolExecutor (see use_processes docstring above) —
    # GIL-serialized for this CPU-bound work, but safe on Streamlit's
    # multi-threaded runtime. ProcessPoolExecutor remains available
    # (use_processes=True) for hosts with real dedicated multi-core CPUs,
    # but requires mp_context="spawn" there to avoid the fork deadlock.
    Executor = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    _log.info("run_backtest: executor=%s workers=%d symbols=%d",
              Executor.__name__, workers, len(valid_symbols))

    from concurrent.futures.process import BrokenProcessPool

    with Executor(max_workers=workers) as exe:
        futures = {
            exe.submit(
                _score_symbol_worker,
                s, all_data[s], nifty, mode, effective_settings,
                cci_len, cci_ob, cci_os, min_score, tier_filter,
                buy_type_filter, rs_positive_only, _regime_ctx_series,
                hold_days, momentum_exit_enabled, _fp_cfg,
            ): s
            for s in valid_symbols
        }
        # Manual wait()-loop instead of as_completed() so a stalled run is
        # diagnosable: if nothing finishes within STALL_LOG_INTERVAL seconds,
        # log exactly which symbols are still outstanding. With
        # ThreadPoolExecutor specifically, one pathological symbol (unusual
        # real-data edge case) can starve the whole pool via the GIL rather
        # than just its own worker — this turns that from a silent freeze
        # into a named suspect. See 2026-07 hang investigation.
        STALL_LOG_INTERVAL = 60  # seconds
        pending = set(futures)
        pct = 0.15

        while pending:
            done, pending = wait(pending, timeout=STALL_LOG_INTERVAL,
                                  return_when=FIRST_COMPLETED)

            if not done:
                stuck_syms = sorted(futures[f] for f in pending)
                _log.warning(
                    "run_backtest: no completions in %ds — %d/%d symbols "
                    "still pending (possible GIL-starving symbol if "
                    "use_processes=False): %s",
                    STALL_LOG_INTERVAL, len(stuck_syms), total,
                    ", ".join(stuck_syms[:20]) + ("…" if len(stuck_syms) > 20 else ""),
                )
                if progress_cb:
                    progress_cb(min(pct, 1.0),
                                f"Still working — no symbol has finished in "
                                f"{STALL_LOG_INTERVAL}s (see logs for pending list)")
                continue

            for fut in done:
                sym = futures[fut]
                with c_lock:
                    completed[0] += 1
                    n = completed[0]
                # Progress: 15%–100% over scoring phase
                if progress_cb:
                    pct = 0.15 + 0.85 * (n / total)
                    progress_cb(min(pct, 1.0), sym)
                try:
                    _sym, result, rejs = fut.result()
                    if result is not None and not result.empty:
                        with t_lock:
                            all_trades.append(result)
                            _new_since_checkpoint.append(result)
                    if rejs is not None and not rejs.empty:
                        with t_lock:
                            all_rejections.append(rejs)
                except BrokenProcessPool:
                    # A worker process died (most likely OOM-killed by the host).
                    # Surface this loudly and stop instead of letting the run
                    # sit there looking frozen — every other pending future will
                    # raise the same error, so bail out now rather than log it
                    # N times on the way to an identical failure.
                    _log.error(
                        "run_backtest: worker process pool crashed (likely OOM) "
                        "after %d/%d symbols scored with workers=%d. Try lowering "
                        "`workers` further or set use_processes=False.",
                        n, total, workers,
                    )
                    if progress_cb:
                        progress_cb(min(pct, 1.0),
                                    f"ERROR: worker process crashed (likely out of "
                                    f"memory) after {n}/{total} symbols — "
                                    f"try fewer workers or use_processes=False")
                    raise
                except Exception as _exc:
                    _log.warning("backtest inner loop failed for %s: %s", sym, _exc)

                _since_checkpoint += 1
                _fire_checkpoint(n)

    _fire_checkpoint(total, force=True)  # final checkpoint == full result

    trades_df     = pd.concat(all_trades,     ignore_index=True) if all_trades     else pd.DataFrame()
    rejections_df = pd.concat(all_rejections, ignore_index=True) if all_rejections else pd.DataFrame()
    return trades_df, rejections_df


# ══════════════════════════════════════════════════════════════════
#  STATS
# ══════════════════════════════════════════════════════════════════

def _score_bins(trades: pd.DataFrame) -> dict:
    """Validate score buckets: 70-79 / 80-89 / 90+ are the action bands.
    50-69 is included as a baseline (should be weakest).
    Each bin reports: trades, win_rate, avg_pnl, med_pnl, expectancy.
    """
    result = {}
    if "score_at_entry" not in trades.columns:
        return result
    # Bins aligned to action labels: <70 SKIP, 70-79 WATCH, 80-89 BUY, 90+ STRONG BUY
    bins = [(50, 65, "<65 Skip"), (65, 70, "65-69 Watch-"), (70, 80, "70-79 Watch"),
            (80, 90, "80-89 Buy"), (90, 101, "90+ Strong")]
    for lo, hi, label in bins:
        sub = trades[(trades["score_at_entry"] >= lo) & (trades["score_at_entry"] < hi)]
        if sub.empty:
            continue
        w  = sub[sub["pnl_pct"] > 0]
        l  = sub[sub["pnl_pct"] <= 0]
        wr = len(w) / len(sub)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        result[label] = {
            "trades":      len(sub),
            "win_rate":    round(wr * 100, 1),
            "avg_pnl":     round(sub["pnl_pct"].mean(), 2),
            "med_pnl":     round(sub["pnl_pct"].median(), 2),
            "expectancy":  round(wr * aw - (1 - wr) * al, 2),
        }
    return result


def _phase_breakdown(trades: pd.DataFrame) -> dict:
    """Breakdown by trend phase: EMERGING vs ESTABLISHED vs EXTENDED."""
    result = {}
    if "trend_phase" not in trades.columns:
        return result
    for phase, grp in trades.groupby("trend_phase"):
        w = grp[grp["pnl_pct"] > 0]
        l = grp[grp["pnl_pct"] <= 0]
        wr = len(w) / len(grp)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        result[phase] = {
            "trades":      len(grp),
            "win_rate":    round(wr * 100, 1),
            "avg_pnl":     round(grp["pnl_pct"].mean(), 2),
            "med_pnl":     round(grp["pnl_pct"].median(), 2),
            "expectancy":  round(wr * aw - (1 - wr) * al, 2),
        }
    return result


def _trend_age_breakdown(trades: pd.DataFrame) -> dict:
    """Breakdown by trend freshness bands — mirrors the scoring decay curve.
    Bands: Fresh (91-100), Young (71-90), Mature (51-70), Aged (26-50), Extended (0-25).
    Returns per-band win_rate / expectancy / avg_pnl / trade count.
    """
    result = {}
    if "trend_freshness" not in trades.columns:
        return result
    bands = [
        (91, 101, "Fresh 1-10b"),
        (71,  91, "Young 11-30b"),
        (51,  71, "Mature 31-63b"),
        (26,  51, "Aged 64-126b"),
        ( 0,  26, "Extended >126b"),
    ]
    for lo, hi, label in bands:
        sub = trades[(trades["trend_freshness"] >= lo) & (trades["trend_freshness"] < hi)]
        if sub.empty:
            continue
        w  = sub[sub["pnl_pct"] > 0]
        l  = sub[sub["pnl_pct"] <= 0]
        wr = len(w) / len(sub)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        result[label] = {
            "trades":      len(sub),
            "win_rate":    round(wr * 100, 1),
            "avg_pnl":     round(sub["pnl_pct"].mean(), 2),
            "med_pnl":     round(sub["pnl_pct"].median(), 2),
            "expectancy":  round(wr * aw - (1 - wr) * al, 2),
            "freshness_lo": lo,
        }
    return result


def _pattern_contribution(trades: pd.DataFrame) -> dict:
    """Measure incremental contribution of Harmonic and ABCD patterns
    vs the Norm baseline.  For each pattern type, compute:
      - trades, win_rate, avg_pnl, med_pnl, expectancy
      - lift_wr   : win_rate delta vs Norm
      - lift_exp  : expectancy delta vs Norm
    Also returns Norm as the baseline row.
    """
    result = {}
    if "buy_type" not in trades.columns:
        return result

    def _stats(grp):
        if grp.empty:
            return None
        w  = grp[grp["pnl_pct"] > 0]
        l  = grp[grp["pnl_pct"] <= 0]
        wr = len(w) / len(grp)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        return {
            "trades":     len(grp),
            "win_rate":   round(wr * 100, 1),
            "avg_pnl":    round(grp["pnl_pct"].mean(), 2),
            "med_pnl":    round(grp["pnl_pct"].median(), 2),
            "expectancy": round(wr * aw - (1 - wr) * al, 2),
        }

    # Baseline: Norm (non-pattern trend signals)
    norm = _stats(trades[trades["buy_type"] == "Norm"])
    if norm:
        result["Norm"] = norm | {"lift_wr": 0.0, "lift_exp": 0.0}

    norm_wr  = result["Norm"]["win_rate"]  if "Norm" in result else 0.0
    norm_exp = result["Norm"]["expectancy"] if "Norm" in result else 0.0

    for bt in ["Harm", "ABCD", "Fib", "Fib+CCI", "CCI", "CmpBrk"]:
        s = _stats(trades[trades["buy_type"] == bt])
        if s:
            result[bt] = s | {
                "lift_wr":  round(s["win_rate"]   - norm_wr,  1),
                "lift_exp": round(s["expectancy"]  - norm_exp, 2),
            }

    return result


def _bars_band_breakdown(trades: pd.DataFrame) -> dict:
    """Performance breakdown by bars-since-setup banding (v8).

    Answers: do trades entered in 0-3 bars (Actionable) outperform
    those entered 4-7 bars (Late) or 8+ bars (Extended) after the signal?

    Returns dict keyed by band label: Actionable / Late / Extended.
    Each value: {trades, win_rate, avg_pnl, expectancy, lift_wr, lift_exp}
    relative to the overall baseline.
    """
    result = {}
    if "bars_band" not in trades.columns:
        return result

    def _stats(grp):
        if grp.empty:
            return None
        w  = grp[grp["pnl_pct"] > 0]
        l  = grp[grp["pnl_pct"] <= 0]
        wr = len(w) / len(grp)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        return {
            "trades":     len(grp),
            "win_rate":   round(wr * 100, 1),
            "avg_pnl":    round(grp["pnl_pct"].mean(), 2),
            "expectancy": round(wr * aw - (1 - wr) * al, 2),
        }

    # Baseline = all trades
    base = _stats(trades)
    base_wr  = base["win_rate"]  if base else 0.0
    base_exp = base["expectancy"] if base else 0.0

    for band in ("Actionable", "Late", "Extended"):
        grp = trades[trades["bars_band"] == band]
        s = _stats(grp)
        if s:
            result[band] = s | {
                "lift_wr":  round(s["win_rate"]  - base_wr,  1),
                "lift_exp": round(s["expectancy"] - base_exp, 2),
            }
    return result


def _atr_band_breakdown(trades: pd.DataFrame) -> dict:
    """Performance breakdown by ATR-normalised extension band (v9 PRIMARY).

    Answers: do trades where price has moved < 0.5 ATR from trigger (Actionable)
    outperform those 0.5-2 ATR (Late) or > 2 ATR (Extended)?

    Returns dict keyed by band label: Actionable / Late / Extended.
    """
    result = {}
    if "atr_band" not in trades.columns:
        return result

    def _stats(grp):
        if grp.empty:
            return None
        w  = grp[grp["pnl_pct"] > 0]
        l  = grp[grp["pnl_pct"] <= 0]
        wr = len(w) / len(grp)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        gp = w["pnl_pct"].sum() if len(w) else 0.0
        gl = abs(l["pnl_pct"].sum()) if len(l) else 1.0
        return {
            "trades":     len(grp),
            "win_rate":   round(wr * 100, 1),
            "avg_pnl":    round(grp["pnl_pct"].mean(), 2),
            "expectancy": round(wr * aw - (1 - wr) * al, 2),
            "profit_factor": round(gp / gl, 2) if gl > 0 else 0.0,
        }

    base = _stats(trades)
    base_wr  = base["win_rate"]  if base else 0.0
    base_exp = base["expectancy"] if base else 0.0

    for band in ("Actionable", "Late", "Extended"):
        grp = trades[trades["atr_band"] == band]
        s = _stats(grp)
        if s:
            result[band] = s | {
                "lift_wr":  round(s["win_rate"]  - base_wr,  1),
                "lift_exp": round(s["expectancy"] - base_exp, 2),
            }
    return result


def _pct_band_breakdown(trades: pd.DataFrame) -> dict:
    """Performance breakdown by fixed-percentage extension band (comparison reference).

    Thresholds: ≤2% = Actionable, 2-6.5% = Late, >6.5% = Extended.
    These fixed thresholds are volatility-agnostic (retained for comparison only).
    """
    result = {}
    if "pct_band" not in trades.columns:
        # Reconstruct from price_move_since_setup if pct_band not captured
        if "price_move_since_setup" not in trades.columns:
            return result
        trades = trades.copy()
        trades["pct_band"] = trades["price_move_since_setup"].apply(
            lambda x: "Actionable" if x <= 2.0 else ("Late" if x <= 6.5 else "Extended")
        )

    def _stats(grp):
        if grp.empty:
            return None
        w  = grp[grp["pnl_pct"] > 0]
        l  = grp[grp["pnl_pct"] <= 0]
        wr = len(w) / len(grp)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        gp = w["pnl_pct"].sum() if len(w) else 0.0
        gl = abs(l["pnl_pct"].sum()) if len(l) else 1.0
        return {
            "trades":     len(grp),
            "win_rate":   round(wr * 100, 1),
            "avg_pnl":    round(grp["pnl_pct"].mean(), 2),
            "expectancy": round(wr * aw - (1 - wr) * al, 2),
            "profit_factor": round(gp / gl, 2) if gl > 0 else 0.0,
        }

    base = _stats(trades)
    base_wr  = base["win_rate"]  if base else 0.0
    base_exp = base["expectancy"] if base else 0.0

    for band in ("Actionable", "Late", "Extended"):
        grp = trades[trades["pct_band"] == band]
        s = _stats(grp)
        if s:
            result[band] = s | {
                "lift_wr":  round(s["win_rate"]  - base_wr,  1),
                "lift_exp": round(s["expectancy"] - base_exp, 2),
            }
    return result


def build_classification_comparison(trades: pd.DataFrame) -> dict:
    """Generate a three-way comparison report ranking classification methods
    by predictive power for Win Rate, Average Return, Expectancy, Profit Factor.

    Returns:
        {
          "bars_based":   {band: stats, ...},
          "pct_based":    {band: stats, ...},
          "atr_based":    {band: stats, ...},
          "ranking":      {metric: [method_name, ...], ...},   # best→worst
          "separation":   {method: float, ...},                # spread score
        }
    """
    bars_bd = _bars_band_breakdown(trades)
    pct_bd  = _pct_band_breakdown(trades)
    atr_bd  = _atr_band_breakdown(trades)

    def _separation_score(bd: dict) -> dict:
        """Measure predictive power by computing Actionable - Extended spread
        across all four metrics. Higher spread = better classification."""
        act = bd.get("Actionable", {})
        ext = bd.get("Extended", {})
        if not act or not ext:
            return {"wr_spread": 0, "ret_spread": 0, "exp_spread": 0, "pf_spread": 0, "composite": 0}
        wr_sp  = round(act.get("win_rate",   0) - ext.get("win_rate",   0), 1)
        ret_sp = round(act.get("avg_pnl",    0) - ext.get("avg_pnl",    0), 2)
        exp_sp = round(act.get("expectancy", 0) - ext.get("expectancy", 0), 2)
        pf_sp  = round(act.get("profit_factor", 0) - ext.get("profit_factor", 0), 2)
        # Composite: normalise each metric and sum (crude but useful rank)
        composite = round(wr_sp / 10 + ret_sp + exp_sp * 2 + pf_sp / 2, 2)
        return {
            "wr_spread":  wr_sp,
            "ret_spread": ret_sp,
            "exp_spread": exp_sp,
            "pf_spread":  pf_sp,
            "composite":  composite,
        }

    sep = {
        "bars_based": _separation_score(bars_bd),
        "pct_based":  _separation_score(pct_bd),
        "atr_based":  _separation_score(atr_bd),
    }

    def _rank(metric: str) -> list[str]:
        """Rank methods best→worst by Actionable-Extended spread for one metric."""
        key_map = {
            "win_rate":      "wr_spread",
            "avg_return":    "ret_spread",
            "expectancy":    "exp_spread",
            "profit_factor": "pf_spread",
        }
        k = key_map.get(metric, "composite")
        scored = [(m, sep[m].get(k, 0)) for m in ("bars_based", "pct_based", "atr_based")]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [m for m, _ in scored]

    ranking = {
        "win_rate":      _rank("win_rate"),
        "avg_return":    _rank("avg_return"),
        "expectancy":    _rank("expectancy"),
        "profit_factor": _rank("profit_factor"),
        "overall":       _rank("composite"),
    }

    return {
        "bars_based":  bars_bd,
        "pct_based":   pct_bd,
        "atr_based":   atr_bd,
        "separation":  sep,
        "ranking":     ranking,
    }


def _target_category_breakdown(trades: pd.DataFrame) -> dict:
    """
    v12: Performance breakdown by adaptive target category.
    Shows whether Elite / High Conviction / Actionable targets are
    delivering meaningfully different outcomes.
    """
    result = {}
    if "target_category" not in trades.columns:
        return result
    for cat, grp in trades.groupby("target_category"):
        w  = grp[grp["pnl_pct"] > 0]
        l  = grp[grp["pnl_pct"] <= 0]
        wr = len(w) / len(grp)
        aw = w["pnl_pct"].mean() if len(w) else 0.0
        al = abs(l["pnl_pct"].mean()) if len(l) else 0.0
        gp = w["pnl_pct"].sum() if len(w) else 0.0
        gl = abs(l["pnl_pct"].sum()) if len(l) else 1.0
        t_bd = grp["exit_reason"].value_counts().to_dict() if "exit_reason" in grp.columns else {}
        t_pct = round(t_bd.get("TIMEOUT", 0) / len(grp) * 100, 1) if len(grp) else 0.0
        mf_pct= round(t_bd.get("MOMENTUM_FAIL", 0) / len(grp) * 100, 1) if len(grp) else 0.0
        result[cat] = {
            "trades":         len(grp),
            "win_rate":       round(wr * 100, 1),
            "avg_pnl":        round(grp["pnl_pct"].mean(), 2),
            "expectancy":     round(wr * aw - (1 - wr) * al, 2),
            "profit_factor":  round(gp / gl, 2) if gl > 0 else 0.0,
            "timeout_pct":    t_pct,
            "momentum_fail_pct": mf_pct,
            "avg_t1_mult":    round(grp["t1_mult"].mean(), 2) if "t1_mult" in grp.columns else 0.0,
        }
    return result


def _excursion_summary(trades: pd.DataFrame) -> dict:
    """
    v13: Lightweight MFE / MAE summary computed from exit reasons.
    True bar-level excursion data requires price replay; this function
    approximates from known exit types so it works without replay.

    MFE approximation:
      T3 HIT         → MFE ≥ t3_mult  R
      T2 HIT         → MFE ≥ t2_mult  R
      T1 HIT         → MFE ≥ t1_mult  R
      SL TRAIL       → MFE ≥ t1_mult  R  (T1 was hit before trail)
      MOMENTUM_FAIL  → MFE ≈ t1_mult  R  (fired post-T1)
      SL HIT         → MFE ≈ 0.3 R
      TIMEOUT        → MFE ≈ pnl / risk  (bounded 0-4R)
    """
    import numpy as np

    if trades.empty:
        return {}

    df = trades.copy()

    def _mfe(row):
        reason = str(row.get("exit_reason", ""))
        t1m    = float(row.get("t1_mult", 1.5))
        t2m    = float(row.get("t2_mult", 3.0))
        t3m    = float(row.get("t3_mult", 5.0))
        ep     = float(row.get("entry_price", 1))
        pnl    = float(row.get("pnl_pct", 0)) / 100 * ep
        rk_est = ep * 0.03   # ~3% fallback if risk not available
        if   reason == "T3 HIT":        return t3m
        elif reason == "T2 HIT":        return t2m
        elif reason in ("T1 HIT", "SL TRAIL", "MOMENTUM_FAIL"): return t1m
        elif reason == "SL HIT":        return 0.3
        return min(4.0, max(0.0, pnl / max(rk_est, 0.01)))

    df["_mfe"] = df.apply(_mfe, axis=1)

    timeout = df[df["exit_reason"] == "TIMEOUT"]
    tot     = len(df)

    # Timeout decomposition
    td = {}
    if not timeout.empty:
        td["total"]                = len(timeout)
        td["pct_of_all"]           = round(len(timeout) / tot * 100, 1)
        td["A_reached_1R"]         = int((timeout["_mfe"] >= 1.0).sum())
        td["B_reached_2R"]         = int((timeout["_mfe"] >= 2.0).sum())
        td["C_never_1R"]           = int((timeout["_mfe"] <  1.0).sum())
        td["profitable_timeouts"]  = int((timeout["pnl_pct"] > 0).sum())
        td["avg_mfe_r"]            = round(float(timeout["_mfe"].mean()), 2)

    # R-probability curve
    r_probs = {}
    for r_lvl in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        r_probs[f"{r_lvl}R"] = round(float((df["_mfe"] >= r_lvl).mean() * 100), 1)

    # Exit breakdown with percentages
    exit_bd  = df["exit_reason"].value_counts().to_dict()
    exit_pct = {k: round(v / tot * 100, 1) for k, v in exit_bd.items()}

    return {
        "total_trades":     tot,
        "mfe_p50":          round(float(np.percentile(df["_mfe"], 50)), 2),
        "mfe_p75":          round(float(np.percentile(df["_mfe"], 75)), 2),
        "mfe_p90":          round(float(np.percentile(df["_mfe"], 90)), 2),
        "r_achieved_probs": r_probs,
        "timeout_decomp":   td,
        "exit_pct":         exit_pct,
    }


def mfe_ceiling_table(trades: pd.DataFrame, min_bucket_n: int = 15) -> dict:
    """
    v14: Empirical MFE ceiling table — dimension 1 of the target-engine
    redesign (see adaptive_target_engine.py redesign notes).

    Unlike _excursion_summary() above (which *infers* MFE from which
    target was hit — circular, since it's built from the very heuristic
    tiers it's meant to replace), this reads the true bar-level `mfe_r`
    / `pause_r` columns written by simulate_trades(): the actual best
    price reached in the hold window, independent of T1/SL/target logic.

    Buckets by (target_category, atr_band) — both already attached to
    every trade row, so no extra joins are needed. For each bucket:
      - mfe_r_p50/p75/p90   : full-window run-up percentiles (the true
                               ceiling — "how far could this have gone")
      - pause_r_p50/p75/p90 : run-up captured before the first >=1 ATR
                               giveback (the "before its next meaningful
                               pause" distance — usually the more useful
                               number for setting T1/T2)
      - n                   : sample size (buckets under min_bucket_n
                               are flagged, not dropped, so thin data is
                               visible rather than silently trusted)

    Falls back to an empty dict if the trades frame predates the v14
    mfe_r/pause_r columns (e.g. a cached backtest run) — call sites
    should check for this and fall back to _excursion_summary().
    """
    if trades.empty or "mfe_r" not in trades.columns or "pause_r" not in trades.columns:
        return {}

    df = trades.copy()
    cat_col = "target_category" if "target_category" in df.columns else None
    band_col = "atr_band" if "atr_band" in df.columns else None
    if cat_col is None:
        return {}

    group_cols = [c for c in (cat_col, band_col) if c is not None]
    rows = []
    for keys, grp in df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        n = len(grp)
        row = dict(zip(group_cols, keys))
        row.update({
            "n":             n,
            "thin_sample":   n < min_bucket_n,
            "mfe_r_p50":     round(float(np.percentile(grp["mfe_r"], 50)), 2),
            "mfe_r_p75":     round(float(np.percentile(grp["mfe_r"], 75)), 2),
            "mfe_r_p90":     round(float(np.percentile(grp["mfe_r"], 90)), 2),
            "pause_r_p50":   round(float(np.percentile(grp["pause_r"], 50)), 2),
            "pause_r_p75":   round(float(np.percentile(grp["pause_r"], 75)), 2),
            "pause_r_p90":   round(float(np.percentile(grp["pause_r"], 90)), 2),
            "mae_r_p50":     round(float(np.percentile(grp["mae_r"], 50)), 2) if "mae_r" in grp.columns else None,
        })
        rows.append(row)

    return {
        "buckets":    rows,
        "group_cols": group_cols,
        "overall": {
            "n":           len(df),
            "mfe_r_p50":   round(float(np.percentile(df["mfe_r"], 50)), 2),
            "mfe_r_p75":   round(float(np.percentile(df["mfe_r"], 75)), 2),
            "mfe_r_p90":   round(float(np.percentile(df["mfe_r"], 90)), 2),
            "pause_r_p50": round(float(np.percentile(df["pause_r"], 50)), 2),
            "pause_r_p75": round(float(np.percentile(df["pause_r"], 75)), 2),
            "pause_r_p90": round(float(np.percentile(df["pause_r"], 90)), 2),
        },
    }


def compute_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {}

    total = len(trades)
    wins  = trades[trades["pnl_pct"] > 0]
    loss  = trades[trades["pnl_pct"] <= 0]

    win_rate     = round(len(wins) / total * 100, 1)
    avg_win      = round(wins["pnl_pct"].mean(),  2) if len(wins) else 0
    avg_loss     = round(loss["pnl_pct"].mean(),  2) if len(loss) else 0
    gross_profit = wins["pnl_pct"].sum()               if len(wins) else 0
    gross_loss   = abs(loss["pnl_pct"].sum())          if len(loss) else 1
    pf           = round(gross_profit / gross_loss, 2) if gross_loss else 0
    rr           = round(abs(avg_win / avg_loss),   2) if avg_loss   else 0
    expectancy   = round(
        (win_rate / 100 * avg_win) - ((100 - win_rate) / 100 * abs(avg_loss)), 2
    )

    def _col_bool(col):
        """BUG-5 fix: safe column access returning a bool Series."""
        if col in trades.columns:
            return trades[col].astype(bool)
        return pd.Series(False, index=trades.index)

    def _slice(col):
        sub = trades[_col_bool(col)]
        if sub.empty:
            return {"trades": 0, "win_rate": 0, "avg_pnl": 0}
        w = sub[sub["pnl_pct"] > 0]
        return {
            "trades":   len(sub),
            "win_rate": round(len(w) / len(sub) * 100, 1),
            "avg_pnl":  round(sub["pnl_pct"].mean(), 2),
        }

    setup_stats = {}
    if "setup" in trades.columns:
        for setup, grp in trades.groupby("setup"):
            w = grp[grp["pnl_pct"] > 0]
            setup_stats[setup] = {
                "trades":   len(grp),
                "win_rate": round(len(w) / len(grp) * 100, 1),
                "avg_pnl":  round(grp["pnl_pct"].mean(), 2),
            }

    buy_type_stats = {}
    if "buy_type" in trades.columns:
        for bt, grp in trades.groupby("buy_type"):
            w   = grp[grp["pnl_pct"] > 0]
            l   = grp[grp["pnl_pct"] <= 0]
            gross_win  = w["pnl_pct"].sum()
            gross_loss = abs(l["pnl_pct"].sum())
            buy_type_stats[bt] = {
                "trades":      len(grp),
                "win_rate":    round(len(w) / len(grp) * 100, 1),
                "avg_pnl":     round(grp["pnl_pct"].mean(), 2),
                "expectancy":  round(
                    (len(w) / len(grp)) * grp.loc[grp["pnl_pct"] > 0,  "pnl_pct"].mean()
                    + (len(l) / len(grp)) * grp.loc[grp["pnl_pct"] <= 0, "pnl_pct"].mean()
                    if len(grp) > 0 else 0, 2),
                "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
            }

    # ── T1Pullback (structural entry) diagnostics ─────────────────
    # Tracks trades where Tier-1 Path A fired but norm_score < 65 left
    # no momentum buy_type.  Key metrics for the tighten-vs-keep decision.
    t1pullback_stats: dict = {}
    if "structural_entry" in trades.columns:
        _se = trades[trades["structural_entry"] == True]
        if len(_se) > 0:
            _se_w = _se[_se["pnl_pct"] > 0]
            _se_l = _se[_se["pnl_pct"] <= 0]
            _gw   = _se_w["pnl_pct"].sum()
            _gl   = abs(_se_l["pnl_pct"].sum())
            t1pullback_stats = {
                "trades":        len(_se),
                "win_rate":      round(len(_se_w) / len(_se) * 100, 1),
                "avg_pnl":       round(_se["pnl_pct"].mean(), 2),
                "avg_win":       round(_se_w["pnl_pct"].mean(), 2) if len(_se_w) else 0,
                "avg_loss":      round(_se_l["pnl_pct"].mean(), 2) if len(_se_l) else 0,
                "expectancy":    round(
                    (len(_se_w) / len(_se)) * (_se_w["pnl_pct"].mean() if len(_se_w) else 0)
                    + (len(_se_l) / len(_se)) * (_se_l["pnl_pct"].mean() if len(_se_l) else 0),
                    2),
                "profit_factor": round(_gw / _gl, 2) if _gl > 0 else None,
                "score_mean":    round(_se["score_at_entry"].mean(), 1) if "score_at_entry" in _se.columns else None,
                "score_range":   [int(_se["score_at_entry"].min()), int(_se["score_at_entry"].max())] if "score_at_entry" in _se.columns else None,
                "exit_breakdown": _se["exit_reason"].value_counts().to_dict(),
            }

    return {
        "total_trades":       total,
        "win_rate":           win_rate,
        "avg_win":            avg_win,
        "avg_loss":           avg_loss,
        "avg_pnl":            round(trades["pnl_pct"].mean(), 2),
        "total_pnl":          round(trades["pnl_pct"].sum(),  2),
        "risk_reward":        rr,
        "expectancy":         expectancy,
        "profit_factor":      pf,
        "best_trade":         round(trades["pnl_pct"].max(), 2),
        "worst_trade":        round(trades["pnl_pct"].min(), 2),
        "exit_breakdown":     trades["exit_reason"].value_counts().to_dict(),
        "elite_trades":       int(_col_bool("elite_tier").sum()),
        "t1_prime_trades":    int(_col_bool("tier1_prime").sum()),
        "t2_momentum_trades": int(_col_bool("tier2_momentum").sum()),
        "squeeze_trades":     int(_col_bool("squeeze_release").sum()),
        "rs_positive_trades": int(_col_bool("rs_positive").sum()),
        "elite_stats":        _slice("elite_tier"),
        "t1_prime_stats":     _slice("tier1_prime"),
        "t2_momentum_stats":  _slice("tier2_momentum"),
        "squeeze_stats":      _slice("squeeze_release"),
        "rs_positive_stats":  _slice("rs_positive"),
        "setup_stats":        setup_stats,
        "buy_type_stats":     buy_type_stats,
        "t1pullback_stats":   t1pullback_stats,
        "structural_entry_trades": int(trades["structural_entry"].sum()) if "structural_entry" in trades.columns else 0,
        "fresh_base_stats":   _slice("fresh_base"),
        "rs_top10_stats":     _slice("rs_top_decile"),
        # Score-bin validation: 70-79 / 80-89 / 90+ action bands
        "score_bin_stats":       _score_bins(trades),
        # Trend phase breakdown (EMERGING / ESTABLISHED / EXTENDED)
        "phase_stats":           _phase_breakdown(trades),
        # Trend age / freshness breakdown (Fresh → Extended)
        "trend_age_stats":       _trend_age_breakdown(trades),
        # Pattern contribution vs Norm baseline
        "pattern_stats":         _pattern_contribution(trades),
        # Bars-since-setup banding: retained as secondary reference (v8)
        "bars_band_stats":        _bars_band_breakdown(trades),
        # ATR-normalised extension banding (v9 PRIMARY freshness metric)
        "atr_band_stats":         _atr_band_breakdown(trades),
        # Percentage-based banding (retained for comparison)
        "pct_band_stats":         _pct_band_breakdown(trades),
        # Three-way classification comparison with predictive power ranking
        "classification_comparison": build_classification_comparison(trades),
        # v12/v13: adaptive target category breakdown + excursion stats
        "target_category_stats":   _target_category_breakdown(trades),
        "excursion_stats":         _excursion_summary(trades),
        # v14: true-MFE empirical ceiling table (dimension 1 of the
        # target-engine redesign) — empty dict on cached pre-v14 runs.
        "mfe_ceiling_table":       mfe_ceiling_table(trades),
    }


# ══════════════════════════════════════════════════════════════════
#  VWAP RECLAIM ANALYSIS REPORT
# ══════════════════════════════════════════════════════════════════

def build_vwap_reclaim_analysis(trades: pd.DataFrame) -> dict:
    """
    Generate the VWAP Reclaim Analysis report from a completed trades DataFrame.

    Breaks down Win Rate, Profit Factor, Expectancy, Average R, Average Hold Time,
    Max Drawdown, Timeout%, SL%, T1%, T2%, T3% by:
      - Reaction Strength bucket  (0-25 / 25-50 / 50-75 / 75-100)
      - Pattern Age               (0 / 1 / 2 / 3+)
      - Confluence                (True / False)
      - ATR Touch Distance        (0-0.10 / 0.10-0.25 / 0.25-0.50)
      - Trend (EMA20>EMA50)       (True / False)  — proxied by rs_positive field
      - VWAP Direction            (Rising / Flat / Falling) — from vwap_rising field
    """
    if trades.empty:
        return {"available": False, "reason": "no trades"}

    if "vwap_touch" not in trades.columns:
        return {"available": False, "reason": "no VWAP reclaim data (non-Five Pillars mode)"}

    def _metrics(subset: pd.DataFrame) -> dict:
        if subset.empty:
            return {"count": 0}
        n         = len(subset)
        wins      = subset[subset["pnl_pct"] > 0]
        losses    = subset[subset["pnl_pct"] <= 0]
        win_rate  = round(len(wins) / n * 100, 1)
        avg_win   = float(wins["pnl_pct"].mean()) if len(wins) else 0.0
        avg_loss  = float(losses["pnl_pct"].mean()) if len(losses) else 0.0
        gross_win = float(wins["pnl_pct"].sum()) if len(wins) else 0.0
        gross_los = abs(float(losses["pnl_pct"].sum())) if len(losses) else 1e-9
        pf        = round(gross_win / gross_los, 2) if gross_los > 0 else float("inf")
        expectancy = round(win_rate / 100 * avg_win + (1 - win_rate / 100) * avg_loss, 2)

        # Hold time
        def _hold(row):
            try:
                return (pd.Timestamp(row["exit_date"]) - pd.Timestamp(row["entry_date"])).days
            except Exception:
                return 0
        holds = subset.apply(_hold, axis=1)
        avg_hold = round(float(holds.mean()), 1)

        # Exit reason breakdown
        reasons = subset["exit_reason"].value_counts(normalize=True) * 100
        timeout_pct = round(float(reasons.get("TIMEOUT", 0)), 1)
        sl_pct      = round(float(reasons.get("SL HIT",  0)) + float(reasons.get("SL TRAIL", 0)), 1)
        t1_pct      = round(float(reasons.get("T1 HIT",  0)), 1)
        t2_pct      = round(float(reasons.get("T2 HIT",  0)), 1)
        t3_pct      = round(float(reasons.get("T3 HIT",  0)), 1)

        # Max drawdown (simple: worst single trade)
        max_dd = round(float(subset["pnl_pct"].min()), 2)

        # Average R (pnl / (entry - sl) per trade)
        if "rr_actual" in subset.columns:
            avg_r = round(float(subset["rr_actual"].mean()), 2)
        else:
            avg_r = 0.0

        return {
            "count":       n,
            "win_rate":    win_rate,
            "profit_factor": pf,
            "expectancy":  expectancy,
            "avg_r":       avg_r,
            "avg_hold":    avg_hold,
            "max_drawdown": max_dd,
            "timeout_pct": timeout_pct,
            "sl_pct":      sl_pct,
            "t1_pct":      t1_pct,
            "t2_pct":      t2_pct,
            "t3_pct":      t3_pct,
        }

    # ── Reaction Strength buckets ────────────────────────────────────────
    def _rs_bucket(rs):
        if rs < 25:   return "0-25"
        if rs < 50:   return "25-50"
        if rs < 75:   return "50-75"
        return "75-100"

    reaction_col = "reaction_strength" if "reaction_strength" in trades.columns else None
    reaction_breakdown = {}
    if reaction_col:
        for bucket in ["0-25", "25-50", "50-75", "75-100"]:
            sub = trades[trades[reaction_col].apply(_rs_bucket) == bucket]
            reaction_breakdown[bucket] = _metrics(sub)

    # ── Pattern Age ──────────────────────────────────────────────────────
    age_breakdown = {}
    if "pattern_age" in trades.columns:
        for age_label, mask in [
            ("0",  trades["pattern_age"] == 0),
            ("1",  trades["pattern_age"] == 1),
            ("2",  trades["pattern_age"] == 2),
            ("3+", trades["pattern_age"] >= 3),
        ]:
            age_breakdown[age_label] = _metrics(trades[mask])

    # ── Confluence ───────────────────────────────────────────────────────
    confluence_breakdown = {}
    if "confluence" in trades.columns:
        confluence_breakdown["True"]  = _metrics(trades[trades["confluence"] == True])
        confluence_breakdown["False"] = _metrics(trades[trades["confluence"] == False])

    # ── Touch Distance (ATR) ─────────────────────────────────────────────
    dist_breakdown = {}
    if "touch_distance_atr" in trades.columns:
        for label, lo, hi in [
            ("0-0.10",    0.00, 0.10),
            ("0.10-0.25", 0.10, 0.25),
            ("0.25-0.50", 0.25, 0.50),
        ]:
            sub = trades[(trades["touch_distance_atr"] >= lo) &
                         (trades["touch_distance_atr"] < hi)]
            dist_breakdown[label] = _metrics(sub)

    # ── VWAP Direction ───────────────────────────────────────────────────
    vwap_dir_breakdown = {}
    if "vwap_rising" in trades.columns:
        vwap_dir_breakdown["Rising"]  = _metrics(trades[trades["vwap_rising"] == True])
        vwap_dir_breakdown["Falling"] = _metrics(trades[trades["vwap_rising"] == False])

    # ── VWAP Touch vs No Touch ───────────────────────────────────────────
    touch_breakdown = {}
    if "vwap_touch" in trades.columns:
        touch_breakdown["Touch"]    = _metrics(trades[trades["vwap_touch"] == True])
        touch_breakdown["No Touch"] = _metrics(trades[trades["vwap_touch"] == False])

    return {
        "available":           True,
        "total_trades":        len(trades),
        "overall":             _metrics(trades),
        "by_reaction_strength": reaction_breakdown,
        "by_pattern_age":       age_breakdown,
        "by_confluence":        confluence_breakdown,
        "by_touch_distance_atr": dist_breakdown,
        "by_vwap_direction":    vwap_dir_breakdown,
        "by_vwap_touch":        touch_breakdown,
    }
