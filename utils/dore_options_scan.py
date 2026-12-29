"""
utils/dore_options_scan.py — DORE Technical Engine (Stage 1 of 2)
────────────────────────────────────────────────────────────────────────────
[2026-07-31, restructured 2026-08-05 per DORE Integration spec] This is the
glue that makes utils.dore_options_engine reachable from the running app.
On its own, dore_options_engine.py is a pure, unimported function library
— this module is the ONE place that:

    1. Reads MasterScanner's own scan output (the "live_scanner" snapshot
       utils.scan_state already produces every cycle) instead of building
       a new/duplicate universe funnel.
    2. Fetches the two pieces DORE needs to produce a TECHNICAL plan
       (option chain — for strike interval/expiry/liquidity gating —
       and recent OHLCV for EMA9/21) via the SAME batch fetchers
       utils/fo_scan.py already uses, so this adds no new rate-limit
       pressure pattern.
    3. Calls utils.dore_options_engine.compute_dore_trade_plan() once per
       symbol and hands the ranked result to utils.scan_state.save_snapshot()
       under its OWN section ("dore_technical_plans") — deliberately
       separate from "fo_scan" (DORE 2.0's snapshot), so this ships
       without touching or risking the existing DORE 2.0 pipeline at all.

Two-stage pipeline (DORE Integration with Live Scanner & Market
Intelligence — see MasterScanner_DORE_Integration_Spec.docx)
──────────────────────────────────────────────────────────────
This module is now Stage 1 ONLY — the Technical Decision Stage. It is no
longer run on its own standalone 60s schedule (that was the "standalone
DORE scheduler" the spec eliminates — see scheduler/scan_worker.py's
module docstring). Instead compute_dore_technical_plans() is called
exactly ONCE per Live Scanner cycle (every 5 minutes), immediately after
the final F&O-eligible batch of that cycle finishes — see
scheduler/scan_worker.py's _run_live_scanner_loop. This is the only place
EMA9/21 (Leadership), Conviction, Entry Quality, Strike Recommendation,
Expected Move, Target, Stop Loss, Risk/Reward, Confidence and the
Technical Recommendation are computed; nothing recomputes them anywhere
else, so there is no duplicate OHLCV/indicator work.

Stage 2 — the Live Market Refresh Stage — lives in utils/dore_live_state.py
and runs every 60 seconds from Market Intelligence's own job. It reads
this stage's output (the "dore_technical_plans" snapshot) and refreshes
ONLY the market-dependent fields (Current Premium, Premium %, OI, Volume,
IV, POP, Drift %, Entry Trigger Status, Current Risk/Reward) — it never
re-runs qualification/EMA/strike-selection logic. See that module's
docstring for the full split.

compute_dore_options_scan() is kept as a thin backward-compatible alias
of compute_dore_technical_plans() for any external caller that hasn't
been updated yet — new code should call compute_dore_technical_plans()
directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from utils.pct_change import fresh_pct_chg, to_finite
from utils.upstox_budget import critical as _upstox_critical
from utils.dore_options_engine import (
    DoreOptionsSettings, DORE_OPTIONS_DEFAULTS, IVContext,
    compute_dore_trade_plan, rank_recommendations,
    OptionTradePlan, DoreRejection,
)

from utils import option_validation
from utils.time_utils import now_ist
logger = logging.getLogger(__name__)

_INDICES = ("NIFTY", "SENSEX", "BANKNIFTY")


def _build_index_scan_rows(settings: Optional[dict] = None) -> dict:
    """[Fix, 2026-08-26, SG report] NIFTY/SENSEX/BANKNIFTY were never
    reaching this pipeline at all: `live_pool` is seeded from the
    "live_scanner" snapshot, and utils.scanner_engine's own scan
    universe (NIFTY500_SYMBOLS) is a pure equity list — indices are
    only ever touched there as regime/context inputs (fetch_index_
    quote / fetch_index_ohlcv_upstox for the dashboard cards and the
    Nifty-regime classifier), never as scannable symbols in their own
    right. So `index_symbols = [s for s in live_pool if s in
    _INDICES]` further down in this module was silently empty every
    cycle — not rejected, never even attempted, and neither a plan
    nor a DoreRejection ever got produced or persisted for them. (A
    2026-08-20 comment in utils.dore_options_engine describing
    NIFTY/SENSEX/BANKNIFTY NoLiquidity rejections "confirmed via Neon,
    every cycle" reflects an earlier state of the world, before the
    live_scanner universe was narrowed to equities-only — that path
    has been silently dead since.)

    This builds one real scan row per index by running the SAME
    scorer real stocks go through — utils.scanner_engine.score_stock()
    — against each index's own daily OHLCV (utils.scanner_engine.
    fetch_nifty_ohlcv/fetch_sensex_ohlcv/fetch_banknifty_ohlcv, source=
    "upstox", same provider the rest of DORE already uses), benchmarked
    against the Nifty close series exactly as run_scanner() does for
    every stock. score_stock() needs >=210 daily bars; period="1y" is
    already what run_scanner() requests for stocks, kept identical here
    so index rows carry genuinely comparable Conviction/EntryQuality/
    TrendPhase fields instead of synthetic placeholders.

    Returns {symbol: row} for whichever indices scored successfully —
    never raises; a single index's OHLCV/scoring failure is logged and
    that index is simply omitted this cycle (fail-soft, matching every
    other per-symbol failure path in this module).

    [Known limitation, flagged 2026-09-09, not fixed here] All three
    index rows — including NIFTY's own — are scored against
    `nifty_series` (fetch_nifty()) as the relative-strength benchmark.
    For SENSEX/BANKNIFTY that's a reasonable broad-market read; for the
    NIFTY row itself it's self-comparison (RS vs itself = ~0 every
    cycle), which quietly caps the RS-derived slice of setup_conviction
    (see utils.dore_options_engine.setup_aware_conviction()) regardless
    of real market conditions. Not patched here: swapping in SENSEX as
    NIFTY's benchmark isn't a real fix (the two are ~99% correlated —
    "RS vs SENSEX" is barely less degenerate than "RS vs itself"), and
    special-casing NIFTY inside the equity conviction formulas is a
    bigger, riskier change than this pass's scope. See
    utils.dore_options_engine.DoreOptionsSettings.index_w_conviction's
    docstring for the compensating fix that WAS applied (down-weighting
    conviction/entry-quality for indices generally, in final_score()).
    """
    from utils.scanner_engine import (
        fetch_nifty, fetch_nifty_ohlcv, fetch_sensex_ohlcv,
        fetch_banknifty_ohlcv, score_stock,
    )

    rows: dict = {}
    try:
        nifty_series = fetch_nifty(period="1y", source="upstox")
    except Exception:
        logger.exception("[dore_options_scan] index scan rows: fetch_nifty benchmark failed — "
                          "skipping index injection this cycle")
        return rows
    if nifty_series is None or nifty_series.empty:
        logger.warning("[dore_options_scan] index scan rows: empty Nifty benchmark series — "
                        "skipping index injection this cycle")
        return rows

    _fetchers = {
        "NIFTY": lambda: fetch_nifty_ohlcv(period="1y", source="upstox"),
        "SENSEX": lambda: fetch_sensex_ohlcv(period="1y", source="upstox"),
        "BANKNIFTY": lambda: fetch_banknifty_ohlcv(period="1y", source="upstox"),
    }
    for idx, fetch_fn in _fetchers.items():
        try:
            df = fetch_fn()
            if df is None or df.empty:
                logger.warning("[dore_options_scan] index scan rows: %s OHLCV fetch "
                                "returned empty — skipping this cycle", idx)
                continue
            # [2026-11-25] bypass_prescreen=True: score_stock()'s leadership prescreen exists to
            # save compute across ~500 stocks by dropping weak relative-strength laggards. It must
            # not gate three indices: a SENSEX/BANKNIFTY that lags Nifty AND is falling (RS
            # composite <= -2% with EMA20 < EMA50) was rejected here -- and the early-momentum
            # override can't rescue it, since index feeds carry no volume -- so the row came back
            # empty and DORE never saw the index, exactly when a PE idea is wanted. (NIFTY is
            # scored against itself, RS = 0, so it always passed; this affected the other two.)
            # The full score is still computed; direction comes from DORE's own EMA momentum.
            row = score_stock(df, nifty_series, settings=settings, symbol=idx, bypass_prescreen=True)
            if not row:
                logger.warning("[dore_options_scan] index scan rows: score_stock produced "
                                "nothing for %s (likely <210 bars) — skipping this cycle", idx)
                continue
            row["Stock"] = idx
            rows[idx] = row
        except Exception:
            logger.exception("[dore_options_scan] index scan rows: scoring failed for %s — "
                              "skipping this cycle", idx)

    if rows:
        logger.info("[dore_options_scan] index scan rows: built %d/%d index rows (%s)",
                    len(rows), len(_fetchers), ", ".join(sorted(rows)))
    return rows


# ══════════════════════════════════════════════════════════════════
#  Small local helpers (kept local, not imported from utils.dore_engine,
#  to keep this engine's dependency graph fully independent — see the
#  module docstring in utils/dore_options_engine.py).
# ══════════════════════════════════════════════════════════════════

def _ist_today():
    from utils.nse_calendar import ist_today
    return ist_today()


def _calendar_days_to_expiry(expiry_str: str) -> int:
    """Delegates to utils.nse_calendar (the single DTE implementation)."""
    from utils.nse_calendar import calendar_days_to_expiry
    return calendar_days_to_expiry(expiry_str)


def _futures_basis(spot_df, fut_df) -> Optional[float]:
    """Futures close minus spot close on their latest common date, else None
    (the engine then falls back to the last close of each series)."""
    try:
        s = {pd.Timestamp(i).date(): float(v) for i, v in spot_df["close"].items()}
        f = {pd.Timestamp(i).date(): float(v) for i, v in fut_df["close"].items()}
        last = max(s.keys() & f.keys())
        return f[last] - s[last]
    except Exception:
        return None


def _days_to_expiry(expiry_str: str) -> int:
    """Holiday-adjusted days to expiry — delegates to utils.nse_calendar
    (the single DTE implementation). See that module for semantics."""
    from utils.nse_calendar import days_to_expiry
    return days_to_expiry(expiry_str)


def _load_settings(cfg: Optional[DoreOptionsSettings]) -> DoreOptionsSettings:
    # [Audit 2026-10-27] Removed the st.session_state["dore_options_settings"]
    # override: nothing ever wrote it, and the persistence/live-state layers
    # read DORE_OPTIONS_DEFAULTS directly, so an override could only ever have
    # reached the scan stage and left the rest of the lifecycle on defaults.
    # Pass `cfg` explicitly (tests/backtests) or change the defaults.
    return cfg if cfg is not None else DORE_OPTIONS_DEFAULTS


@dataclass
class ShortlistWeights:
    """Weights for the option-chain-fetch shortlist (see note below —
    this is a COST allocation heuristic, not a qualification score, so
    it's deliberately kept separate from DoreOptionsSettings' Stage-1/
    Stage-8 weights)."""
    conviction:        float = 0.30
    entry_quality:     float = 0.20
    pct_move_today:    float = 0.20
    volume_expansion:  float = 0.15
    recent_momentum:   float = 0.15


SHORTLIST_DEFAULTS = ShortlistWeights()

# [2026-08-04, SG request] Squeeze-release shortlist exemption (see
# compute_dore_technical_plans below): only symbols scoring above this
# on MasterScanner's own composite ("Score" — scoring_core.norm_score,
# 0-100) qualify, and even then only the top N of that day's releases
# by _shortlist_score get the guaranteed floor — the rest fall back
# into the normal ranked competition rather than being dropped
# outright. See top_dore_trade_plans' squeeze_release_symbols
# docstring for why this needs a floor rather than just a score boost,
# and this constant's own reasoning: uncapped, a market-wide vol-crush
# day could fire 30-50+ releases at once and blow the shortlist's
# fetch budget several times over.
_SQUEEZE_RELEASE_MIN_SCORE = 60
_SQUEEZE_RELEASE_MAX_EXEMPT = 10


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _shortlist_score(row: dict, w: ShortlistWeights) -> float:
    """0-100ish composite used ONLY to decide which candidates get this
    cycle's (expensive) option-chain fetch. Conviction and Entry
    Quality still carry the most weight, but today's %-move, volume
    expansion, and recent momentum are folded in so the fetch budget
    is spent on names that are actually moving right now, not just
    names that scored well on a slower-moving equity setup.
    """
    conv = float(row.get("CV1_Conviction") or row.get("Conviction") or 0.0)
    eq = float(row.get("CV1_EntryQuality_Norm") or row.get("CV1_EntryQuality") or row.get("EntryQuality") or 0.0)

    # Today's % move — magnitude matters (up or down), not direction.
    # fresh_pct_chg: NaN/stale-bar -> None (NaN is truthy, so the old `a or b`
    # chain let it through and poisoned the score); a real 0.0 is kept.
    _chg = fresh_pct_chg(row)
    if _chg is None and to_finite(row.get("%Chg")) is None and to_finite(row.get("%Change")) is None:
        _chg = to_finite(row.get("PctChange"))
    pct_move = abs(_chg or 0.0)
    # 0% -> 0, 5%+ move -> saturates at 1.0.
    pct_move_norm = _clamp01(pct_move / 5.0) * 100

    # Volume expansion — _vol_ratio is volume vs its own average
    # (>1.0 = expanding). 1x -> 0, 3x+ -> saturates at 1.0.
    vol_ratio = float(row.get("_vol_ratio") or row.get("Volume") or 1.0)
    vol_norm = _clamp01((vol_ratio - 1.0) / 2.0) * 100

    # Recent momentum — shortest-lookback momentum MasterScanner
    # already computes (_mom1), magnitude only, same 5%-saturation
    # scale as %-move.
    mom = abs(float(row.get("_mom1") or 0.0))
    mom_norm = _clamp01(mom / 5.0) * 100

    return (
        conv * w.conviction +
        eq * w.entry_quality +
        pct_move_norm * w.pct_move_today +
        vol_norm * w.volume_expansion +
        mom_norm * w.recent_momentum
    )


# ══════════════════════════════════════════════════════════════════
#  Shortlist — DORE reads every MasterScanner candidate (Improvement
#  #1: no hard qualification gate). This used to also cap the live
#  option-chain fetch to the top N candidates by a lightweight
#  pre-rank each cycle, as a COST shortlist (not a quality filter) —
#  the concern was Upstox 429s on the option-chain endpoint. That's no
#  longer the binding constraint: `utils/upstox_client.py`'s option-
#  chain fetcher has its own dedicated 3 req/s token-bucket rate
#  limiter with retry/backoff (see `_get_option_chain_with_retry`),
#  independent of the general 20 req/s candle/quote budget, so it's
#  safe against 429s regardless of how many symbols are queued.
#
#  [2026-09-23, SG request] `max_symbols=None` (the new default from
#  `top_dore_trade_plans`) removes the cap entirely — every live-pool
#  stock symbol reaches the option-chain fetch each cycle, rate-limited
#  but not truncated. Passing an int restores the old score-based
#  shortlist behavior (kept for callers who still want a cost cutoff,
#  e.g. a constrained Upstox plan).
#
#  Pre-rank blends (only used when max_symbols is an int): Conviction,
#  Entry Quality, today's %-move, volume expansion, and recent
#  momentum (see ShortlistWeights / _shortlist_score above).
#
#  2026-08-02: `always_include` exempts symbols with an already-OPEN
#  DoreOptionsPlan from this cost cutoff entirely (only relevant when
#  a cap is set — see above). Before this, an open plan and a fresh
#  candidate competed on identical terms — a plan minted on a strong
#  day could later cool off on today's %-move/volume/momentum, drop
#  out of the top N, and then NEVER get its last_premium/last_seen_at
#  refreshed again (Active Plans tab shows "Never reproduced" / "—"
#  indefinitely even though the position is still open — see
#  utils/dore_options_persistence.py's docstrings). An open position
#  isn't optional discovery work; its premium/P&L needs refreshing
#  regardless of how it scores today. These symbols are added on top
#  of the top-`max_symbols` cut, so they never displace a fresh
#  candidate's slot and never count against the budget — this is a
#  floor, not part of the ranked competition.
# ══════════════════════════════════════════════════════════════════

def _shortlist_for_option_chain(
    live_pool: dict,
    max_symbols: Optional[int],
    weights: Optional[ShortlistWeights] = None,
    always_include: Optional[set] = None,
) -> list[str]:
    symbols = [s for s in live_pool.keys() if s not in _INDICES]
    always = {s for s in (always_include or ()) if s in live_pool and s not in _INDICES}

    # No cap: every symbol reaches the option-chain fetch. `always`
    # doesn't need special handling here — it's already a subset of
    # `symbols` (or not in live_pool at all, filtered out above).
    if max_symbols is None or len(symbols) <= max_symbols:
        return symbols

    w = weights or SHORTLIST_DEFAULTS

    def _rank_key(sym: str) -> float:
        return _shortlist_score(live_pool[sym], w)

    ranked = sorted(symbols, key=_rank_key, reverse=True)[:max_symbols]
    if not always:
        return ranked

    # Exempt symbols on top of the ranked cut, preserving rank order
    # for the ranked portion and appending the rest.
    ranked_set = set(ranked)
    exempted = [s for s in always if s not in ranked_set]
    if exempted:
        logger.debug(
            "[DORE Options] %d open-plan symbol(s) exempted onto this cycle's "
            "shortlist despite ranking outside the top %d: %s",
            len(exempted), max_symbols, sorted(exempted),
        )
    return ranked + exempted


# ══════════════════════════════════════════════════════════════════
#  Main entry point — one row per MasterScanner candidate with a live
#  option chain, carrying the full OptionTradePlan (or the small set
#  of hard-reject reasons).
# ══════════════════════════════════════════════════════════════════

def top_dore_trade_plans(
    live_pool: dict,
    cfg: Optional[DoreOptionsSettings] = None,
    max_option_chain_symbols: Optional[int] = None,
    ohlcv_bars: int = 60,
    iv_lookup: Optional[dict] = None,
    shortlist_weights: Optional[ShortlistWeights] = None,
    progress_cb=None,
    open_plan_symbols: Optional[set] = None,
    squeeze_release_symbols: Optional[set] = None,
) -> pd.DataFrame:
    """
    Args:
        live_pool: symbol -> MasterScanner scan row (dict). Pass the
            FULL "live_scanner" snapshot payload here — per Improvement
            #1, DORE ranks every candidate rather than pre-filtering.
        shortlist_weights: tunable weights for the option-chain-fetch
            pre-rank (Conviction / Entry Quality / today's %-move /
            volume expansion / recent momentum) — see ShortlistWeights.
        iv_lookup: optional symbol -> {"iv_rank": .., "iv_percentile": ..}
            — pluggable per Improvement #7; omit entirely until an IV
            engine exists, every symbol just gets IVContext() (no-op).
        max_option_chain_symbols: [2026-09-23] None (default) removes
            the shortlist cap — every live_pool stock symbol reaches
            the option-chain fetch each cycle. Pass an int to restore
            the old score-based cost shortlist. See _shortlist_for_
            option_chain's docstring for why the cap is no longer
            needed by default (dedicated 3 req/s token-bucket limiter
            on the option-chain endpoint).
        open_plan_symbols: symbols with a currently-OPEN DoreOptionsPlan
            (from utils.supabase_client.load_open_dore_options_plans()).
            Exempted onto this cycle's option-chain shortlist regardless
            of score, so an open position's last_premium/last_seen_at
            keep refreshing even on days it wouldn't rank in the top
            `max_option_chain_symbols` — see _shortlist_for_option_
            chain's docstring. Only relevant when a cap is set; omit to
            keep the old score-only behavior.
        squeeze_release_symbols: [2026-08-04] symbols whose Pre-Breakout
            scanner criteria (utils.scoring_core's BB-inside-KC squeeze
            just released — trend_up AND squeeze_release AND 45<=RSI<=70,
            the same rule pages/scanner.py's Pre-Breakout tab already
            uses) fired THIS cycle. Exempted onto the shortlist the same
            way open_plan_symbols is — a release is a one-cycle event
            (by next cycle squeeze_release is back to False regardless
            of whether the move follows through), unlike Conviction/
            Entry Quality which persist and get another shot next cycle
            if missed. Missing this cycle's shortlist cut means missing
            the signal entirely, not just deferring it.

    Returns a DataFrame, one row per symbol that produced an
    OptionTradePlan, sorted by confidence_score descending (ties broken
    by MasterScanner's own qualification_score) — this is Stage 8,
    Final Ranking. `.attrs["dore_rejections"]` carries the small list
    of hard-reject reasons (invalid price / missing chain / missing
    expiry / no liquidity) for symbols that didn't produce a plan.
    """
    from utils.upstox_client import fetch_batch_stock_atm_options_upstox, fetch_oi_resistance
    from utils.scanner_engine import (
        fetch_batch_ohlcv, fetch_nifty_ohlcv, fetch_sensex_ohlcv, fetch_banknifty_ohlcv,
    )

    settings = _load_settings(cfg)
    iv_lookup = iv_lookup or {}

    # [2026-12-08] Sector strength: one number per sector (Sectors page RotationStrength) annotated onto every
    # live_pool row once per cycle; compute_dore_trade_plan() turns it into a bounded confidence tilt.
    # Fail-soft -- on any problem rows just carry no SectorStrength and DORE behaves exactly as before.
    if settings.enable_sector_rotation:
        from utils.sector_rotation_signal import attach_sector_rotation
        attach_sector_rotation(live_pool)
    elif settings.enable_sector_strength:
        try:
            _hist = None
            try:
                from utils.supabase_client import load_sector_snapshot_history
                _hist = load_sector_snapshot_history(days=60)
            except Exception:
                _hist = None
            from utils.sector_strength import attach_sector_strength
            attach_sector_strength(live_pool, _hist)
        except Exception:
            logger.exception("DORE sector strength annotation failed (non-fatal)")

    squeeze_release_symbols = set(squeeze_release_symbols or ())
    always_include = set(open_plan_symbols or ()) | squeeze_release_symbols
    stock_symbols = _shortlist_for_option_chain(
        live_pool, max_option_chain_symbols, weights=shortlist_weights,
        always_include=always_include,
    )
    index_symbols = [s for s in live_pool.keys() if s in _INDICES]

    stock_atm_options = (
        fetch_batch_stock_atm_options_upstox(stock_symbols, progress_cb=progress_cb)
        if stock_symbols else {}
    )
    # [Memory audit fix, 2026-07-31] fetch_batch_ohlcv is @st.cache_data-
    # keyed on this tuple. stock_symbols comes from
    # _shortlist_for_option_chain()'s score-based sort, so its ORDER
    # changes almost every cycle even when the underlying SET of
    # symbols doesn't -- each reorder was hashing to a brand-new cache
    # key, so a logically-single 60s cache was instead accumulating a
    # new entry every cycle (nothing evicts them until their own TTL
    # expires). Sorting here doesn't change which symbols get fetched,
    # only the cache key -- fetch_batch_ohlcv returns a dict, so the
    # order of stock_symbols never mattered to its output.
    ohlcv_map = fetch_batch_ohlcv(tuple(sorted(stock_symbols)), period="3mo") if stock_symbols else {}

    # [Fix, 2026-08-31, SG report] NIFTY/SENSEX/BANKNIFTY were reaching
    # the index loop below via live_pool (see _build_index_scan_rows(),
    # the 2026-08-26 fix), but ohlcv_map above is built ONLY from
    # stock_symbols via fetch_batch_ohlcv() — a stock-ticker batch
    # fetcher that never receives the index symbols. _process() looks
    # up closes/highs/lows/opens purely via ohlcv_map.get(symbol), so
    # every index hit `if not closes:` and was rejected every cycle
    # with "No OHLCV history available", regardless of what
    # _build_index_scan_rows() had already fetched for scoring (that
    # OHLCV is used to compute the scan row there and then discarded —
    # it was never threaded through to this function's ohlcv_map).
    # Fetch each index's own OHLCV via its dedicated fetcher (same
    # source="upstox" convention the rest of this module already uses
    # for indices) and merge it in here, fail-soft per index so one
    # index's fetch failure doesn't block the others or the stock loop.
    _index_ohlcv_fetchers = {
        "NIFTY": lambda: fetch_nifty_ohlcv(period="3mo", source="upstox"),
        "SENSEX": lambda: fetch_sensex_ohlcv(period="3mo", source="upstox"),
        "BANKNIFTY": lambda: fetch_banknifty_ohlcv(period="3mo", source="upstox"),
    }
    for _idx_sym in index_symbols:
        _fetch_fn = _index_ohlcv_fetchers.get(_idx_sym)
        if _fetch_fn is None:
            continue
        try:
            with _upstox_critical():   # [2026-12-14] indices run after the stock batch; never starve them
                _idx_df = _fetch_fn()
            if _idx_df is not None and not _idx_df.empty:
                ohlcv_map[_idx_sym] = _idx_df
            else:
                logger.warning(
                    "[dore_options_scan] index OHLCV fetch returned empty for %s", _idx_sym,
                )
        except Exception:
            logger.exception(
                "[dore_options_scan] index OHLCV fetch failed for %s — "
                "it will fall through to the 'No OHLCV history available' rejection this cycle",
                _idx_sym,
            )

    plans: list[OptionTradePlan] = []
    rejections: list[DoreRejection] = []

    # [Futures confirmation, DORE_FUTURES_MIGRATION_PLAN_v2.md Option A,
    # 2026-09-07] Same fail-soft, best-effort shape as the spot ohlcv_map
    # built above — a symbol missing here simply means
    # compute_dore_trade_plan() falls through to spot-only direction()
    # for it this cycle (settings.use_futures_confirmation's own
    # docstring), never a rejection. Stocks: fetch_batch_futures_ohlcv_upstox()
    # (built in utils.dore_engine's PR1, concurrent — same fetcher
    # utils/fo_scan.py's DORE 2.0 pipeline uses). Indices: no batch path
    # (FUTIDX isn't covered by the stock batch fetcher — same constraint
    # noted throughout utils.dore_engine's futures work), so one
    # sequential fetch per index, same as the ohlcv_map index loop above.
    futures_ohlcv_map: dict = {}
    # [SMC-on-Futures direction, 2026-09-10] Also fetched when
    # use_smc_direction is on (independent of use_futures_confirmation)
    # since the SMC structural read now prefers futures OHLC too — see
    # DoreOptionsSettings.use_smc_direction's docstring. Both default
    # True, so this is a no-op broadening in practice; kept as an OR so
    # either flag alone is still enough to fetch the data it needs.
    if settings.use_futures_confirmation or settings.use_smc_direction:
        try:
            from utils.upstox_client import fetch_batch_futures_ohlcv_upstox, fetch_futures_ohlcv_upstox
            if stock_symbols:
                futures_ohlcv_map.update(fetch_batch_futures_ohlcv_upstox(stock_symbols))
            for _idx_sym in index_symbols:
                try:
                    with _upstox_critical():   # [2026-12-14] see above
                        _fut_idx_df = fetch_futures_ohlcv_upstox(_idx_sym)
                    if _fut_idx_df is not None and not _fut_idx_df.empty:
                        futures_ohlcv_map[_idx_sym] = _fut_idx_df
                except Exception:
                    logger.warning(
                        "[dore_options_scan] futures OHLCV fetch failed for index %s "
                        "(non-fatal — falls through to spot direction() for it this cycle)",
                        _idx_sym, exc_info=True,
                    )
        except Exception:
            logger.warning(
                "[dore_options_scan] futures OHLCV batch fetch failed (non-fatal — every "
                "symbol falls through to spot direction() this cycle)", exc_info=True,
            )

    def _process(symbol: str, scan_row: dict, option_data: Optional[dict]):
        if option_data is None:
            rejections.append(DoreRejection(symbol, "HardReject", "Missing option chain"))
            return

        df = ohlcv_map.get(symbol)
        if df is not None and not df.empty:
            closes = df["close"].tail(max(ohlcv_bars, 30)).tolist() if "close" in df else []
            highs = df["high"].tail(max(ohlcv_bars, 30)).tolist() if "high" in df else None
            lows = df["low"].tail(max(ohlcv_bars, 30)).tolist() if "low" in df else None
            # [Fix, 2026-08-16] opens was never extracted — meant
            # open_prices=None reached compute_dore_trade_plan() on every
            # call, which forces structural_state="STRUCTURAL_DATA_
            # UNAVAILABLE" unconditionally (detect_order_blocks() needs
            # a candle's open to classify it bull/bear). The OB-anchored
            # strike selection wired 2026-08-15 was therefore dead in
            # production — every live plan fell through to select_
            # strikes()'s pre-existing volatility-based Conservative
            # value regardless of what structure actually looked like.
            opens = df["open"].tail(max(ohlcv_bars, 30)).tolist() if "open" in df else None
        else:
            closes, highs, lows, opens = [], None, None, None

        if not closes:
            rejections.append(DoreRejection(symbol, "Stage2_EMA_Momentum", "No OHLCV history available"))
            return

        fut_df = futures_ohlcv_map.get(symbol)
        if fut_df is not None and not fut_df.empty:
            fut_closes = fut_df["close"].tail(max(ohlcv_bars, 30)).tolist() if "close" in fut_df else None
            fut_highs = fut_df["high"].tail(max(ohlcv_bars, 30)).tolist() if "high" in fut_df else None
            fut_lows = fut_df["low"].tail(max(ohlcv_bars, 30)).tolist() if "low" in fut_df else None
            # [SMC-on-Futures direction, 2026-09-10] Needed so the SMC
            # order-block read can run on futures candles — see
            # compute_dore_trade_plan()'s futures_open_prices docstring.
            # Missing 'open' (shouldn't happen for a real OHLCV frame,
            # but mirrors the same defensive "in fut_df" check the other
            # three columns already use) just falls through to spot for
            # the SMC read, same fail-soft contract as the others.
            fut_opens = fut_df["open"].tail(max(ohlcv_bars, 30)).tolist() if "open" in fut_df else None
        else:
            fut_closes, fut_highs, fut_lows, fut_opens = None, None, None, None

        # Basis from the last date BOTH series have, so a lagging series can't distort it.
        futures_basis = _futures_basis(df, fut_df)

        dte = _days_to_expiry(option_data.get("expiry", ""))
        calendar_dte = _calendar_days_to_expiry(option_data.get("expiry", ""))
        regime = scan_row.get("regime") or scan_row.get("_nifty_regime") or scan_row.get("MarketRegime")
        iv_row = iv_lookup.get(symbol)
        iv_ctx = IVContext(**iv_row) if iv_row else None

        result = compute_dore_trade_plan(
            scan_row, closes, option_data, dte=dte, calendar_dte=calendar_dte, settings=settings,
            symbol=symbol, market_regime=regime, iv=iv_ctx,
            high_prices=highs, low_prices=lows, open_prices=opens,
            futures_close_prices=fut_closes, futures_high_prices=fut_highs, futures_low_prices=fut_lows,
            futures_open_prices=fut_opens, futures_basis=futures_basis,
        )
        if isinstance(result, OptionTradePlan):
            # [2026-08-08, SG request] "PB" when this symbol only made
            # this cycle's shortlist via the Pre-Breakout squeeze-
            # release exemption (see squeeze_release_symbols' docstring
            # above), "LS" otherwise (ordinary Live Scanner ranking).
            # A symbol can be in both always_include sets at once
            # (open-plan + squeeze-release) — squeeze-release still
            # wins the label here since it's the more specific signal.
            result.source = "PB" if symbol in squeeze_release_symbols else "LS"
            plans.append(result)
            option_validation.log_dore_shadow(result, now_ist().replace(tzinfo=None))
        else:
            rejections.append(result)

    for symbol in stock_symbols:
        try:
            _process(symbol, live_pool[symbol], stock_atm_options.get(symbol))
        except Exception:
            logger.exception("[dore_options_scan] %s failed — skipping this cycle", symbol)
            rejections.append(DoreRejection(symbol, "Exception", "Unhandled error — see logs"))

    _plans_before_indices = len(plans)
    for symbol in index_symbols:
        try:
            # [2026-12-14] CRITICAL priority for the index chain / expiry / quote calls (and anything
            # compute_dore_trade_plan() itself fetches for the index). The stock batch above uses the
            # bulk budget; indices are last in the cycle, so under the shared per-30-minute budget
            # they were the first thing refused -> no index plan, silently.
            with _upstox_critical():
                opt = fetch_oi_resistance(symbol) or None
                _process(symbol, live_pool[symbol], opt)
        except Exception:
            logger.exception("[dore_options_scan] %s (index) failed — skipping this cycle", symbol)
            rejections.append(DoreRejection(symbol, "Exception", "Unhandled error — see logs"))

    # [Diagnostic, 2026-08-26, SG report — SENSEX missing from DORE
    # output despite reaching this pipeline] _process() success/reject
    # is otherwise completely silent for indices (only exceptions are
    # logged above) — no way to tell from logs alone whether an index
    # produced a plan that then got filtered OUT downstream by pages/
    # scanner.py's `confidence_score >= 70` display cutoff (silently,
    # via pd.to_numeric's errors="coerce" -> NaN -> NaN>=70 is False if
    # confidence_score came back missing/non-numeric) versus never
    # producing a plan at all. Logs every index's outcome explicitly:
    # confidence_score if a plan was produced, or which DoreRejection
    # reason if not — so the *next* cycle's log settles this instead of
    # guessing from silence.
    _index_plans = plans[_plans_before_indices:]
    _index_plan_symbols = {p.symbol for p in _index_plans}
    for _idx_sym in index_symbols:
        _plan = next((p for p in _index_plans if p.symbol == _idx_sym), None)
        if _plan is not None:
            logger.info(
                "[dore_options_scan] index outcome: %s -> PLAN produced, confidence_score=%r",
                _idx_sym, getattr(_plan, "confidence_score", None),
            )
        else:
            _rej = next((r for r in rejections if r.symbol == _idx_sym), None)
            logger.info(
                "[dore_options_scan] index outcome: %s -> NO PLAN, reason=%r",
                _idx_sym, (_rej.reason if _rej else "unknown — not in rejections list either"),
            )

    ranked = rank_recommendations(plans)

    # [Futures confirmation observability, DORE_FUTURES_MIGRATION_PLAN_v2.md
    # Option A, 2026-09-08] Nothing else in the app surfaces whether
    # settings.use_futures_confirmation (dore_options_engine.py) is
    # actually changing anything: futures_confirmation_used/
    # futures_directional_agreement are persisted into this cycle's
    # payload (OptionTradePlan.to_dict() is a plain asdict()) but never
    # read back by any page. One aggregate line per cycle, so the hit/
    # disagreement rate is checkable from logs alone without a UI change.
    _fut_used = [p for p in ranked if getattr(p, "futures_confirmation_used", False)]
    _fut_disagreed = [p for p in _fut_used if p.futures_directional_agreement is False]
    logger.info(
        "[dore_options_scan] futures confirmation: %d/%d plan(s) this cycle used the futures-"
        "sourced EMA9/21 for direction() (settings.use_futures_confirmation=%s); "
        "%d of those disagreed with the spot underlying's own cross%s",
        len(_fut_used), len(ranked), settings.use_futures_confirmation, len(_fut_disagreed),
        f" ({', '.join(p.symbol for p in _fut_disagreed[:10])}{', ...' if len(_fut_disagreed) > 10 else ''})"
        if _fut_disagreed else "",
    )

    # [DORE Integration, 2026-08-05] Entry-locking / Drift % used to be
    # computed HERE, every time this function ran (previously every 60s
    # on its own standalone schedule). That's now Stage 2's job — see
    # utils/dore_live_state.py — because a locked entry / Drift % is a
    # LIVE-market concept that needs a fresh premium every 60s, not a
    # technical recomputation every 5 minutes. This function returns
    # the pure Technical Plan only; no persistence, no live premium
    # re-validation beyond what compute_dore_trade_plan() itself already
    # did against the option-chain snapshot fetched above.
    df = pd.DataFrame([p.to_dict() for p in ranked])
    df.attrs["dore_rejections"] = [r.__dict__ for r in rejections]
    # [2026-11-20] Funnel counts for this cycle (observation only): how many symbols reached the
    # option-chain stage, how many were hard-rejected, how many became a technical plan.
    df.attrs["dore_funnel"] = {
        "pool": len(live_pool) if live_pool is not None else None,
        "chain_candidates": len(stock_symbols) + len(index_symbols),
        "rejected": len(rejections),
        "plans": len(ranked),
    }
    return df


# ══════════════════════════════════════════════════════════════════
#  Snapshot-cycle entry point — mirrors utils.fo_scan.compute_fo_scan()'s
#  role for DORE 2.0, but under its OWN snapshot section so it never
#  collides with or replaces "fo_scan".
# ══════════════════════════════════════════════════════════════════

def compute_dore_technical_plans(cfg: Optional[DoreOptionsSettings] = None,
                                  live_pool: Optional[dict] = None) -> dict:
    """Stage 1 — DORE Technical Engine. Reads the live_scanner snapshot
    (MasterScanner's own latest scan) — or, when the caller already has
    it in hand this cycle (scheduler/scan_worker.py's
    _run_live_scanner_loop calls this with the F&O-eligible subset it
    just finished scoring, rather than re-reading Supabase), uses
    `live_pool` directly — runs the full DORE technical pipeline over
    it, and returns the exact shape
    utils.scan_state.save_snapshot("dore_technical_plans", ...) expects.

    Called exactly ONCE per Live Scanner cycle (every 5 minutes), never
    on its own schedule — see this module's docstring."""
    from utils.json_sanitize import find_invalid_columns, sanitize_dataframe

    if live_pool is None:
        from utils.scan_state import load_snapshot_payload_cached
        latest = load_snapshot_payload_cached("live_scanner")
        records = (latest or {}).get("payload", {}).get("data", []) or []
        live_pool = {r.get("Stock") or r.get("Symbol"): r for r in records if (r.get("Stock") or r.get("Symbol"))}
    else:
        live_pool = dict(live_pool)

    # [Fix, 2026-08-26, SG report] Inject NIFTY/SENSEX/BANKNIFTY rows
    # directly — see _build_index_scan_rows()'s docstring for why they
    # are never present in `live_pool` on either path above (neither
    # the live_scanner snapshot nor scheduler/scan_worker.py's
    # F&O-eligible batch ever contains them; scanner_engine's own scan
    # universe is equities-only). Only fills in indices actually
    # missing from live_pool this cycle — never overwrites a caller-
    # supplied index row if one is ever present.
    _missing_indices = [s for s in _INDICES if s not in live_pool]
    if _missing_indices:
        try:
            # score_stock()'s `settings` expects the Scanner's OWN
            # settings dict (pages/settings.py -> ScoringParams.
            # from_settings) — NOT `cfg` (DoreOptionsSettings, a
            # different/incompatible shape used only by DORE's options
            # engine below). Deliberately omitted here: score_stock()
            # falls back to its legacy-kwarg defaults, the exact same
            # defaults run_scanner() itself falls back to when no UI
            # settings dict has been saved yet.
            # [2026-12-14] CRITICAL priority: 3 indices cost a handful of calls, and they must not
            # be refused by the bulk budget the ~157-stock batch just used up (see upstox_budget).
            with _upstox_critical():
                index_rows = _build_index_scan_rows()
            for sym, row in index_rows.items():
                live_pool[sym] = row
        except Exception:
            logger.exception("[dore_options_scan] index row injection failed this cycle (non-fatal)")

    # [2026-08-03, SG request] DORE only trades options, so it should
    # only ever rank/shortlist the subset of live_scanner's ~500-symbol
    # universe that actually HAS listed derivatives (~180-220 of the
    # Nifty 500 — see utils.upstox_client.fo_eligible_symbols()), not
    # the full equity universe. Filtering here (before the shortlist
    # cost-ranking in top_dore_trade_plans) rather than downstream
    # means: (a) the shortlist's top-N cut is spent entirely on
    # symbols that CAN produce a plan, instead of occasionally handing
    # a slot to a non-F&O stock that will just hard-reject for
    # "missing chain" and waste that cycle's option-chain fetch
    # budget, and (b) diagnostics.universe_size below reflects the
    # real tradeable universe, not the raw live_scanner count.
    # Indices (_INDICES) are always F&O-eligible and aren't in
    # fo_eligible_symbols()'s stock list, so they're kept unconditionally.
    try:
        from utils.upstox_client import fo_eligible_symbols
        fo_symbols = fo_eligible_symbols()
        if fo_symbols:
            before = len(live_pool)
            live_pool = {
                sym: row for sym, row in live_pool.items()
                if sym in fo_symbols or sym in _INDICES
            }
            logger.info(
                "[dore_options_scan] filtered live_scanner universe to F&O-eligible "
                "symbols: %d -> %d", before, len(live_pool),
            )
        else:
            logger.warning(
                "[dore_options_scan] fo_eligible_symbols() returned empty — "
                "falling back to the full live_scanner universe this cycle "
                "rather than filtering everything out"
            )
    except Exception:
        logger.exception(
            "[dore_options_scan] fo_eligible_symbols() failed — falling back "
            "to the full live_scanner universe this cycle (non-fatal)"
        )

    if not live_pool:
        logger.info("[dore_technical] live_scanner snapshot/pool is empty this cycle — nothing to rank")
        return {"technical_plans": [], "rejections": [], "diagnostics": {"universe_size": 0}}

    # 2026-08-02: exempt symbols with an already-OPEN plan from the
    # shortlist's cost cutoff — see top_dore_trade_plans'/_shortlist_
    # for_option_chain's docstrings. Best-effort: if Supabase is down
    # or this raises for any reason, fall through with no exemptions
    # rather than fail the whole scan cycle over it.
    # [Egress fix, 2026-08-18] Was load_open_dore_options_plans() — a
    # SELECT * over ~113 columns — just to read .symbol off each plan and
    # discard the rest. load_open_dore_options_plan_symbols() does the
    # same narrow-column query directly, TTL-cached the same way.
    open_plan_symbols: set = set()
    try:
        from utils.supabase_client import load_open_dore_options_plan_symbols
        open_plan_symbols = load_open_dore_options_plan_symbols()
    except Exception:
        logger.exception("[dore_options_scan] could not load open plan symbols for shortlist "
                          "exemption (non-fatal, shortlist falls back to score-only this cycle)")

    # [2026-08-04, SG request] Symbols whose Pre-Breakout scanner
    # criteria fired THIS cycle (see top_dore_trade_plans' squeeze_
    # release_symbols docstring for why this needs to be a shortlist
    # floor, not just a ranking boost). "_squeeze_release" is already
    # on every live_pool row — utils.scanner_engine.run_scanner() sets
    # it from utils.scoring_core's BarResult.squeeze_release, the same
    # field pages/scanner.py's Pre-Breakout tab reads. Gated on
    # MasterScanner's own composite "Score" (norm_score) being above
    # _SQUEEZE_RELEASE_MIN_SCORE — a squeeze releasing on a genuinely
    # weak setup isn't worth a guaranteed fetch slot — and capped to
    # the top _SQUEEZE_RELEASE_MAX_EXEMPT of that day's qualifying
    # releases by _shortlist_score, so a multi-release day degrades to
    # "best N releases get the floor, rest compete normally" instead
    # of blowing out this cycle's fetch budget.
    squeeze_release_candidates = [
        sym for sym, row in live_pool.items()
        if row.get("_squeeze_release") and float(row.get("Score") or 0.0) > _SQUEEZE_RELEASE_MIN_SCORE
    ]
    squeeze_release_symbols = set(
        sorted(
            squeeze_release_candidates,
            key=lambda sym: _shortlist_score(live_pool[sym], SHORTLIST_DEFAULTS),
            reverse=True,
        )[:_SQUEEZE_RELEASE_MAX_EXEMPT]
    )
    if squeeze_release_symbols:
        logger.info(
            "[dore_options_scan] %d/%d squeeze-release symbol(s) (Score>%d) "
            "exempted onto this cycle's shortlist: %s",
            len(squeeze_release_symbols), len(squeeze_release_candidates),
            _SQUEEZE_RELEASE_MIN_SCORE, sorted(squeeze_release_symbols),
        )

    df = top_dore_trade_plans(live_pool, cfg=cfg, open_plan_symbols=open_plan_symbols,
                               squeeze_release_symbols=squeeze_release_symbols)
    rejections = df.attrs.get("dore_rejections", [])

    # [IV history, 2026-09-10, SG request] Cycle-completion flush of
    # this cycle's RAM-buffered ATM IV readings (recorded per-symbol
    # inside compute_dore_trade_plan() as each candidate's option chain
    # was fetched, above) — same "once per full scan cycle, not per
    # symbol" placement utils.oi_snapshot_store.flush_to_supabase()
    # documents for its own callers, just a NEW wiring point here since
    # this pipeline (utils.dore_options_engine, live for both stocks
    # and indices) never used oi_snapshot_store's OI/premium trackers
    # in the first place — those are exclusively the dore_engine.py/
    # fo_scan.py side's own mechanism. Fire-and-forget background
    # thread; never blocks or fails this cycle.
    try:
        from utils.iv_history_store import flush_to_supabase as _flush_iv_history
        _flush_iv_history()
    except Exception:
        logger.exception("[dore_technical] IV history flush failed to even start (non-fatal)")

    # [IV/skew-shift leading signal, 2026-09-10, Phase 1] Same
    # cycle-completion placement as the IV history flush directly
    # above — drains this cycle's per-symbol intraday skew readings
    # (recorded inside compute_dore_trade_plan() as each candidate's
    # option chain was fetched) into the durable dore_iv_skew_log
    # table Phase 2's correlation study will read from. Purely a
    # logging/observability addition — does not touch anything that
    # feeds df/rejections above.
    try:
        from utils.iv_intraday_store import flush_to_supabase as _flush_iv_intraday
        _flush_iv_intraday()
    except Exception:
        logger.exception("[dore_technical] IV intraday skew log flush failed to even start (non-fatal)")

    invalid = find_invalid_columns(df)
    if invalid:
        logger.warning("[dore_technical] invalid numeric values (NaN/inf) before snapshot save — %s", invalid)
    df = sanitize_dataframe(df, "dore_technical_plans.technical_plans")

    records = df.to_dict("records") if not df.empty else []

    # [2026-08-07] Same principle as utils.dore_live_state's carried-
    # forward fix, one stage earlier: open_plan_symbols is exempted
    # from the shortlist CUTOFF above, but that's not a guarantee
    # compute_dore_trade_plan() actually SUCCEEDS this cycle for that
    # symbol — hard_reject(), a missing option chain, no OHLCV history,
    # or an exception inside _process() all silently drop it into
    # `rejections` instead, with no fallback. An open position's
    # technical read (direction/setup_type/conviction/etc.) shouldn't
    # just vanish from "dore_technical_plans" because of a transient
    # miss — so any open-plan symbol missing from this cycle's records
    # gets its LAST successfully-computed row carried forward from the
    # previous "dore_technical_plans" snapshot instead, tagged
    # "_carried_forward_technical": True with the original cycle's
    # timestamp, so the UI can show it's stale rather than presenting
    # it as a fresh read. (utils.dore_live_state's own carry-forward —
    # which synthesizes from the DB's LOCKED fields when nothing else
    # is available — still runs downstream of this regardless, so a
    # position is covered even on the first cycle this fails, before
    # any previous technical snapshot exists to carry forward from.)
    missing = open_plan_symbols - {r.get("symbol") for r in records}
    if missing:
        try:
            from utils.scan_state import load_snapshot_payload_cached
            prev_snap = load_snapshot_payload_cached("dore_technical_plans")
            prev_records = (prev_snap.get("payload", {}) or {}).get("technical_plans", []) or [] if prev_snap else []
            prev_created_at = (prev_snap or {}).get("created_at")
            prev_by_symbol = {r.get("symbol"): r for r in prev_records if r.get("symbol")}
            carried = 0
            for sym in missing:
                stale_row = prev_by_symbol.get(sym)
                if stale_row is None:
                    continue   # no previous read to carry forward either — dore_live_state's
                                # own DB-fields fallback still covers the position downstream
                row = dict(stale_row)
                row["_carried_forward_technical"] = True
                row["_carried_forward_as_of"] = prev_created_at
                records.append(row)
                carried += 1
            if carried:
                logger.info("[dore_technical] carried forward %d open-plan symbol(s) that "
                            "didn't produce a fresh technical plan this cycle: %s",
                            carried, sorted(s for s in missing if s in prev_by_symbol))
        except Exception:
            logger.exception("[dore_technical] carry-forward of missing open-plan technical "
                              "reads failed (non-fatal — dore_live_state's own DB-fields "
                              "fallback still covers premium/drift for these positions)")

    return {
        "technical_plans": records,
        "rejections": rejections,
        "diagnostics": {
            "universe_size": len(live_pool), "plans_produced": len(df),
            "funnel": df.attrs.get("dore_funnel", {}),
            "open_plan_symbols_missing_this_cycle": sorted(missing) if missing else [],
        },
    }


# Back-compat alias — new code should call compute_dore_technical_plans()
# directly. Kept so any external caller written against the pre-DORE-
# Integration name still works.
def compute_dore_options_scan(cfg: Optional[DoreOptionsSettings] = None) -> dict:
    return compute_dore_technical_plans(cfg=cfg)


# ══════════════════════════════════════════════════════════════════
#  Scheduler wiring [DORE Integration, 2026-08-05] — this stage is no
#  longer wired into scan_worker.py's JOBS list at all (that was the
#  standalone 60s DORE schedule the integration spec eliminates).
#  Instead scheduler/scan_worker.py's _run_live_scanner_loop calls
#  compute_dore_technical_plans() directly, exactly once per 5-minute
#  cycle, right after the last F&O-eligible batch — see that function's
#  docstring and _run_live_scanner_loop's own comments for the exact
#  call site.
#
#  Stage 2 (utils/dore_live_state.py) IS still wired into JOBS as a
#  lightweight 60s job — see that module for its own scheduler wiring
#  note.
#
#  pages/scanner.py reads both snapshots:
#     utils.scan_state.load_snapshot_payload("dore_technical_plans")
#     utils.scan_state.load_snapshot_payload("dore_live_state")
# ══════════════════════════════════════════════════════════════════
