"""
utils/scoring_core.py
─────────────────────
Single source of truth for ALL per-bar scoring logic.

Both scanner_engine.score_stock()  and
     backtest_engine.generate_signals_historical()
call compute_bar() for every bar they evaluate.

compute_bar() is pure:
  • Inputs  — pre-computed indicator Series + scalar bar index i
              + a ScoringParams dataclass (all tunable thresholds)
  • Outputs — BarResult dataclass (every flag, score, tier, trade levels)
  • No I/O, no Streamlit, no yfinance — safe to call from any context.

Adding a new condition means editing ONE place.

v3 changes:
  - Tier-1 gate now requires RS > threshold AND (ADX > 20 OR EMA20 slope positive).
  - Fib entries (Fib, Fib+CCI) and CCI-cross entry are Tier-2, never Tier-1.
  - ADX pre-computed in IndicatorArrays; EMA20 slope derived from e20.
  - ScoringParams gains: t1_rs_min, t1_adx_min, t1_use_adx (use ADX vs EMA slope).
  - BarResult gains: adx, rs_val, ema20_slope flags for display / backtest filter.
  - Speed: CCI vectorised in build_indicators; _get_pivots gated by quick pre-check.

v8.1 changes (factor attribution rebalance — empirical, backtest-driven):
  - RS score: rs_top_decile bonus removed (p=0.644, zero edge); breakpoints tightened to
    composite-only thresholds (max 40→30). Sweet-spot 0.05-0.15 earns 20-25pts.
  - Trend Age: trend_freshness score contribution replaced with direct trend_age_bars gate.
    21-50 bar sweet-spot gets +20pts (was +5 via freshness); >100 bars gets -10pts.
  - ADX: bonus raised at >=40 level (15→20). ADX 25-30 dead zone reduced to 5pts.
  - CCI: OS pullback bonus raised (15→20). CCI <0 penalty reduced (5→8 for pull).
  - Squeeze: boost pts reduced (5→2); from_settings default reduced (15→2). Backtest: PF 0.69.
  - Tier-1 gate: rs_positive (5-bar noise) replaced with rs_composite >= 0.05.
    Root cause: rs_positive=False group had rs_composite mean=0.141, PF 1.42.
    5-bar RS flags pullback entries as 'RS negative' — exactly the entries we want.
  - max_score raised 250→265 to absorb new weight budget.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════
#  PARAMETER BUNDLE
# ══════════════════════════════════════════════════════════════════

@dataclass
class ScoringParams:
    """All tunable thresholds — mirrors the Settings page controls."""

    # CCI
    cci_len:  int   = 20
    cci_ob:   int   = 100
    cci_os:   int   = -100

    # Fibonacci
    atr_prox: float = 0.3      # ATR multiplier for zone proximity
    pvt_lb:   int   = 20       # pivot lookback
    # Harmonic/ABCD pivot window, in multiples of pvt_lb. 3 = historical behaviour (a 60-bar
    # window of which only 41 bars hold CONFIRMED pivots => at most 2 highs + 2 lows, so harmonic
    # (5 pivots) and ABCD (3 lows) can never fire on untied data). >= 4 makes them structurally
    # possible, which RAISES scores -- backtest before enabling. See compute_bar_legacy_score_audit.md.
    pattern_pivot_window_mult: int = 3

    # Tier 1 — persistent_strength
    t1_mom3:  float = 8.0      # mom3 > threshold (%)
    t1_mom6:  float = 12.0     # mom6 > threshold (%)

    # Tier 1 — fib zone (relaxed golden)
    t1_fib_hi: float = 38.2    # upper fib level (shallower pullback)
    t1_fib_lo: float = 61.8    # lower fib level (deeper pullback)

    # Tier 1 — CCI recovery window
    t1_cci_window: int = 2     # bars to look back for CCI OS cross (2 = tight/fresh)

    # Tier 1 — cloud gate
    t1_cloud: bool = True      # if False, trend_structure ignores cloud

    # Tier 1 — squeeze boost
    # [WEIGHT CHANGE v8.1] Reduced: Squeeze Release PF=0.69, Exp=-1.30% in backtest.
    # Release gets minimal 2pts (not a positive edge). No-squeeze: 0 (neutral).
    t1_squeeze_boost:    bool  = True
    t1_squeeze_pts:      int   = 2   # [v8.1] was 5; backtest shows negative edge
    t1_no_squeeze_pts:   int   = 0   # points when not in squeeze

    # Tier 1 — persistent_strength score weight
    t1_ps_weight:  int = 20    # added when True
    t1_ps_penalty: int = -10   # added when False

    # ── NEW: Tier 1 strength filter ─────────────────────────────
    # RS (relative-strength vs Nifty, 5-bar) must exceed t1_rs_min
    t1_rs_min:   float = 0.0   # default 0 = just RS positive
    # ADX threshold (when t1_use_adx=True) OR EMA20 slope (when False)
    t1_adx_min:  float = 20.0  # ADX must be > this
    t1_use_adx:  bool  = True  # True=ADX gate, False=EMA20 slope gate

    # ── Leadership EMA periods ───────────────────────────────────
    # Feed build_indicators()'s e20/e50/e200 series — trend_structure,
    # ema_alignment, ema20_slope, trend_age_bars, ema20_pct_dist/
    # ema50_pct_dist all derive from these three. "20/50/200" were
    # hardcoded until this became configurable; the field names below
    # keep their fast/mid/slow role regardless of the period you set.
    ema_fast_period: int = 20   # was hardcoded ema(c, 20)
    ema_mid_period:  int = 50   # was hardcoded ema(c, 50)
    ema_slow_period: int = 200  # was hardcoded ema(c, 200)

    # Tier 2 — compression
    t2_comp_bars:  int   = 10
    t2_atr_ratio:  float = 0.85

    # Tier 2 — volume
    t2_vol_mult:   float = 1.2

    # Nifty index regime gate (optional — Tier 1 extra gate)
    nifty_regime_filter: bool = False
    nifty_regime_val:    str  = "neutral"   # "bull" | "bear" | "neutral"

    # Score normalisation — [WEIGHT CHANGE v8.1] raised 250→265 to absorb new weight budget.
    # RS: -10, trend_age: +5, ADX: +5, CCI_OS: +5 net change in raw max = +5 total.
    max_score: int = 265

    # ── Setup-age detection mode (A/B feature flag) ──────────────
    # "legacy"          — scan back up to 60 bars from current bar to find the
    #                     earliest continuous any_buy run (existing behaviour).
    # "signal_dispatch" — forward-pass stateful mode: records the exact bar when
    #                     any_buy first fires and carries it forward. O(1) per bar.
    #                     Caller must pass a dispatch_state dict into compute_bar().
    setup_age_mode: str = "legacy"   # "legacy" | "signal_dispatch"

    # ── LL Opportunity + Stochastic Convergence bonus (migrated from the
    #    Five Pillars engine — see utils/ll_opportunity.py and
    #    utils/stoch_convergence.py) ────────────────────────────────
    # Layered ON TOP of norm_score, exactly like pillar_engine's own
    # "Opportunity Quality Bonus" is layered on top of its 90pt base —
    # NOT mixed into the backtest-tuned 265pt raw-score budget above, so
    # existing thresholds/tiers keep meaning what they already meant.
    # Set enable_ll_stoch_bonus=False to fully restore pre-migration
    # scoring (e.g. to A/B against old backtest results).
    enable_ll_stoch_bonus: bool = True
    ll_bonus_max:           int  = 8    # 0-8 pts — defended/actionable LL spring, graded by ATR distance
    stoch_bonus_max:        int  = 7    # 0-7 pts — fresh stoch re-ignition confluent with a VWAP reclaim

    @classmethod
    def from_settings(cls, s: dict) -> "ScoringParams":
        """Build from the settings dict produced by pages/settings.py (via
        utils/settings_defaults.DEFAULTS — see that module's docstring).

        [2026-09-29, production-issues pass] Every field's fallback (used
        only when `s` is missing that key — e.g. diagnostic/script callers
        that build a partial dict by hand) is now read off cls()'s own
        dataclass default rather than a second, independently hand-typed
        literal. Previously t1_cci_window's fallback here was 5 while the
        dataclass default two lines up was 2 ("tight/fresh", per its own
        comment) -- an as-shipped example of exactly the drift this
        structurally forecloses for every field, not just that one. See
        tests/test_settings_defaults_single_source.py.
        """
        _dc = cls()
        return cls(
            cci_len          = int(s.get("cci_len",            _dc.cci_len)),
            cci_ob           = int(s.get("cci_ob",             _dc.cci_ob)),
            cci_os           = int(s.get("cci_os",             _dc.cci_os)),
            atr_prox         = float(s.get("atr_prox",         _dc.atr_prox)),
            pvt_lb           = int(s.get("pvt_lb",              _dc.pvt_lb)),
            pattern_pivot_window_mult = int(s.get("pattern_pivot_window_mult", _dc.pattern_pivot_window_mult)),
            t1_mom3          = float(s.get("t1_mom3",           _dc.t1_mom3)),
            t1_mom6          = float(s.get("t1_mom6",           _dc.t1_mom6)),
            t1_fib_hi        = float(s.get("t1_fib_hi",         _dc.t1_fib_hi)),
            t1_fib_lo        = float(s.get("t1_fib_lo",         _dc.t1_fib_lo)),
            t1_cci_window    = int(s.get("t1_cci_window",       _dc.t1_cci_window)),
            t1_cloud         = bool(s.get("t1_cloud",           _dc.t1_cloud)),
            t1_squeeze_boost = bool(s.get("t1_squeeze_boost",   _dc.t1_squeeze_boost)),
            t1_squeeze_pts   = int(s.get("t1_squeeze_pts",      _dc.t1_squeeze_pts)),
            t1_no_squeeze_pts= int(s.get("t1_no_squeeze_pts",   _dc.t1_no_squeeze_pts)),
            t1_ps_weight     = int(s.get("t1_ps_weight",        _dc.t1_ps_weight)),
            t1_ps_penalty    = int(s.get("t1_ps_penalty",       _dc.t1_ps_penalty)),
            t1_rs_min        = float(s.get("t1_rs_min",         _dc.t1_rs_min)),
            t1_adx_min       = float(s.get("t1_adx_min",        _dc.t1_adx_min)),
            t1_use_adx       = bool(s.get("t1_use_adx",         _dc.t1_use_adx)),
            ema_fast_period  = int(s.get("ema_fast_period",     _dc.ema_fast_period)),
            ema_mid_period   = int(s.get("ema_mid_period",      _dc.ema_mid_period)),
            ema_slow_period  = int(s.get("ema_slow_period",     _dc.ema_slow_period)),
            t2_comp_bars     = int(s.get("t2_comp_bars",        _dc.t2_comp_bars)),
            t2_atr_ratio     = float(s.get("t2_atr_ratio",      _dc.t2_atr_ratio)),
            t2_vol_mult      = float(s.get("t2_vol_mult",       _dc.t2_vol_mult)),
            nifty_regime_filter = bool(s.get("nifty_regime_filter", _dc.nifty_regime_filter)),
            nifty_regime_val    = str(s.get("nifty_regime_val",  _dc.nifty_regime_val)),
            setup_age_mode      = str(s.get("setup_age_mode",    _dc.setup_age_mode)),
            enable_ll_stoch_bonus = bool(s.get("enable_ll_stoch_bonus", _dc.enable_ll_stoch_bonus)),
            ll_bonus_max          = int(s.get("ll_bonus_max",     _dc.ll_bonus_max)),
            stoch_bonus_max       = int(s.get("stoch_bonus_max",  _dc.stoch_bonus_max)),
        )


# ══════════════════════════════════════════════════════════════════
#  RESULT BUNDLE
# ══════════════════════════════════════════════════════════════════

@dataclass
class BarResult:
    """Everything compute_bar() produces for a single bar."""

    # ── Tier gates ──────────────────────────────────────────────
    tier1_prime:      bool = False
    tier2_momentum:   bool = False
    elite_tier:       bool = False   # NEW: Elite gate
    any_buy:          bool = False

    # ── Score ────────────────────────────────────────────────────
    norm_score:       int  = 0
    score_threshold:  int  = 70

    # ── Trade levels ─────────────────────────────────────────────
    entry:  float = 0.0
    sl:     float = 0.0
    t1:     float = 0.0
    t2:     float = 0.0
    t3:     float = 0.0

    # [Architecture review C1/H4/H5 fix, 2026-07-25]
    # entry_ref  — the actual price SL/T1/T2 were computed relative to
    #              (padded signal close ≈ next-bar open — see
    #              `_entry_pad` below). `entry` above stays the "clean"
    #              display price (unpadded signal close); this field is
    #              what should be LOCKED as a trade plan's true entry
    #              reference so the persisted R:R matches the R:R the
    #              engine actually used (previously these two numbers
    #              silently differed by the ~0.5% padding — H4).
    # cur_low / cur_high — this bar's actual traded range. Used by the
    #              lifecycle engine (utils/setup_persistence.py, via
    #              utils/trade_levels.py) to test SL/T1/T2 against the
    #              full bar range instead of a single sampled close,
    #              which could previously miss an intrabar stop/target
    #              touch that reversed before the next scan (C1).
    entry_ref: float = 0.0
    cur_low:   float = 0.0
    cur_high:  float = 0.0

    # ── Tier / display labels ────────────────────────────────────
    tier:       str = "Other"
    acc_tier:   str = "D"
    acc_score:  int = 0
    action:     str = "⛔ SKIP"
    setup:      str = "Low Score"
    buy_type:   str = "-"
    qual_icon:  str = "✖"
    cci_state:  str = "BEAR"
    cci_signal: str = "-"
    # NaN = unknown (no usable previous close). 0.0 would be indistinguishable
    # from a genuinely flat day; consumers must treat non-finite as "no data".
    pct_chg:    float = float("nan")

    # ── Raw indicator values (for display / debug) ───────────────
    cur_cci:    float = 0.0
    cur_rsi:    float = 50.0
    mom1:       float = 0.0
    mom3:       float = 0.0
    mom6:       float = 0.0
    fib618:     float = 0.0
    fib500:     float = 0.0
    fib382:     float = 0.0
    fib786:     float = 0.0    # 78.6% retracement — shallow pullback / near-reclaim zone

    # ── NEW strength indicators ──────────────────────────────────
    rs_val:       float = 0.0   # holds rs_composite (1/3/6-month), NOT a 5-bar reading
    adx_val:      float = 0.0   # ADX(14)
    ema20_slope:  float = 0.0   # EMA20[i] - EMA20[i-5], normalised by price
    ema9_bullish: bool  = False  # EMA9 > EMA21 — fast pair, EQ-specific (see eq_trend_alignment)
    price_above_ema9: bool = False  # close > EMA9 — immediate momentum posture
    ema9_spread_accel: float = 0.0  # (E9-E21 spread now) - (spread 2 bars ago), % of E21
    # Conviction-specific directional-trend read (see cv_directional_trend in
    # conviction_score_v1.py) — deliberately distinct from both Leadership's
    # trend_up/ema_alignment/above_cloud structural gate (long-term, e200/e20/e50)
    # and EQ's ema9_bullish/price_above_ema9 fast-pair timing read (e9/e21).
    # Reuses the existing e50 array with a longer 8-bar lookback and an
    # ADX-momentum (not level) read, no new indicator series required.
    price_above_ema50: bool = False   # close > EMA50 — a level Leadership never tests directly
    ema50_slope_accel: float = 0.0    # EMA50[i]-EMA50[i-8], normalised by EMA50[i-8], % — 8-bar, distinct lookback from ema20_slope(5) and ema9_spread_accel(2)
    adx_rising: bool = False          # ADX[i] > ADX[i-3] — trend strengthening NOW, not just a static level threshold
    rs_positive:  bool  = False  # rs_val > t1_rs_min
    strength_ok:  bool  = False  # ADX or EMA slope gate passed

    # ── Nifty regime ─────────────────────────────────────────────
    nifty_regime_val: str  = "neutral"   # passed through for display

    # ── Boolean flags (internals) ────────────────────────────────
    qualified:           bool = False
    persistent_strength: bool = False
    high_prob:           bool = False
    in_golden:           bool = False
    in_golden_relaxed:   bool = False
    in_golden_cci:       bool = False
    # Short-window (1x pvt_lb) golden-pocket read — EQ_PriceLocation's own
    # structural-position signal, distinct from in_golden/in_golden_relaxed
    # (3x pvt_lb swing range, which cv_setup_pattern reads). Fixes the
    # cv_setup_pattern <-> eq_price_location correlation (r=0.835) traced to
    # both pillars sharing the same golden-zone flags as their dominant term.
    in_golden_near:         bool = False
    in_golden_relaxed_near: bool = False
    above_fib786:        bool = False   # price above 78.6% retracement — shallow zone / near-reclaim
    above_cloud:         bool = False
    inside_cloud:        bool = False
    allow_cloud:         bool = False
    ema_alignment:       bool = False
    trend_structure:     bool = False
    squeeze_on:          bool = False
    squeeze_release:     bool = False
    compression_break:   bool = False
    cci_momentum_break:  bool = False
    harm_bull:           bool = False
    abcd_bull:           bool = False
    recent_cci_recovery: bool = False
    hard_stop:           bool = False
    trend_up:            bool = False
    trend_down:          bool = False

    # ── Tier 2 sub-conditions ────────────────────────────────────
    t2_compression:  bool = False
    t2_fib_qual:     bool = False
    t2_fib_cci:      bool = False
    t2_harmonic:     bool = False
    t2_abcd:         bool = False
    t2_cci_break:    bool = False
    t2_norm_strong:  bool = False
    t2_norm:         bool = False

    # ── Tier 3 watch sub-conditions ──────────────────────────────
    t3_near_golden:  bool = False
    t3_cci_rec:      bool = False
    t3_cloud_test:   bool = False
    t3_ema_conv:     bool = False

    # ── Tier 4 / skip sub-conditions ─────────────────────────────
    t4_hard_stop:    bool = False
    t4_fib_resist:   bool = False
    t4_downtrend:    bool = False

    # ── Volume ───────────────────────────────────────────────────
    vol_ratio:          float = 1.0
    vol_ratio_5d_avg:   float = 1.0   # mean vol_ratio, trailing 5 bars — persistence read (Leadership)
    vol_ratio_trigger_max: float = 1.0  # max vol_ratio over the same window recent_cci_recovery scans (Entry Quality)
    trend_phase:        str   = "NONE"   # EMERGING | ESTABLISHED | EXTENDED | NONE

    # ── Suggestion 2: Score component audit ──────────────────────
    # Dict mapping each score contribution label → points added.
    # Populated by compute_bar(); empty dict means audit disabled.
    score_components:   dict  = None

    def __post_init__(self):
        if self.score_components is None:
            self.score_components = {}

    # ── Suggestion 3: Tier-1 path audit ──────────────────────────
    t1_path:            str   = ""       # "A" | "B" | "C" | ""
    cci_rising:         bool  = False    # CCI building below -50 with positive slope
    fresh_base_breakout:bool  = False    # Stage-2 / long-base breakout detected
    rs_top_decile:      bool  = False    # composite RS in top ~10% of universe
    rs1:                float = 0.0      # 1-month RS vs Nifty
    rs3:                float = 0.0      # 3-month RS vs Nifty (primary)
    rs6:                float = 0.0      # 6-month RS vs Nifty
    rs_composite:       float = 0.0      # weighted composite RS vs Nifty — UNCHANGED,
                                          # still the value every Tier-1/Tier-2 gate and
                                          # legacy breakpoint ladder was calibrated against.
                                          # Do not repurpose this field for the new
                                          # Leadership RS Composite redesign — see
                                          # rs_vs_sector / rs_consistency / rs_momentum below.
    trend_age_bars:     int   = 0        # bars since EMA20 first crossed above EMA50

    # ── Leadership redesign: Relative Strength vs Sector ──────────
    # Additive, backward-compatible: only populated when build_indicators()
    # is given a sector benchmark series (see sector_series param / Sector
    # RS section below). rs_vs_sector defaults to 0.0 (neutral) when no
    # sector benchmark is wired in for a symbol — mirrors the existing
    # "no sector benchmark wired in -> flat neutral credit" pattern already
    # used by pillar_engine.l_sector_leadership_note.
    rs_vs_sector:       float = 0.0      # weighted composite RS vs sector benchmark (or 0.0 if unavailable)
    rs_sector_available: bool = False    # True only if a real sector benchmark series was used
    # [2026-12-08] Weekly sector strength (Leadership's Market/Sector component). Weekly RRG of the sector
    # benchmark vs Nifty as of the last COMPLETED week (causal). Unavailable -> defaults below.
    sector_weekly_available: bool = False
    sector_weekly_rr:    float = 100.0   # weekly RS-Ratio  (100 = neutral)
    sector_weekly_rm:    float = 100.0   # weekly RS-Momentum (100 = neutral)
    sector_weekly_strength: float = 50.0 # 0-100 (50 = neutral)
    # [2026-12-10] 3-point daily DIRECTION of the sector's strength (last three COMPLETED daily RRG points).
    # +1 rising / -1 falling / 0 flat or mixed. Lets Leadership react within the week; see utils/sector_weekly.py.
    sector_dir_available: bool = False
    sector_dir:          int   = 0
    sector_dir_net:      float = 0.0     # strength change across the three points
    rs_consistency:     float = 0.0      # 0-1: how directionally aligned rs1/rs3/rs6 are (vs Nifty)
    rs_momentum:        float = 0.0      # rs_composite(now) - rs_composite(~10 bars ago); improving RS
    trend_freshness:    int   = 0        # 0-100: 100=brand-new cross, decays with age

    # ── Entry Quality / Extension: real measurements ──────────────
    # These are computed in compute_bar() using actual price vs indicator levels.
    # Passed to conviction_score_v1's entry_quality calc, decision_engine._extension(),
    # and legacy_scoring_diagnostic.legacy_entry_quality() (diagnostic only) for scoring.
    ema20_pct_dist:     float = 0.0      # % price is above EMA20 (positive = above)
    ema50_pct_dist:     float = 0.0      # % price is above EMA50
    pivot_high_dist:    float = 0.0      # % price is above last pivot high (>0 = extended past pivot)
    price_move_since_setup: float = 0.0  # % move from setup trigger close to current close
    # [FIX v9.1] has_active_setup=False means no genuine setup was found at all —
    # bars_since_setup/setup_detected_bar are -1 sentinels in that case, NOT 0.
    # Always check has_active_setup before trusting bars_since_setup==0 as "Fresh".
    has_active_setup:         bool  = False
    bars_since_setup:        int   = -1        # bars elapsed since setup_detected_bar; -1 = no active setup
    bars_since_setup_actual: int   = -1        # alias: uncapped value — use for all admission logic
    bars_since_setup_band:   str   = "No Signal"  # No Signal | Fresh(0-3) | Actionable(4-7) | Late(8-14) | Extended(>14)
    setup_detected_bar:      int   = -1       # bar index where setup first fired (any_buy); -1 = none

    # ── ATR-normalised extension (v9 PRIMARY freshness metric) ────
    # Measures how far price has moved from the setup trigger in ATR units.
    # Volatility-adjusted: a 3% move in a high-ATR stock is not extended;
    # the same move in a low-ATR stock may be significantly extended.
    #
    # atr_at_setup      : ATR(14) value at the setup trigger bar
    # extension_atr      : (price_move_since_setup %) / (atr_at_setup / trigger_close * 100)
    #                      i.e. how many ATRs price has moved since signal fired
    # extension_score_atr: integer bucket (0=Actionable, 1=Late, 2=Extended)
    #                      used for fast groupby in backtest reports
    # atr_band           : string label ("Actionable" | "Late" | "Extended")
    #                      primary freshness label for _atr_band_breakdown()
    atr_at_setup:        float = 0.0     # ATR(14) at setup trigger bar
    extension_atr:       float = 0.0     # price_move / atr_at_setup (in ATR units)
    extension_score_atr: int   = 0       # 0=Actionable, 1=Late, 2=Extended
    atr_band:            str   = "Actionable"  # human-readable tier label

    # ── Structural entry flag ─────────────────────────────────────
    # True when is_tier1_prime fired via Path A (structural pullback) but
    # no momentum-based buy_type was assigned.  Used for diagnostics and
    # to decide whether to tighten Path A's score floor.
    structural_entry:    bool  = False

    # ── LL Opportunity + Stochastic Convergence (migrated from Five
    #    Pillars — see utils/ll_opportunity.py, utils/stoch_convergence.py) ──
    ll_actionable:      bool  = False   # defended Lower-Low spring, reclaimed
    ll_defended:        bool  = False   # LL price never re-broken since
    ll_distance_atr:    float = 0.0     # close vs LL price, in ATR units
    ll_bars_since_reclaim: int = -1     # bars since the reclaim happened; -1 = unknown/not reclaimed
    ll_price:           float = 0.0
    ll_bonus_pts:        int   = 0       # 0..params.ll_bonus_max
    stoch_k:            float = 0.0
    stoch_d:             float = 0.0
    stoch_reignition:      bool  = False   # fresh %K/%D cross-up or cross out of oversold
    stoch_reignition_kind:  str   = ""      # "cross_up" | "from_oversold" | "" — see stoch_convergence.py
    stoch_bars_since_reignition: int = -1  # bars since qualifying reignition; -1 = none found within lookback
    stoch_confluence:        bool  = False   # stoch cross lines up with a VWAP touch/reclaim
    stoch_vwap_touch:          bool  = False   # price touched VWAP intraday (pre-reversal)
    stoch_vwap_reclaim:          bool  = False   # price closed back above VWAP after the touch
    stoch_vwap_bars_since_touch:  int   = -1     # bars since the VWAP touch; -1 = unknown/no touch found
    stoch_bonus_pts:           int   = 0       # 0..params.stoch_bonus_max
    opportunity_bonus_pts:       int   = 0       # ll_bonus_pts + stoch_bonus_pts, already applied to norm_score

    # ── CV4/SMC redesign additive fields (masterscanner_scoring_redesign_FINAL.md §2) ──
    # SMCState carrier: populated by whichever caller ran
    # utils.smc_engine.compute_smc_state() for this symbol/bar (Phase 2
    # wiring in scanner_engine.py, Phase 3 wiring in dore_engine.py Stage
    # 2.5). None until that wiring runs — every CV4 consumer must treat a
    # None smc_state as SMC-NEUTRAL/tier-0, never as an error.
    smc_state: object = None   # Optional["utils.smc_engine.SMCState"] — object to avoid a hard import cycle

    # [Structural gate wiring, 2026-08-15] freshest BULLISH OrderBlock for
    # this symbol/bar (utils.smc_engine.detect_order_blocks()'s bull_obs
    # series, latest entry), when scanner_engine.py's SMC block computed
    # one. Same None-is-neutral convention as smc_state above — a symbol
    # with no active Order Block is the common case, not an error.
    order_block: object = None   # Optional["utils.smc_engine.OrderBlock"]

    # (atr_expansion_ratio removed 2026-10-05, audit P1 #14: never assigned in
    #  production; see the note in utils/extension_shared.py.)


# ══════════════════════════════════════════════════════════════════
#  PRE-COMPUTED SERIES BUNDLE  (passed into the bar loop once)
# ══════════════════════════════════════════════════════════════════

@dataclass
class IndicatorArrays:
    """
    All full-length indicator Series for a single symbol.
    Built once per symbol, reused across all bars.
    """
    # ── Required fields (no defaults) — must come first ───────────────────
    c:            pd.Series   # close
    h:            pd.Series   # high
    l:            pd.Series   # low
    o:            pd.Series   # open
    v:            pd.Series   # volume

    e20:          pd.Series
    e50:          pd.Series
    e200:         pd.Series
    e9:           pd.Series   # EMA9 — fast pair w/ e21, EQ-specific short-term timing read
    e21:          pd.Series   # EMA21 — deliberately separate from e20/e50's medium-term read
    rsi_s:        pd.Series
    atr_s:        pd.Series
    cci_s:        pd.Series
    adx_s:        pd.Series   # ADX(14)
    vol_avg:      pd.Series
    atr_sma20:    pd.Series
    atr_sma_comp: pd.Series   # SMA(ATR, comp_bars) — for compression check

    bb_upper:     pd.Series
    bb_lower:     pd.Series
    kc_upper:     pd.Series
    kc_lower:     pd.Series
    squeeze_series: pd.Series  # bool Series: BB inside KC

    cloud_top:    pd.Series
    cloud_bottom: pd.Series

    nifty_aligned: pd.Series   # Nifty close reindexed to symbol's trading days

    # ── Optional fields (default=None) — must come after required ─────────
    # P1: Precomputed pivot series (full-length, NaN where not a pivot)
    ph_series: pd.Series = None   # pivot highs
    pl_series: pd.Series = None   # pivot lows
    # Dimension 2 (structural ceiling): causal-confirmed pivots — safe to
    # index at any as-of bar i inside a walk-forward loop. See
    # utils.structural_levels.causal_pivot_series() for why this differs
    # from ph_series/pl_series above.
    ph_causal: pd.Series = None
    pl_causal: pd.Series = None
    # Leadership redesign: sector benchmark close, reindexed to the symbol's
    # trading days exactly like nifty_aligned. None when no sector benchmark
    # is available for this symbol's sector (e.g. sector_map has no mapping,
    # or caller didn't pass sector_series into build_indicators()) — every
    # rs_vs_sector consumer must treat None as "unavailable", not "flat".
    sector_aligned: pd.Series = None
    # Raw numpy arrays for P3 (fast scalar access)
    _c_arr:   np.ndarray = None
    _h_arr:   np.ndarray = None
    _l_arr:   np.ndarray = None
    _cci_arr: np.ndarray = None
    _e20_arr: np.ndarray = None
    _e50_arr: np.ndarray = None
    _e200_arr: np.ndarray = None
    _e9_arr:  np.ndarray = None
    _e21_arr: np.ndarray = None
    _atr_arr: np.ndarray = None
    _vol_arr: np.ndarray = None
    _vavg_arr: np.ndarray = None
    _adx_arr:  np.ndarray = None
    _nifty_arr: np.ndarray = None
    _sector_arr: np.ndarray = None   # None when no sector benchmark available (see sector_aligned)
    _sector_w_rr: np.ndarray = None  # weekly sector RS-Ratio per bar (NaN until enough weeks); None = unavailable
    _sector_w_rm: np.ndarray = None  # weekly sector RS-Momentum per bar
    _sector_dir: np.ndarray = None       # 3-point daily direction per bar (int8: +1 / 0 / -1); None = unavailable
    _sector_dir_net: np.ndarray = None   # strength change over those three points
    _sector_dir_ok: np.ndarray = None    # bool: all three points existed
    # Per-bar Nifty regime code, aligned to this symbol's own bar index:
    # 1=bull, -1=bear, 0=neutral. None for the live scanner (single "as of
    # now" read stays in params.nifty_regime_val, its original behaviour,
    # unchanged). Populated only by the backtest path (see
    # build_indicators(nifty_regime_series=...) below) so a bar entered in
    # 2024 is gated by the regime AS OF 2024, not by whatever regime.py
    # reads on the day the backtest happens to be run.
    _nifty_regime_arr: np.ndarray = None
    # PERF-6: numpy shadows for series that were still hitting .iloc[i]
    # in compute_bar() every bar (P3 was only partially applied).
    _o_arr:        np.ndarray = None
    _rsi_arr:      np.ndarray = None
    _atr_sma20_arr: np.ndarray = None
    _atr_sma_comp_arr: np.ndarray = None
    _cloud_top_arr:    np.ndarray = None
    _cloud_bottom_arr: np.ndarray = None
    _squeeze_arr:      np.ndarray = None
    # Precomputed once per symbol (see build_indicators) and sliced causally
    # per bar in compute_bar()'s score_ll_opportunity call -- without this,
    # find_active_ll() falls back to compute_swing_labels() from scratch on
    # every bar (profiled: ~9% of total backtest time per symbol, identical
    # bug pattern to the one already fixed in pillar_engine._score_structure
    # for the Five Pillars path).
    swing_labels_full: pd.DataFrame = None


# ══════════════════════════════════════════════════════════════════
#  ADX HELPER  (vectorised — computed once per symbol)
# ══════════════════════════════════════════════════════════════════

def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Vectorised Wilder-smoothed ADX."""
    h = high.to_numpy(dtype=float)
    l = low.to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)
    n = len(c)

    tr  = np.zeros(n)
    pdm = np.zeros(n)   # +DM
    mdm = np.zeros(n)   # -DM

    for i in range(1, n):
        hl  = h[i] - l[i]
        hpc = abs(h[i] - c[i - 1])
        lpc = abs(l[i] - c[i - 1])
        tr[i] = max(hl, hpc, lpc)

        up   = h[i] - h[i - 1]
        down = l[i - 1] - l[i]
        pdm[i] = up   if up > down and up > 0   else 0.0
        mdm[i] = down if down > up and down > 0 else 0.0

    # Wilder smoothing (EMA with alpha = 1/period)
    alpha = 1.0 / period
    atr_w  = np.zeros(n)
    pdm_w  = np.zeros(n)
    mdm_w  = np.zeros(n)

    # Seed
    if n > period:
        atr_w[period]  = tr[1:period + 1].sum()
        pdm_w[period]  = pdm[1:period + 1].sum()
        mdm_w[period]  = mdm[1:period + 1].sum()
        for i in range(period + 1, n):
            atr_w[i]  = atr_w[i - 1]  - atr_w[i - 1]  / period + tr[i]
            pdm_w[i]  = pdm_w[i - 1]  - pdm_w[i - 1]  / period + pdm[i]
            mdm_w[i]  = mdm_w[i - 1]  - mdm_w[i - 1]  / period + mdm[i]

    pdi = np.where(atr_w > 0, 100 * pdm_w / atr_w, 0.0)
    mdi = np.where(atr_w > 0, 100 * mdm_w / atr_w, 0.0)
    dx  = np.where((pdi + mdi) > 0, 100 * np.abs(pdi - mdi) / (pdi + mdi), 0.0)

    # Smooth DX to get ADX
    adx_arr = np.zeros(n)
    first = 2 * period
    if n > first:
        adx_arr[first] = dx[period + 1: first + 1].mean()
        for i in range(first + 1, n):
            adx_arr[i] = (adx_arr[i - 1] * (period - 1) + dx[i]) / period

    adx_arr[:first] = np.nan
    return pd.Series(adx_arr, index=close.index)


# ══════════════════════════════════════════════════════════════════
#  SERIES BUILDER  (call once per symbol)
# ══════════════════════════════════════════════════════════════════

def build_indicators(
    df:     pd.DataFrame,
    nifty:  pd.Series,
    params: ScoringParams,
    sector_series: "pd.Series | None" = None,
    nifty_regime_series: "pd.Series | None" = None,
) -> IndicatorArrays:
    """
    Pre-compute every indicator Series for the full OHLCV history.
    Imported helpers come from scanner_engine to avoid circular deps.
    Speed: CCI is vectorised; ADX computed once here.

    sector_series : optional close-price Series for this symbol's sector
        benchmark (e.g. a sector-basket average — see utils.sector_map for
        symbol->sector lookup). Purely additive: omit it (or pass None)
        and every existing caller/backtest keeps computing bit-for-bit
        identical output. When provided, it feeds the new Leadership
        "RS vs Sector" component only — no existing Tier-1/Tier-2 gate
        or rs_composite (vs Nifty) is affected.
    """
    from utils.scanner_engine import (
        ema, sma, rsi, atr, cci, ichimoku, _strip_tz,
    )

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    e20  = ema(c, params.ema_fast_period)
    e50  = ema(c, params.ema_mid_period)
    e200 = ema(c, params.ema_slow_period)
    e9   = ema(c, 9)    # EQ-specific fast pair — deliberately separate from
    e21  = ema(c, 21)   # e20/e50's medium-term structural read (see compute_bar)
    rsi_s    = rsi(c, 21)
    atr_s    = atr(h, l, c, 14)
    cci_s    = cci(c, params.cci_len)
    adx_s    = _adx(h, l, c, 14)          # NEW: ADX pre-computed
    vol_avg  = sma(v, 20)
    atr_sma20    = sma(atr_s, 20)
    atr_sma_comp = sma(atr_s, params.t2_comp_bars)

    # Bollinger Bands
    bb_mid   = sma(c, 20)
    bb_std   = c.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std

    # Keltner Channels
    kc_mid   = ema(c, 20)
    kc_upper = kc_mid + 1.5 * atr_s
    kc_lower = kc_mid - 1.5 * atr_s

    squeeze_series = (bb_upper < kc_upper) & (bb_lower > kc_lower)

    # Ichimoku
    _, _, senkou_a, senkou_b = ichimoku(h, l)
    cloud_top    = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
    cloud_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)

    # Nifty alignment (tz-safe)
    _c_idx  = _strip_tz(c.index)
    _nifty  = nifty.copy()
    _nifty.index = _strip_tz(_nifty.index)
    nifty_aligned = _nifty.reindex(_c_idx, method="ffill")

    # Per-bar regime (backtest only — see IndicatorArrays._nifty_regime_arr).
    # nifty_regime_series is date-indexed str ("bull"/"bear"/"neutral"),
    # one entry per Nifty trading day; ffill-align it to this symbol's own
    # bar index exactly like nifty_aligned above, then code it for fast
    # per-bar lookup in compute_bar().
    _nifty_regime_arr = None
    if nifty_regime_series is not None and len(nifty_regime_series) > 0:
        _nrs = nifty_regime_series.copy()
        _nrs.index = _strip_tz(_nrs.index)
        _nrs_aligned = _nrs.reindex(_c_idx, method="ffill")
        _code = {"bull": 1, "bear": -1}
        _nifty_regime_arr = _nrs_aligned.map(lambda v: _code.get(v, 0)).values.astype(np.int8)

    # Sector alignment (tz-safe) — same pattern as Nifty above.
    # Left as None when the caller has no sector benchmark for this symbol;
    # every rs_vs_sector consumer treats None as "unavailable" (neutral),
    # never as "flat 0% return".
    sector_aligned = None
    if sector_series is not None and len(sector_series) > 0:
        _sector = sector_series.copy()
        _sector.index = _strip_tz(_sector.index)
        sector_aligned = _sector.reindex(_c_idx, method="ffill")

    # ── P1: Precompute pivot series once ─────────────────────────────
    from utils.pivot_engine import build_pivot_series
    ph_series, pl_series = build_pivot_series(h, l, params.pvt_lb)

    # Precompute swing labels once too -- compute_bar()'s score_ll_opportunity
    # call reads the exact same ph_series/pl_series pair, and without this
    # find_active_ll() falls back to compute_swing_labels() from scratch on
    # every bar (~9% of total backtest time/symbol, profiled 2026-07).
    from utils.swing_structure import compute_swing_labels
    swing_labels_full = compute_swing_labels(ph_series, pl_series)

    # ── Dimension 2 (structural ceiling): causal pivot series ────────
    # NOT the same as ph_series/pl_series above. Those use a centered
    # rolling window (lookahead-safe only for live scanning, where
    # "today" is always the last bar). structural_levels.causal_pivot_series
    # re-indexes each pivot's confirmation lb bars forward so that, at
    # any as-of bar i inside this walk-forward loop, ph_causal[j]/pl_causal[j]
    # for j <= i was genuinely confirmable using only bars <= i. Computed
    # once per symbol here; indexed per-bar in generate_signals_historical().
    from utils.structural_levels import causal_pivot_series
    ph_causal, pl_causal = causal_pivot_series(h, l, params.pvt_lb)

    # ── P3: Cache numpy arrays for fast scalar access ─────────────
    # [2026-08-24] float32, not float64: these are read-only scalar-access
    # shadows of Series that pandas already computed in float64 above (ema/
    # rsi/atr/cci/adx/etc. all ran at full precision before this point) —
    # downcasting here only affects the copy compute_bar() indexes into per
    # bar, not the indicator math itself. float32's ~7 significant digits
    # is far more than needed for NSE price/indicator comparisons (0-100
    # oscillator ranges, prices up to ~1e5), so this is precision-safe.
    _c_arr    = c.values.astype(np.float32)
    _h_arr    = h.values.astype(np.float32)
    _l_arr    = l.values.astype(np.float32)
    _cci_arr  = cci_s.values.astype(np.float32)
    _e20_arr  = e20.values.astype(np.float32)
    _e50_arr  = e50.values.astype(np.float32)
    _e200_arr = e200.values.astype(np.float32)
    _e9_arr   = e9.values.astype(np.float32)
    _e21_arr  = e21.values.astype(np.float32)
    _atr_arr  = atr_s.values.astype(np.float32)
    _vol_arr  = v.values.astype(np.float32)
    _vavg_arr = vol_avg.values.astype(np.float32)
    _adx_arr  = adx_s.values.astype(np.float32)
    _nifty_arr = nifty_aligned.values.astype(np.float32)
    _sector_arr = sector_aligned.values.astype(np.float32) if sector_aligned is not None else None
    # [2026-12-08] Weekly sector strength (causal, last completed week) -- same RRG maths as the Sectors page.
    _sector_w_rr = _sector_w_rm = None
    _sector_dir = _sector_dir_net = _sector_dir_ok = None
    if sector_aligned is not None:
        try:
            from utils.sector_weekly import weekly_sector_rrg_daily
            _wk = weekly_sector_rrg_daily(sector_aligned, nifty_aligned)
            if _wk is not None:
                _sector_w_rr = _wk["rr"].values.astype(np.float64)
                _sector_w_rm = _wk["rm"].values.astype(np.float64)
        except Exception:
            _sector_w_rr = _sector_w_rm = None
        # [2026-12-10] 3-point daily direction (reacts inside the week; one bar lagged -> backtest == live)
        try:
            from utils.sector_weekly import sector_direction_daily
            _sd = sector_direction_daily(sector_aligned, nifty_aligned)
            if _sd is not None:
                _sector_dir = _sd["dir"].values.astype(np.int8)
                _sector_dir_net = _sd["net"].values.astype(np.float64)
                _sector_dir_ok = _sd["ok"].values.astype(bool)
        except Exception:
            _sector_dir = _sector_dir_net = _sector_dir_ok = None

    # PERF-6: the remaining series compute_bar() reads by index every bar.
    # squeeze_series is bool; keep it bool (not float) to skip a cast.
    _o_arr            = o.values.astype(np.float32)
    _rsi_arr          = rsi_s.values.astype(np.float32)
    _atr_sma20_arr    = atr_sma20.values.astype(np.float32)
    _atr_sma_comp_arr = atr_sma_comp.values.astype(np.float32)
    _cloud_top_arr    = cloud_top.values.astype(np.float32)
    _cloud_bottom_arr = cloud_bottom.values.astype(np.float32)
    _squeeze_arr      = squeeze_series.values.astype(bool)

    return IndicatorArrays(
        c=c, h=h, l=l, o=o, v=v,
        e20=e20, e50=e50, e200=e200, e9=e9, e21=e21,
        rsi_s=rsi_s, atr_s=atr_s, cci_s=cci_s, adx_s=adx_s,
        vol_avg=vol_avg, atr_sma20=atr_sma20, atr_sma_comp=atr_sma_comp,
        bb_upper=bb_upper, bb_lower=bb_lower,
        kc_upper=kc_upper, kc_lower=kc_lower,
        squeeze_series=squeeze_series,
        sector_aligned=sector_aligned,
        cloud_top=cloud_top, cloud_bottom=cloud_bottom,
        nifty_aligned=nifty_aligned,
        ph_series=ph_series, pl_series=pl_series,
        ph_causal=ph_causal, pl_causal=pl_causal,
        swing_labels_full=swing_labels_full,
        _c_arr=_c_arr, _h_arr=_h_arr, _l_arr=_l_arr, _cci_arr=_cci_arr,
        _e20_arr=_e20_arr, _e50_arr=_e50_arr, _e200_arr=_e200_arr,
        _e9_arr=_e9_arr, _e21_arr=_e21_arr,
        _atr_arr=_atr_arr, _vol_arr=_vol_arr, _vavg_arr=_vavg_arr,
        _adx_arr=_adx_arr, _nifty_arr=_nifty_arr, _sector_arr=_sector_arr,
        _sector_w_rr=_sector_w_rr, _sector_w_rm=_sector_w_rm,
        _sector_dir=_sector_dir, _sector_dir_net=_sector_dir_net, _sector_dir_ok=_sector_dir_ok,
        _nifty_regime_arr=_nifty_regime_arr,
        _o_arr=_o_arr, _rsi_arr=_rsi_arr, _atr_sma20_arr=_atr_sma20_arr,
        _atr_sma_comp_arr=_atr_sma_comp_arr, _cloud_top_arr=_cloud_top_arr,
        _cloud_bottom_arr=_cloud_bottom_arr, _squeeze_arr=_squeeze_arr,
    )


# ══════════════════════════════════════════════════════════════════
#  PIVOT HELPERS  (shared, no indicator dependency)
# ══════════════════════════════════════════════════════════════════

# ── P4: Module-level PivotCache keyed by id(ia) ─────────────────
# FIX: use WeakValueDictionary so entries are evicted when IndicatorArrays
# objects are garbage-collected, preventing stale cache hits from ID reuse.
import weakref as _weakref
_pivot_caches: "_weakref.WeakValueDictionary" = None   # lazily initialised

def _get_pivot_cache(ia, confirm_lag: int = 0, pvt_lb: int = 20, window_mult: int = 3):
    global _pivot_caches
    from utils.pivot_engine import PivotCache
    if _pivot_caches is None:
        _pivot_caches = _weakref.WeakValueDictionary()
    key = (id(ia), int(pvt_lb), int(window_mult), int(confirm_lag))
    cache = _pivot_caches.get(key)
    if cache is None:
        # confirm_lag: ph_series/pl_series are CENTERED-window pivots over the
        # full history, so bar j is only knowable from bar j+lb on. Without the
        # lag a historical bar i would see pivots confirmed up to lb bars in
        # its own future (harmonic/ABCD leak). No-op on a live final bar.
        # [audit fix] was a hardcoded 20: ph_series/pl_series are built with params.pvt_lb
        # (build_indicators), so the cache window must use the same lookback.
        cache = PivotCache(ia.ph_series, ia.pl_series, pvt_lb, confirm_lag=confirm_lag,
                           window_mult=window_mult)
        _pivot_caches[key] = cache
    return cache


def _get_pivots(ia: IndicatorArrays, i: int, pvt_lb: int, window_mult: int = 3):
    """
    P1/P4/P5 optimised pivot + pattern detection.
      P1: reads precomputed pivot series (no per-bar slice)
      P4: PivotCache only rebuilds when a new pivot forms at bar i
      P5: harmonic and ABCD ratio checks
    """
    from utils.pivot_engine import detect_harmonic_nb, detect_abcd_nb

    if pvt_lb < 2 or i < pvt_lb * 2:
        return [], [], False, False, False, False

    cache = _get_pivot_cache(ia, confirm_lag=pvt_lb, pvt_lb=pvt_lb, window_mult=window_mult)
    pv_prices_arr, pv_is_high_arr = cache.get(i)

    if pv_prices_arr is None or len(pv_prices_arr) < 4:
        return [], [], False, False, False, False

    # P5: harmonic
    harm_bull = harm_bear = False
    if len(pv_prices_arr) >= 5:
        h_bull, h_bear = detect_harmonic_nb(pv_prices_arr[:5], pv_is_high_arr[:5])
        harm_bull = bool(h_bull)
        harm_bear = bool(h_bear)

    # P5: ABCD
    cur_c  = ia._c_arr[i]   if ia._c_arr  is not None else float(ia.c.iloc[i])
    cur_o  = ia._o_arr[i]   if ia._o_arr  is not None else float(ia.o.iloc[i])
    prev_h = ia._h_arr[i-1] if (ia._h_arr is not None and i >= 1) else cur_c
    abcd_bull, abcd_bear = detect_abcd_nb(
        pv_prices_arr[:4], pv_is_high_arr[:4],
        cur_c, cur_o, float(prev_h),
    )

    return (list(pv_prices_arr), list(pv_is_high_arr),
            harm_bull, harm_bear, bool(abcd_bull), bool(abcd_bear))


# ══════════════════════════════════════════════════════════════════
#  COMPUTE_BAR  — THE SINGLE SOURCE OF TRUTH
# ══════════════════════════════════════════════════════════════════

def leadership_prescreen(
    df: pd.DataFrame, nifty: pd.Series, min_bars: int = 210,
    early_momentum_pct_move_floor: float = 0.8,
    early_momentum_vol_ratio: float = 2.0,
    early_momentum_rs_slope_lookback: int = 5,
    early_momentum_breakout_lookback: int = 20,
) -> bool:
    """
    Cheap Leadership approximation, run BEFORE build_indicators().

    Re-added 2026-07-24 after being pulled out along with the broken
    compute_conviction_v4 reference (see scanner_engine.py's score_stock
    docstring note) — this function itself never depended on v4; it's a
    standalone RS/trend approximation with its own hardcoded threshold,
    not a v4 threshold. Restored as-is, just re-pointed at v3's real
    floor in the docstring/comment below.

    Leadership-first staged elimination only reduces scan time if the
    elimination happens before the expensive part of the pipeline —
    build_indicators() computes EMA20/50/200, RSI, ATR, CCI, ADX
    (Wilder-smoothed, not vectorisable), Bollinger/Keltner bands, pivots,
    and fib levels for EVERY symbol regardless of whether Leadership will
    later reject it. Gating inside CV1 (which only ever sees the output
    of build_indicators) is too late to save that cost.

    This function computes ONLY what a rough RS + trend read needs — three
    pct_change() comparisons against Nifty and two EMAs — skipping ADX,
    Bollinger/Keltner, CCI, and pivot/fib detection entirely. Those are the
    costliest parts of build_indicators(), so a reject here is the actual
    time saving.

    DELIBERATELY LOOSE: this is an approximation of ls_rs_composite +
    trend, not the real Leadership score (no ADX, no persistent_strength,
    no EMA slope). A false negative here silently drops a symbol from the
    scan with no diagnostic, so the bar is set well below v3's real
    Actionable Leadership floor. Validate the false-negative rate against
    a full (non-prescreened) run before trusting this in a live scan
    you're relying on for the day's trades.

    EARLY-MOMENTUM OVERRIDE (structural — closes a structural blind spot):
    the base RS+trend reject fires when BOTH rs_composite_approx (a
    21/63/126-day weighted RS read) AND EMA20>EMA50 are weak. That's
    exactly the signature of a fresh breakout or reversal — a stock whose
    medium-term RS is still negative from a prior downtrend and whose
    EMA20 hasn't crossed EMA50 yet, but whose *character* is already
    changing. Without an override, that stock is eliminated here and
    never reaches full CV1 scoring, the live scan output, or DORE —
    regardless of how DORE's own ranking is tuned, since DORE only ever
    sees what's still in the universe by the time it runs.

    Deliberately NOT primarily a price-move filter: the objective is to
    catch a change in structure, not a big move — professional entries
    often happen at +1-2%, on the evidence that a larger move is
    beginning, not after it's already happened. A big move today is
    actually the case the base prescreen already lets through (a large
    move usually drags rs_composite/EMA20 far enough to pass on its
    own); the override exists for the SMALL early move with real
    structural evidence behind it. So the override fires on:

        (EMA9 crossed above/below EMA21 in the trade's direction)
              AND
        (Volume Ratio >= early_momentum_vol_ratio)
              AND
        (RS slope improving/worsening in the trade's direction, i.e.
         rs_composite_approx is trending toward strength, not just
         weak-but-flat)
              OR
        (a cheap breakout proxy: today's close clears the prior
         `early_momentum_breakout_lookback`-day high/low — a stand-in
         for a real pivot/resistance breakout, which needs the
         pivot/fib detection build_indicators() does and so isn't
         available this early)

    `early_momentum_pct_move_floor` (default 0.8%) is deliberately NOT
    the primary signal — it's just a noise guard so a fractional-percent
    wiggle inside the day's bid/ask spread can't trigger the override on
    EMA/volume/RS alone. All of this is computed only inside this
    already-cold branch (RS at an earlier bar, two more EMA spans, a
    rolling high/low) on the same "already-have-the-columns" budget as
    the rest of this function — still no ADX, Bollinger/Keltner, CCI, or
    real pivot/fib detection. Tune early_momentum_pct_move_floor /
    early_momentum_vol_ratio / early_momentum_rs_slope_lookback /
    early_momentum_breakout_lookback to control how aggressively this
    catches early structural change vs. how much of the original
    compute saving it gives back.

    Returns True  -> proceed to build_indicators() / full CV1 scoring
    Returns False -> reject now, skip the full indicator build entirely
    """
    if len(df) < min_bars or len(nifty) < min_bars:
        return True   # not enough history to prescreen safely — let it through

    # [2026-08-17 duplicate-index fix] nifty.reindex() below raises
    # "cannot reindex on an axis with duplicate labels" if `nifty`'s own
    # index isn't unique (a duplicate df.index as the reindex TARGET is
    # harmless — pandas just emits repeated rows — it's the SOURCE object,
    # here `nifty`, that must be unique). fetch_nifty() now dedupes before
    # caching, but this stays as a cheap defensive check in case `nifty`
    # ever arrives from a path that doesn't go through fetch_nifty().
    if nifty.index.duplicated().any():
        nifty = nifty[~nifty.index.duplicated(keep="last")].sort_index()

    c = df["close"]
    n = nifty.reindex(df.index).ffill()

    try:
        rs1 = float(c.pct_change(21).iloc[-1]  - n.pct_change(21).iloc[-1])
        rs3 = float(c.pct_change(63).iloc[-1]  - n.pct_change(63).iloc[-1])
        rs6 = float(c.pct_change(126).iloc[-1] - n.pct_change(126).iloc[-1])
    except (IndexError, ZeroDivisionError):
        return True   # can't compute cleanly — don't risk a false reject

    # Mirrors rs_composite's weighting (rs1*0.15 + rs3*0.50 + rs6*0.25) minus
    # the 21-bar-vs-longer-window rs term, close enough for a coarse filter.
    rs_composite_approx = rs1 * 0.15 + rs3 * 0.50 + rs6 * 0.25

    e20 = c.ewm(span=20, adjust=False).mean().iloc[-1]
    e50 = c.ewm(span=50, adjust=False).mean().iloc[-1]
    trend_up = bool(e20 > e50)

    # Reject only when BOTH signals are weak — either one passing is enough
    # to proceed to full scoring. -0.02 (not 0.0) gives a buffer below the
    # real ls_rs breakpoints so mild RS weakness with an intact trend still
    # gets a full evaluation.
    if rs_composite_approx <= -0.02 and not trend_up:
        # Early-momentum override — see docstring. Checked only in this
        # branch (not on every symbol) to keep the common-case cost
        # identical to before.
        try:
            raw_move_today = float(c.pct_change().iloc[-1]) * 100
            pct_move_today = abs(raw_move_today)
            if pct_move_today < early_momentum_pct_move_floor:
                return False  # not even a noise-guard-clearing wiggle — no point checking structure

            # EMA9/21 — short-term structure only, deliberately separate
            # from the base check's EMA20/50 medium-term trend read.
            ema9 = c.ewm(span=9, adjust=False).mean().iloc[-1]
            ema21 = c.ewm(span=21, adjust=False).mean().iloc[-1]
            ema9_bullish = ema9 > ema21
            ema9_bearish = ema9 < ema21

            # Volume expansion.
            if "volume" in df.columns:
                vol = df["volume"]
                avg_vol20 = float(vol.tail(21).iloc[:-1].mean())  # prior 20 bars, excludes today
                vol_ratio_today = float(vol.iloc[-1]) / avg_vol20 if avg_vol20 > 0 else 0.0
            else:
                vol_ratio_today = 0.0
            vol_expanding = vol_ratio_today >= early_momentum_vol_ratio

            # RS slope — is rs_composite_approx itself improving (or
            # worsening, for the short side) vs. `lookback` bars ago,
            # i.e. accelerating toward strength rather than just weak.
            lb = early_momentum_rs_slope_lookback
            rs1_p = float(c.pct_change(21).iloc[-1 - lb]  - n.pct_change(21).iloc[-1 - lb])
            rs3_p = float(c.pct_change(63).iloc[-1 - lb]  - n.pct_change(63).iloc[-1 - lb])
            rs6_p = float(c.pct_change(126).iloc[-1 - lb] - n.pct_change(126).iloc[-1 - lb])
            rs_composite_prior = rs1_p * 0.15 + rs3_p * 0.50 + rs6_p * 0.25
            rs_slope_up = rs_composite_approx > rs_composite_prior
            rs_slope_down = rs_composite_approx < rs_composite_prior

            # Cheap breakout proxy — real pivot/resistance detection needs
            # build_indicators(), so this is a rolling-high/low stand-in.
            bl = early_momentum_breakout_lookback
            prior_high = float(c.iloc[-1 - bl:-1].max())
            prior_low = float(c.iloc[-1 - bl:-1].min())
            breakout_up = float(c.iloc[-1]) > prior_high
            breakout_down = float(c.iloc[-1]) < prior_low

            structural_bullish = ema9_bullish and vol_expanding and rs_slope_up and raw_move_today > 0
            structural_bearish = ema9_bearish and vol_expanding and rs_slope_down and raw_move_today < 0
            breakout_trigger = breakout_up or breakout_down

            if structural_bullish or structural_bearish or breakout_trigger:
                return True
        except (IndexError, ZeroDivisionError, ValueError):
            pass  # can't compute the override cleanly — fall through to the base reject
        return False
    return True


def has_early_momentum_signal(r: "BarResult", vol_ratio_floor: float = 2.0) -> bool:
    """
    Real-data equivalent of leadership_prescreen()'s early-momentum
    override (see that function's docstring for the full rationale) — the
    same "fresh breakout/reversal whose medium-term RS/trend hasn't caught
    up yet" structural blind spot, but read off the real, already-computed
    BarResult fields instead of leadership_prescreen()'s cheap raw-df
    approximations (which only exist to decide whether to run
    build_indicators() at all, before any of these fields exist).

    [Fast-winner audit, 2026-09-01] Added because leadership_prescreen()'s
    override only ever protects the cheap PRE-screen stage from eliminating
    a fresh mover before build_indicators() runs — it is never consulted by
    classify_tier_v3()'s real, backtest-calibrated Leadership floor
    downstream. A stock can clear the prescreen (proceed to full CV1
    scoring) and still get Skip'd by classify_tier_v3() because
    _leadership()'s real score (RS composite, trend age, persistent
    strength, EMA20 slope — all medium-term reads) is genuinely low on
    day one of a real move. That's the mechanism behind fast winners like
    ATHERENERG/CYIENT (both +6%+ same-day) still showing Skip.

    DELIBERATELY NOT wired into _leadership()/classify_tier_v3()/
    compute_conviction_v3() directly — those are explicitly FROZEN (see
    the module banner above compute_conviction_v4() in
    conviction_score_v1.py: "nothing above this comment is touched").
    This function only PRODUCES the signal; utils.scanner_engine.score_stock()
    wires it into a SHADOW-only diagnostic column
    (Recommendation_EarlyMomentumShadow / _early_momentum_mismatch), not
    into the live Recommendation — same pattern as _prescreen_mismatch and
    CV4 shadow scoring. See that docstring's caution: "Validate the
    false-negative rate... before trusting this in a live scan" — this is
    the validation step, not a silent gating change.

    Fires when EITHER:
      - a REAL breakout is confirmed (fresh_base_breakout or
        compression_break — pivot/pattern-based, stronger evidence than
        leadership_prescreen()'s N-day rolling-high/low proxy, which only
        exists because build_indicators() hasn't run yet at that stage), OR
      - trend has already flipped up (trend_up) AND volume is expanding
        (vol_ratio >= vol_ratio_floor) AND relative strength is improving
        (rs_momentum > 0, i.e. r.rs_composite trending toward strength even
        if not there yet) — the real-data analogue of the prescreen's
        EMA9/21-cross + volume + RS-slope structural_bullish/bearish check.

    Returns bool. Long-only today (mirrors fresh_base_breakout's framing);
    revisit the trend_up branch if/when short setups are scored here.
    """
    if getattr(r, "fresh_base_breakout", False) or getattr(r, "compression_break", False):
        return True
    vol_ratio = float(getattr(r, "vol_ratio", 1.0) or 1.0)
    rs_momentum = float(getattr(r, "rs_momentum", 0.0) or 0.0)
    trend_up = bool(getattr(r, "trend_up", False))
    return trend_up and vol_ratio >= vol_ratio_floor and rs_momentum > 0


class _PerfArrays:
    """[PERF 2026-10-08] Per-symbol float64 numpy views used by compute_bar()
    in place of per-bar pandas .iloc slicing. Cached on the IndicatorArrays
    object (built once per symbol, not per bar). float64 on purpose: these
    must reproduce what the pandas Series paths returned bit-for-bit (the
    existing float32 *_arr caches are a different, already-shipped
    approximation and are not touched)."""
    __slots__ = ("c", "h", "l", "v", "atr", "vavg", "cci", "asmc",
                 "k", "d", "vwap", "lidx", "lab", "pprice")


def _perf_arrays(ia) -> "_PerfArrays":
    pa = getattr(ia, "_perf64", None)
    if pa is not None:
        return pa
    pa = _PerfArrays()
    f = lambda s: s.to_numpy(dtype=np.float64)
    pa.c, pa.h, pa.l, pa.v = f(ia.c), f(ia.h), f(ia.l), f(ia.v)
    pa.atr, pa.vavg, pa.cci, pa.asmc = f(ia.atr_s), f(ia.vol_avg), f(ia.cci_s), f(ia.atr_sma_comp)
    pa.k = pa.d = pa.vwap = None          # filled lazily (only if the bonus block runs)
    pa.lidx = pa.lab = pa.pprice = None
    try:
        ia._perf64 = pa
    except Exception:
        pass
    return pa


def _perf_stoch(ia, pa):
    if pa.k is None:
        from utils.stoch_convergence import precompute_stoch_inputs
        k, d, vw = precompute_stoch_inputs(ia.h, ia.l, ia.c, ia.v)
        pa.k, pa.d, pa.vwap = (x.to_numpy(dtype=np.float64) for x in (k, d, vw))
    return pa


def _perf_ll(ia, pa):
    """Fill the LL label arrays; returns False if no precomputed labels exist."""
    if pa.lidx is None:
        labels = getattr(ia, "swing_labels_full", None)
        if labels is None:
            return False
        pa.lab    = labels["label"].to_numpy()
        pa.pprice = labels["pivot_price"].to_numpy(dtype=np.float64)
        pa.lidx   = np.flatnonzero(labels["pivot_type"].to_numpy() == "L")
    return True


def _slice_max(arr, a: int, b: int) -> float:
    """float(Series.iloc[a:b].max()) on a float64 array (NaN-skipping; NaN if empty)."""
    seg = arr[a:b]
    return float(np.fmax.reduce(seg)) if seg.size else float("nan")


def _slice_min(arr, a: int, b: int) -> float:
    seg = arr[a:b]
    return float(np.fmin.reduce(seg)) if seg.size else float("nan")



def compute_bar(
    ia:             IndicatorArrays,
    i:              int,
    params:         ScoringParams,
    dispatch_state: dict | None = None,
) -> "BarResult | None":
    """
    Evaluate bar i of the pre-computed indicator arrays.

    Returns a BarResult, or None if the bar has insufficient data or NaNs.

    TIER ARCHITECTURE (v3):
    ─────────────────────────────────────────────────────────────────
    TIER 1 PRIME   — trend_up + in_golden_relaxed + recent_cci_recovery
                     + persistent_strength + trend_structure
                     + RS > t1_rs_min                     ← NEW
                     + (ADX > t1_adx_min OR EMA20 slope+) ← NEW
                     OR (norm_buy with score ≥ 75 + same RS/ADX gates)
                     Fib entries and CCI-cross alone do NOT qualify Tier 1.

    TIER 2         — Compression breakout gate (was already Tier 2)
                     + Fib entries (Fib+CCI, Fib base)   ← MOVED from T1
                     + CCI cross entry alone              ← MOVED from T1
                     + Harmonic / ABCD / Norm buys
    ─────────────────────────────────────────────────────────────────
    """
    # ── Resolve negative index (i=-1 means latest bar) ───────────
    n_bars = len(ia.c)
    if i < 0:
        i = n_bars + i   # e.g. -1 → last valid index

    c   = ia.c;   h = ia.h;   l = ia.l
    v   = ia.v;   o = ia.o

    # ── Scalar extractions ────────────────────────────────────────
    # ── P3: Use numpy arrays for fast scalar access ──────────────────
    # Falls back to .iloc if arrays not yet built (e.g. legacy call paths)
    def _get(arr, series, idx):
        return arr[idx] if arr is not None else float(series.iloc[idx])

    _pa  = _perf_arrays(ia)   # [PERF] float64 views, built once per symbol
    ca   = ia._c_arr;   ha  = ia._h_arr;   la  = ia._l_arr
    e20a = ia._e20_arr; e50a= ia._e50_arr; e200a=ia._e200_arr
    e9a  = ia._e9_arr;  e21a= ia._e21_arr
    atrl = ia._atr_arr; ccil= ia._cci_arr; vola = ia._vol_arr
    vavga= ia._vavg_arr; adxa= ia._adx_arr
    # PERF-6: previously-uncovered arrays (were falling back to .iloc)
    oa      = ia._o_arr;        rsia    = ia._rsi_arr
    asma20a = ia._atr_sma20_arr; asmaca = ia._atr_sma_comp_arr
    ctopa   = ia._cloud_top_arr; cbota  = ia._cloud_bottom_arr
    sqza    = ia._squeeze_arr

    cur_c    = ca[i]    if ca   is not None else float(c.iloc[i])
    cur_o    = oa[i]    if oa   is not None else float(ia.o.iloc[i])
    # [Architecture review C1 fix] this bar's actual traded range — see
    # BarResult.cur_low/cur_high docstring.
    cur_l_bar = la[i]   if la   is not None else float(l.iloc[i])
    cur_h_bar = ha[i]   if ha   is not None else float(h.iloc[i])
    cur_e20  = e20a[i]  if e20a is not None else float(ia.e20.iloc[i])
    cur_e50  = e50a[i]  if e50a is not None else float(ia.e50.iloc[i])
    cur_e200 = e200a[i] if e200a is not None else float(ia.e200.iloc[i])
    cur_e9   = e9a[i]   if e9a   is not None else float(ia.e9.iloc[i])
    cur_e21  = e21a[i]  if e21a  is not None else float(ia.e21.iloc[i])
    cur_r    = rsia[i]  if rsia  is not None else float(ia.rsi_s.iloc[i])
    cur_v    = vola[i]  if vola  is not None else float(v.iloc[i])
    cur_atr  = atrl[i]  if atrl  is not None else float(ia.atr_s.iloc[i])
    cur_cci  = ccil[i]  if ccil  is not None else float(ia.cci_s.iloc[i])
    cur_vavg = vavga[i] if vavga is not None else float(ia.vol_avg.iloc[i])
    _atr_sma20_v = asma20a[i] if asma20a is not None else float(ia.atr_sma20.iloc[i])
    cur_atr_sma20 = _atr_sma20_v if not np.isnan(_atr_sma20_v) else cur_atr
    cur_ct   = ctopa[i] if ctopa is not None else float(ia.cloud_top.iloc[i])
    cur_cb   = cbota[i] if cbota is not None else float(ia.cloud_bottom.iloc[i])

    # ADX (may be NaN early)
    _adx_raw = adxa[i] if adxa is not None else float(ia.adx_s.iloc[i])
    cur_adx  = 0.0 if np.isnan(_adx_raw) else _adx_raw

    # Guard NaNs on essential values
    if np.isnan(cur_c) or np.isnan(cur_e20) or np.isnan(cur_e200) or np.isnan(cur_cci):
        return None

    # Previous-bar values (numpy array access)
    prev_e50   = e50a[i-1]  if (e50a  is not None and i >= 1) else cur_e50
    prev_cci   = ccil[i-1]  if (ccil  is not None and i >= 1) else cur_cci
    prev_h     = ha[i-1]    if (ha    is not None and i >= 1) else cur_c
    prev_close = ca[i-1]    if (ca    is not None and i >= 1) else cur_c
    _has_prev_close = ca is not None and i >= 1   # False => %Chg is unknown, not 0

    # ── EMA20 SLOPE (5-bar, normalised) ───────────────────────────
    if i >= 5:
        e20_5ago    = e20a[i - 5] if e20a is not None else float(ia.e20.iloc[i - 5])
        ema20_slope = (cur_e20 - e20_5ago) / e20_5ago * 100 if e20_5ago > 0 else 0.0
    else:
        ema20_slope = 0.0

    # ── EMA9/21 FAST PAIR (EQ-specific timing read) ─────────────────
    # Deliberately separate from the EMA20/50 medium-term structure used
    # by Leadership/Conviction — see build_indicators()'s e9/e21 comment.
    ema9_bullish = cur_e9 > cur_e21
    price_above_ema9 = cur_c > cur_e9
    if i >= 2:
        e9_2ago  = e9a[i - 2]  if e9a  is not None else float(ia.e9.iloc[i - 2])
        e21_2ago = e21a[i - 2] if e21a is not None else float(ia.e21.iloc[i - 2])
        spread_now  = cur_e9 - cur_e21
        spread_2ago = e9_2ago - e21_2ago
        ema9_spread_accel = (
            (spread_now - spread_2ago) / cur_e21 * 100 if cur_e21 > 0 else 0.0
        )
    else:
        ema9_spread_accel = 0.0

    # ── EMA50 MEDIUM READ + ADX MOMENTUM (Conviction-specific directional-
    # trend read, see cv_directional_trend) — deliberately distinct from
    # Leadership's trend_up/ema_alignment/above_cloud structural gate and
    # from EQ's EMA9/21 fast pair (see BarResult field comments). ────────
    price_above_ema50 = cur_c > cur_e50
    if i >= 8:
        e50_8ago = e50a[i - 8] if e50a is not None else float(ia.e50.iloc[i - 8])
        ema50_slope_accel = (cur_e50 - e50_8ago) / e50_8ago * 100 if e50_8ago > 0 else 0.0
    else:
        ema50_slope_accel = 0.0
    if i >= 3:
        adx_3ago = adxa[i - 3] if adxa is not None else float(ia.adx_s.iloc[i - 3])
        adx_3ago = 0.0 if np.isnan(adx_3ago) else adx_3ago
        adx_rising = cur_adx > adx_3ago
    else:
        adx_rising = False

    # ── TREND ─────────────────────────────────────────────────────
    trend_up   = cur_c > cur_e200 and cur_e20 > cur_e50
    trend_down = cur_c < cur_e200 and cur_e20 < cur_e50

    # ── EMA ALIGNMENT (v2) ────────────────────────────────────────
    ema_alignment = cur_e20 > cur_e50 and cur_e50 > prev_e50

    # trend_phase is computed after momentum (below) — placeholder avoids forward-ref
    trend_phase: str = "NONE"

    # ── CLOUD ─────────────────────────────────────────────────────
    above_cloud  = cur_c > cur_ct
    below_cloud  = cur_c < cur_cb
    inside_cloud = cur_cb <= cur_c <= cur_ct
    allow_cloud  = above_cloud or inside_cloud

    # ── TREND STRUCTURE (v2) ──────────────────────────────────────
    trend_structure = ema_alignment and (allow_cloud if params.t1_cloud else True)

    # ── RELATIVE STRENGTH vs Nifty — Multi-Timeframe ─────────────
    # rs  = 5-bar (1-week) RS — fast signal, used for T1 gate
    # rs1 = 21-bar (1-month) RS — short-term leadership
    # rs3 = 63-bar (3-month) RS — medium-term (highest weight)
    # rs6 = 126-bar (6-month) RS — long-term trend strength
    # rs_composite = weighted score for ranking (not just gating)

    def _rs(bars, bench_arr=None, bench_series=None):
        if i < bars:
            return 0.0
        c_prev = ca[i - bars] if ca is not None else float(c.iloc[i - bars])
        n_arr  = bench_arr if bench_arr is not None else ia._nifty_arr
        n_ser  = bench_series if bench_series is not None else ia.nifty_aligned
        n_now  = n_arr[i]   if n_arr is not None else float(n_ser.iloc[i])
        n_prev = n_arr[i - bars] if n_arr is not None else float(n_ser.iloc[i - bars])
        if c_prev <= 0 or n_prev <= 0 or n_now <= 0 or np.isnan(n_now) or np.isnan(n_prev):
            return 0.0
        return (cur_c / c_prev - 1) - (n_now / n_prev - 1)

    rs  = _rs(5)     # 1-week
    rs1 = _rs(21)    # 1-month
    rs3 = _rs(63)    # 3-month
    rs6 = _rs(126)   # 6-month

    # Composite RS: weight 3m most, then 6m, then 1m, then 1w
    rs_composite = rs1 * 0.15 + rs3 * 0.50 + rs6 * 0.25 + rs * 0.10

    # ── RS vs Sector — Leadership redesign ────────────────────────
    # Same multi-TF weighting as rs_composite, but against the sector
    # benchmark instead of Nifty. Only populated when a sector benchmark
    # was wired into build_indicators() (ia._sector_arr / ia.sector_aligned
    # not None) — otherwise stays 0.0 / unavailable, same "flat neutral
    # credit" convention pillar_engine already uses for sector leadership.
    rs_sector_available = ia.sector_aligned is not None
    if rs_sector_available:
        rs1_sec = _rs(21,  bench_arr=ia._sector_arr, bench_series=ia.sector_aligned)
        rs3_sec = _rs(63,  bench_arr=ia._sector_arr, bench_series=ia.sector_aligned)
        rs6_sec = _rs(126, bench_arr=ia._sector_arr, bench_series=ia.sector_aligned)
        rs_w_sec = _rs(5,  bench_arr=ia._sector_arr, bench_series=ia.sector_aligned)
        rs_vs_sector = rs1_sec * 0.15 + rs3_sec * 0.50 + rs6_sec * 0.25 + rs_w_sec * 0.10
    else:
        rs_vs_sector = 0.0

    # ── Weekly sector strength (Leadership Market/Sector component) ─────
    sector_weekly_available = False
    sector_weekly_rr = sector_weekly_rm = 100.0
    sector_weekly_strength = 50.0
    if ia._sector_w_rr is not None and i < len(ia._sector_w_rr):
        _rr, _rm = float(ia._sector_w_rr[i]), float(ia._sector_w_rm[i])
        if np.isfinite(_rr) and np.isfinite(_rm):
            from utils.sector_weekly import strength_from_rrg
            sector_weekly_available = True
            sector_weekly_rr, sector_weekly_rm = _rr, _rm
            sector_weekly_strength = strength_from_rrg(_rr, _rm)

    # ── 3-point daily direction of the sector's strength (Leadership Market/Sector shift) ──
    sector_dir_available = False
    sector_dir, sector_dir_net = 0, 0.0
    if ia._sector_dir is not None and i < len(ia._sector_dir) and bool(ia._sector_dir_ok[i]):
        sector_dir_available = True
        sector_dir, sector_dir_net = int(ia._sector_dir[i]), float(ia._sector_dir_net[i])

    # ── RS Consistency — Leadership redesign ───────────────────────
    # How directionally aligned rs1/rs3/rs6 (vs Nifty) are with each other.
    # 1.0 = all three positive (or all three negative) and pulling the same
    # way; 0.0 = mixed signs across timeframes (noisy / inconsistent RS).
    _rs_signs = [np.sign(rs1), np.sign(rs3), np.sign(rs6)]
    _rs_nonzero = [s for s in _rs_signs if s != 0]
    if len(_rs_nonzero) == 0:
        rs_consistency = 0.0
    else:
        _agree = max(_rs_nonzero.count(1), _rs_nonzero.count(-1))
        rs_consistency = _agree / len(_rs_nonzero)

    # ── RS Momentum / Acceleration — Leadership redesign ───────────
    # Is composite RS (vs Nifty) improving? Compares current rs_composite
    # to its value ~10 bars ago (2-week lookback) using the same _rs()
    # timeframes recomputed as-of bar i-10, so no lookahead.
    _rs_mom_lb = 10
    if i >= _rs_mom_lb + 126:
        def _rs_asof(bars, asof):
            c_prev = ca[asof - bars] if ca is not None else float(c.iloc[asof - bars])
            c_now  = ca[asof]        if ca is not None else float(c.iloc[asof])
            n_arr  = ia._nifty_arr
            n_ser  = ia.nifty_aligned
            n_now  = n_arr[asof]        if n_arr is not None else float(n_ser.iloc[asof])
            n_prev = n_arr[asof - bars] if n_arr is not None else float(n_ser.iloc[asof - bars])
            if c_prev <= 0 or n_prev <= 0 or n_now <= 0 or np.isnan(n_now) or np.isnan(n_prev):
                return 0.0
            return (c_now / c_prev - 1) - (n_now / n_prev - 1)

        _asof = i - _rs_mom_lb
        _rs_composite_prior = (
            _rs_asof(21, _asof) * 0.15 + _rs_asof(63, _asof) * 0.50
            + _rs_asof(126, _asof) * 0.25 + _rs_asof(5, _asof) * 0.10
        )
        rs_momentum = rs_composite - _rs_composite_prior
    else:
        rs_momentum = 0.0

    # RS filter for Tier-1: use 1-week RS as fast gate (original behaviour)
    rs_positive = rs > params.t1_rs_min

    # Top-decile RS flag: composite RS is exceptional (used for score bonus + labels)
    # Thresholds calibrated for NSE (Nifty 500 universe, daily):
    #   Top 10% ≈ rs3 > 8% excess return (3-month)
    rs_top_decile = rs3 > 0.08 or rs_composite > 0.06

    # Strength gate (ADX OR EMA slope) for Tier-1
    if params.t1_use_adx:
        strength_ok = cur_adx > params.t1_adx_min
    else:
        strength_ok = ema20_slope > 0

    # ── FIBONACCI ─────────────────────────────────────────────────
    ap   = params.atr_prox
    lb3  = params.pvt_lb * 3
    win_s = max(0, i - lb3)
    # PERF: use numpy arrays for swing range (avoids pandas slice overhead in bar loop)
    sw_hi = float(np.max(ha[win_s:i + 1])) if ha is not None else float(h.iloc[win_s:i + 1].max())
    sw_lo = float(np.min(la[win_s:i + 1])) if la is not None else float(l.iloc[win_s:i + 1].min())
    rng   = sw_hi - sw_lo

    fib382 = sw_hi - rng * (params.t1_fib_hi / 100.0)
    fib500 = sw_hi - rng * 0.500
    fib618 = sw_hi - rng * (params.t1_fib_lo / 100.0)
    fib786 = sw_hi - rng * 0.214   # 78.6% retracement (1 - 0.786); shallow zone near swing high
    fib_ext127 = sw_hi + rng * 0.272
    fib_ext161 = sw_hi + rng * 0.618

    in_golden = (
        cur_c >= fib618 - cur_atr * ap and
        cur_c <= fib500 + cur_atr * ap
    )
    in_golden_relaxed = (
        cur_c >= fib618 - cur_atr * ap and
        cur_c <= fib382 + cur_atr * ap
    )
    above_fib786 = cur_c > fib786   # price has recovered past 78.6% — shallow pullback / continuation zone
    near_ext127 = abs(cur_c - fib_ext127) < cur_atr * ap
    near_ext161 = abs(cur_c - fib_ext161) < cur_atr * ap

    # ── Short-window (1x pvt_lb) golden pocket — same swing-range/Fib math
    # as above, but over the SAME shorter window pivot_high_dist already
    # uses (a few lines below), not the 3x-lb3 swing range in_golden reads.
    # "Is price in the recent micro-pullback pocket" vs CV_SetupPattern's
    # "is price in the broader multi-swing pullback pocket" — a genuinely
    # different structural read, not a relabeling of the same one. ──────
    win_s1 = max(0, i - params.pvt_lb)
    sw_hi1 = float(np.max(ha[win_s1:i + 1])) if ha is not None else float(h.iloc[win_s1:i + 1].max())
    sw_lo1 = float(np.min(la[win_s1:i + 1])) if la is not None else float(l.iloc[win_s1:i + 1].min())
    rng1   = sw_hi1 - sw_lo1

    fib382_1 = sw_hi1 - rng1 * (params.t1_fib_hi / 100.0)
    fib500_1 = sw_hi1 - rng1 * 0.500
    fib618_1 = sw_hi1 - rng1 * (params.t1_fib_lo / 100.0)

    in_golden_near = (
        cur_c >= fib618_1 - cur_atr * ap and
        cur_c <= fib500_1 + cur_atr * ap
    )
    in_golden_relaxed_near = (
        cur_c >= fib618_1 - cur_atr * ap and
        cur_c <= fib382_1 + cur_atr * ap
    )

    # ── CCI SIGNALS ────────────────────────────────────────────────
    cci_cross_up_os = prev_cci <= params.cci_os and cur_cci > params.cci_os
    cci_cross_dn_ob = prev_cci >= params.cci_ob and cur_cci < params.cci_ob
    cci_extended    = cur_cci > params.cci_ob * 2
    in_golden_cci   = in_golden and cur_cci <= params.cci_os

    # CCI Rising: momentum build BEFORE the cross
    # Catches emerging momentum that hasn't crossed yet — earlier entry.
    # Three conditions: currently below -50 (oversold zone), rising for 2+ bars,
    # and the 5-bar slope is positive (not just a 1-bar bounce).
    _cci_5ago = (ccil[i-5] if (ccil is not None and i >= 5)
                 else float(ia.cci_s.iloc[i-5]) if i >= 5 else cur_cci)
    _cci_2ago = (ccil[i-2] if (ccil is not None and i >= 2)
                 else float(ia.cci_s.iloc[i-2]) if i >= 2 else cur_cci)
    cci_rising = (
        cur_cci < -50 and           # in oversold territory (not yet crossed)
        cur_cci > prev_cci and      # rising on current bar
        cur_cci > _cci_2ago and     # sustained 2-bar rise
        cur_cci > _cci_5ago         # 5-bar slope positive (trend, not noise)
    )

    # CCI recovery — cross above OS within t1_cci_window bars (fresh signal only).
    # NOTE: kept as a true parameter — callers set this via ScoringParams; default is 2.
    _cci_win = params.t1_cci_window
    _recovery_window = range(max(1, i - _cci_win + 1), i + 1)
    _cci64 = _pa.cci
    recent_cci_recovery = any(
        float(_cci64[j - 1]) <= params.cci_os and
        float(_cci64[j])     >  params.cci_os
        for j in _recovery_window
    )

    # ── Volume: point-in-time vol_ratio at an arbitrary bar j, reusing the
    # same vol/vol_avg arrays already resolved for cur_v/cur_vavg above. ──
    def _vol_ratio_at(j: int) -> float:
        vj    = vola[j]  if vola  is not None else float(v.iloc[j])
        vavgj = vavga[j] if vavga is not None else float(ia.vol_avg.iloc[j])
        return (vj / vavgj) if vavgj > 0 else 0.0

    # Leadership's "is participation persisting" read — mean vol_ratio over
    # the trailing 5 bars (not just today's snapshot).
    _persist_window = range(max(0, i - 4), i + 1)
    vol_ratio_5d_avg = sum(_vol_ratio_at(j) for j in _persist_window) / len(_persist_window)

    # Entry Quality's "did the actual trigger have participation" read — max
    # vol_ratio over the SAME window recent_cci_recovery scans, so this
    # collapses to today's vol_ratio when the trigger fired today
    # (cci_momentum_break) and only looks back when the trigger is the
    # short-lookback recovery case.
    vol_ratio_trigger_max = max(_vol_ratio_at(j) for j in _recovery_window)


    # CCI momentum expansion (Tier 2)
    cci_momentum_break = cur_cci > params.cci_ob and cur_cci > prev_cci

    # ── COMPRESSION BREAKOUT (Tier 2) ─────────────────────────────
    comp  = params.t2_comp_bars
    ratio = params.t2_atr_ratio
    _asmac_prev = (asmaca[i - 1] if asmaca is not None
                   else float(ia.atr_sma_comp.iloc[i - 1])) if i >= 1 else np.nan
    _atr_prev = atrl[i - 1] if (atrl is not None and i >= 1) else (float(ia.atr_s.iloc[i - 1]) if i >= 1 else 0.0)
    if i >= 1 and not np.isnan(_asmac_prev) and _asmac_prev > 0:
        prev_atr_compressed = _atr_prev < _asmac_prev * ratio
    else:
        prev_atr_compressed = False

    comp_start       = max(0, i - comp)
    compression_high = _slice_max(_pa.h, comp_start, i)
    compression_break = prev_atr_compressed and cur_c > compression_high

    # ── SQUEEZE ────────────────────────────────────────────────────
    squeeze_on      = bool(sqza[i]) if sqza is not None else bool(ia.squeeze_series.iloc[i])
    prev_squeeze_on = (bool(sqza[i - 1]) if sqza is not None else bool(ia.squeeze_series.iloc[i - 1])) if i >= 1 else squeeze_on
    squeeze_release = prev_squeeze_on and not squeeze_on

    # ── MOMENTUM ──────────────────────────────────────────────────
    # PERF-6/BUG: ca (numpy close array) was already loaded above but these
    # three lookbacks were still using c.iloc[i-N], the slow pandas path.
    mom1 = (cur_c / ca[i - 21]  - 1) * 100 if (i >= 21  and ca is not None) else ((cur_c / float(c.iloc[i - 21])  - 1) * 100 if i >= 21  else 0.0)
    mom3 = (cur_c / ca[i - 63]  - 1) * 100 if (i >= 63  and ca is not None) else ((cur_c / float(c.iloc[i - 63])  - 1) * 100 if i >= 63  else 0.0)
    mom6 = (cur_c / ca[i - 126] - 1) * 100 if (i >= 126 and ca is not None) else ((cur_c / float(c.iloc[i - 126]) - 1) * 100 if i >= 126 else 0.0)

    # Persistent strength (v2 Tier 1 gate)
    persistent_strength = mom3 > params.t1_mom3 and mom6 > params.t1_mom6

    # ── TREND PHASE ───────────────────────────────────────────────
    # EMERGING   — uptrend begun but EMA20 not yet above EMA50, or early cross
    # ESTABLISHED — full EMA stack (EMA20 > EMA50 > EMA200), momentum < 40%
    # EXTENDED   — full stack AND mom6 > 40% (parabolic / crowded long)
    # NONE       — no uptrend
    if trend_up:
        if mom6 > 40:
            trend_phase = "EXTENDED"
        elif cur_e20 > cur_e50 and cur_e50 > cur_e200:
            trend_phase = "ESTABLISHED"
        else:
            trend_phase = "EMERGING"
    else:
        trend_phase = "NONE"

    # ── TREND AGE / FRESHNESS ──────────────────────────────────────────────
    # trend_age_bars: how many consecutive bars EMA20 has been above EMA50.
    # We scan backwards from bar i through the precomputed e20/e50 numpy
    # arrays. Stop at the first bar where EMA20 <= EMA50 (the cross happened
    # one bar later). Cap scan at 252 bars (1 trading year) for speed.
    #
    # trend_freshness (0-100):
    #   Fresh cross  (1-10 bars)  : 90-100  — brand-new, momentum just started
    #   Young trend  (11-30 bars) : 70-89   — established but not crowded
    #   Mature trend (31-63 bars) : 50-69   — solid but watch for exhaustion
    #   Aged trend   (64-126 bars): 25-49   — late-stage, risk of reversal
    #   Extended     (>126 bars)  : 0-24    — crowded, mean-reversion risk
    _max_age_scan = min(252, i)
    trend_age_bars = 0
    if trend_up and e20a is not None and e50a is not None:
        for _ak in range(0, _max_age_scan):
            _j = i - _ak
            if _j < 1:
                trend_age_bars = _ak
                break
            if e20a[_j] > e50a[_j]:
                trend_age_bars = _ak + 1
            else:
                break
        else:
            trend_age_bars = _max_age_scan   # still above 252 bars back
    elif trend_up:   # fallback: use pandas (shouldn't happen with built arrays)
        for _ak in range(0, _max_age_scan):
            _j = i - _ak
            if _j < 1: break
            if float(ia.e20.iloc[_j]) > float(ia.e50.iloc[_j]):
                trend_age_bars = _ak + 1
            else:
                break

    # Map age → freshness score (non-linear decay, capped at 100)
    if not trend_up or trend_age_bars == 0:
        trend_freshness = 0
    elif trend_age_bars <= 10:
        trend_freshness = 100 - (trend_age_bars - 1) * 1   # 100 → 91
    elif trend_age_bars <= 30:
        trend_freshness = 90 - (trend_age_bars - 10) * 1   # 90 → 71
    elif trend_age_bars <= 63:
        trend_freshness = 70 - (trend_age_bars - 30) * (20 / 33)  # 70 → 50
    elif trend_age_bars <= 126:
        trend_freshness = 50 - (trend_age_bars - 63) * (25 / 63)  # 50 → 25
    else:
        trend_freshness = max(0, 25 - (trend_age_bars - 126) // 10)
    trend_freshness = int(round(trend_freshness))

    # ── REAL MEASUREMENTS (Entry Quality / Extension inputs) ────────────
    # % distance of current close from EMA20 and EMA50
    ema20_pct_dist = ((cur_c - cur_e20) / cur_e20 * 100) if cur_e20 > 0 else 0.0
    ema50_pct_dist = ((cur_c - cur_e50) / cur_e50 * 100) if cur_e50 > 0 else 0.0

    # Last pivot high within pvt_lb lookback — price above pivot = extended past breakout
    _pvt_lb_half = max(5, params.pvt_lb)
    _ph_slice = ha[max(0, i - _pvt_lb_half):i] if ha is not None else None
    if _ph_slice is not None and len(_ph_slice) > 0:
        _last_pivot_hi = float(np.max(_ph_slice))
    else:
        _last_pivot_hi = float(h.iloc[max(0, i - _pvt_lb_half):i].max()) if i > 0 else cur_c
    pivot_high_dist = ((cur_c - _last_pivot_hi) / _last_pivot_hi * 100) if _last_pivot_hi > 0 else 0.0

    # ══════════════════════════════════════════════════════════════
    #  SETUP-AGE DETECTION  (feature-flagged: legacy vs signal_dispatch)
    # ══════════════════════════════════════════════════════════════
    #
    # Two modes controlled by params.setup_age_mode:
    #
    # "legacy" (default, production)
    # ───────────────────────────────
    # Scans backwards from bar i up to 60 bars to find the EARLIEST bar
    # where the any_buy proxy was continuously active.  bars_since_setup
    # is the distance back to that earliest bar.
    #
    # "signal_dispatch" (v2 — family-aware, proxy-free)
    # ──────────────────────────────────────────────────
    # Forward-pass stateful mode.  The caller passes a mutable dict
    # (dispatch_state) into every compute_bar() call for the same symbol.
    #
    # State carried between bars:
    #   "dispatch_bar"    : bar index when current signal family first fired
    #   "active_family"   : buy-type family string of the active signal
    #   "active_buy_type" : exact buy_type string of the active signal
    #
    # Two-phase execution:
    #   PHASE 1 (here, before any_buy is computed):
    #     Read the prior state to determine _setup_bar for this bar.
    #     any_buy / buy_type are NOT yet available — we use only
    #     the committed state from the previous bar's write-back.
    #
    #   PHASE 2 (after buy_type is assigned, ~line 1411):
    #     Write new state using the actual any_buy + buy_type computed
    #     for bar i.  Reset rules (family-aware):
    #
    #       any_buy = False          → expire: clear active family
    #       any_buy = True, same family as prior bar  → continue: age++
    #       any_buy = True, different family          → reset: dispatch_bar = i
    #
    # Buy-type family mapping:
    #   FIB         → Fib, Fib+CCI
    #   CCI         → CCI
    #   NORM        → Norm
    #   PATTERN     → Harm, ABCD
    #   COMPRESSION → CmpBrk
    #
    # A Fib→Fib continuation is one signal aging.
    # A Fib→CCI or Fib→Norm transition is a new signal dispatch.
    # ══════════════════════════════════════════════════════════════

    # ── BUY-TYPE → FAMILY mapping (used by both phases) ──────────
    _FAMILY_MAP: dict[str, str] = {
        "Fib":     "FIB",
        "Fib+CCI": "FIB",
        "CCI":     "CCI",
        "CCIRise": "CCI",
        "Norm":    "NORM",
        "Harm":    "PATTERN",
        "ABCD":    "PATTERN",
        "CmpBrk":  "COMPRESSION",
    }

    # ── Proxy used exclusively by legacy mode backward scan ───────
    # signal_dispatch mode does NOT call this function.
    def _buy_proxy_at(j: int) -> bool:
        """True if bar j satisfies the any_buy proxy condition (legacy only)."""
        if j < 5:
            return False
        _sc    = ca[j]    if ca    is not None else float(ia.c.iloc[j])
        _se20  = e20a[j]  if e20a  is not None else float(ia.e20.iloc[j])
        _se50  = e50a[j]  if e50a  is not None else float(ia.e50.iloc[j])
        _se200 = e200a[j] if e200a is not None else float(ia.e200.iloc[j])
        _scci  = ccil[j]  if ccil  is not None else float(ia.cci_s.iloc[j])
        if np.isnan(_sc) or np.isnan(_se20) or np.isnan(_se200):
            return False
        _sw_hi = float(np.max(ha[max(0, j - params.pvt_lb):j + 1])) if ha is not None else _sc
        _sw_lo = float(np.min(la[max(0, j - params.pvt_lb):j + 1])) if la is not None else _sc
        _rng   = _sw_hi - _sw_lo
        _f618  = _sw_hi - _rng * (params.t1_fib_lo / 100.0) if _rng > 0 else _sc
        _f382  = _sw_hi - _rng * (params.t1_fib_hi / 100.0) if _rng > 0 else _sc
        _in_gr = (_sc >= _f618 and _sc <= _f382)
        _atr_j     = atrl[j] if atrl is not None else float(ia.atr_s.iloc[j])
        _atr_sma_j = float(_pa.asmc[j])
        _atr_sma_j = _atr_j if np.isnan(_atr_sma_j) else _atr_sma_j
        _comp  = (_atr_j < _atr_sma_j * params.t2_atr_ratio) if _atr_sma_j > 0 else False
        _tr    = _sc > _se200 and _se20 > _se50
        # Proxy for golden-zone or compression only — avoids the degenerate
        # _norm = trend_up AND price > EMA20 expansion that plagued v1.
        return _tr and (_in_gr or _comp)

    # ── MODE BRANCH ───────────────────────────────────────────────
    if params.setup_age_mode == "signal_dispatch":
        # ── SIGNAL_DISPATCH MODE — PHASE 1 (read prior state) ────
        #
        # We cannot evaluate any_buy yet (it requires norm_score, buy flags,
        # etc. computed later).  Instead we read the dispatch_bar that was
        # committed by the PREVIOUS bar's Phase 2 write-back.
        #
        # If dispatch_state is None (one-shot scanner call with no state
        # persistence) we fall back to legacy behaviour so the scanner page
        # remains correct.  The backtest always supplies a state dict.
        if dispatch_state is None:
            # Graceful fallback: legacy backward scan for this bar only.
            _setup_bar = i
            _scan_limit = min(60, i)
            for _sb in range(1, _scan_limit + 1):
                _sj = i - _sb
                if not _buy_proxy_at(_sj):
                    break
                _setup_bar = _sj
        else:
            # Read the dispatch_bar committed by the prior bar.
            # If no prior bar has fired yet, treat this bar as dispatch=i
            # (age = 0).  Phase 2 will overwrite if any_buy fires.
            _prior_active = dispatch_state.get("active_family", None) is not None
            if _prior_active:
                _setup_bar = dispatch_state.get("dispatch_bar", i)
            else:
                _setup_bar = i  # no active signal — age = 0 until Phase 2 decides

    else:
        # ── LEGACY MODE (default, production) ────────────────────
        # Scans backwards from bar i to find earliest continuous any_buy run.
        _setup_bar = i
        _scan_limit = min(60, i)
        for _sb in range(1, _scan_limit + 1):
            _sj = i - _sb
            if not _buy_proxy_at(_sj):
                break
            _setup_bar = _sj   # extend window further back

    # [FIX v9.1] _setup_bar defaults to i (current bar) whenever Phase 1 finds
    # no genuine prior-setup match — this is indistinguishable from a setup
    # that genuinely just fired (also bars_since_setup=0) unless we record
    # the match explicitly here. Resolved into _has_active_setup below, once
    # any_buy / dispatch phase-2 are known.
    _setup_bar_matched  = (_setup_bar < i)
    bars_since_setup    = i - _setup_bar
    setup_trigger_close = ca[_setup_bar] if (ca is not None and _setup_bar >= 0) else cur_c
    price_move_since_setup = ((cur_c - setup_trigger_close) / setup_trigger_close * 100
                               if setup_trigger_close > 0 else 0.0)

    # ── ATR-NORMALISED EXTENSION (v9) ─────────────────────────────
    # Capture the ATR at the setup trigger bar — this is the volatility
    # context at the moment the signal first fired, not the current ATR.
    # Using setup-bar ATR avoids distortion from post-breakout ATR expansion.
    _atr_at_setup = (atrl[_setup_bar] if (atrl is not None and _setup_bar >= 0)
                     else float(ia.atr_s.iloc[_setup_bar]) if _setup_bar >= 0
                     else cur_atr)
    if np.isnan(_atr_at_setup) or _atr_at_setup <= 0:
        _atr_at_setup = cur_atr   # fallback: current ATR if setup bar has no valid ATR

    # extension_atr: how many ATRs price has moved since the setup triggered.
    # Formula: (price_move_pct / 100 * trigger_close) / atr_at_setup
    #          = raw price move in points / ATR at setup bar
    # This is dimensionless — 1.0 means price moved exactly 1 ATR from trigger.
    _raw_move_pts = (cur_c - setup_trigger_close) if setup_trigger_close > 0 else 0.0
    _extension_atr = (_raw_move_pts / _atr_at_setup) if _atr_at_setup > 0 else 0.0

    # Thresholds (empirically chosen to reflect NSE daily volatility):
    #   < 0.5 ATR  → Actionable  (price barely moved; full reward still available)
    #   0.5 – 2.0  → Late        (meaningful move; reduced reward/risk profile)
    #   > 2.0 ATR  → Extended    (overextended; high SL risk, chasing territory)
    if _extension_atr < 0.5:
        _atr_band = "Actionable"
        _extension_score_atr = 0
    elif _extension_atr < 2.0:
        _atr_band = "Late"
        _extension_score_atr = 1
    else:
        _atr_band = "Extended"
        _extension_score_atr = 2

    strong_htf   = mom1 > 5 and mom3 > 10 and mom6 > 15
    trend_strong = cur_c > cur_e20 and cur_e20 > cur_e50
    qualified    = strong_htf and trend_strong

    # ── PIVOTS / HARMONICS / ABCD ─────────────────────────────────
    # P2: Gate behind structure pre-check — harmonic patterns are only
    # meaningful when price is near a Fib zone AND in an uptrend.
    # Skip entirely if: not uptrend, or outside Fib zone, or too early in series.
    # This avoids the pivot scan (~40% of compute_bar time) on most bars.
    _may_need_pivots = (
        trend_up and
        (in_golden_relaxed or in_golden) and   # must be near structure
        i >= params.pvt_lb * 2                 # enough history for pivots
    )
    if _may_need_pivots:
        _, _, harm_bull, harm_bear, abcd_bull, abcd_bear = _get_pivots(ia, i, params.pvt_lb, params.pattern_pivot_window_mult)
    else:
        harm_bull = harm_bear = abcd_bull = abcd_bear = False

    # ── FRESH BASE DETECTION ──────────────────────────────────────
    # A "fresh base" is a stock that has consolidated for >= 4 weeks
    # before a breakout — low ATR relative to its 20-bar average,
    # then an expansion. Catches Stage-1/Stage-2 breakouts and long bases.
    #
    # Conditions (all using precomputed arrays):
    #   1. Price at or above the lookback high (breaking out, not retracing)
    #   2. Current ATR > 1.15x the base ATR (expansion after compression)
    #   3. Volume above average (institutional participation)
    #   4. Base lasted >= 4 bars where ATR was compressed

    # PERF-7: missed by the PERF-6 audit — a second per-bar scan further
    # down compute_bar(), invisible to a flat-.iloc[i] grep because it's a
    # slice+.max() plus a nested loop. ha/asmaca/atrl are the same numpy
    # shadows already loaded above in this function.
    _lb_base  = min(params.pvt_lb * 2, i)           # lookback for base scan
    if ha is not None and i > 0:
        _base_hi = float(ha[max(0, i - _lb_base):i].max())
    else:
        _base_hi = float(ia.h.iloc[max(0, i - _lb_base):i].max()) if i > 0 else cur_c
    _atr_base_raw = asmaca[i] if asmaca is not None else float(ia.atr_sma_comp.iloc[i])
    _atr_base = _atr_base_raw if not np.isnan(_atr_base_raw) else cur_atr

    # Count compressed bars in lookback window
    _compressed_bars = 0
    _comp_ratio = params.t2_atr_ratio
    for _bk in range(1, min(_lb_base, 20)):
        _atr_k     = atrl[i - _bk]   if atrl   is not None else float(ia.atr_s.iloc[i - _bk])
        _atr_sma_k = asmaca[i - _bk] if asmaca is not None else float(ia.atr_sma_comp.iloc[i - _bk])
        if not np.isnan(_atr_sma_k) and _atr_sma_k > 0 and _atr_k < _atr_sma_k * _comp_ratio:
            _compressed_bars += 1

    fresh_base_breakout = (
        cur_c >= _base_hi * 0.995 and           # at or breaking above base high
        cur_atr > _atr_base * 1.15 and          # ATR expanding (energy returning)
        cur_v > cur_vavg * 1.3 and              # volume above average
        _compressed_bars >= 4                    # was compressed for >= 4 bars
    )

    # ── BREAKOUT STRENGTH GATE ────────────────────────────────────────────
    # For fresh base breakouts, ADX lags 3-5 bars. Confirm via volume surge
    # (scan back up to 10 bars for a recent EMA20/EMA50 cross as alternative).
    # FIX: replaced undefined _ema_cross_bar with an explicit scan.
    _ema_cross_recent = False
    if trend_up:
        _lookback_cross = min(10, i)
        for _ck in range(1, _lookback_cross + 1):
            _e20_k   = e20a[i - _ck] if e20a is not None else float(ia.e20.iloc[i - _ck])
            _e50_k   = e50a[i - _ck] if e50a is not None else float(ia.e50.iloc[i - _ck])
            _e20_k1  = e20a[i - _ck - 1] if (e20a is not None and i - _ck - 1 >= 0) else _e20_k
            _e50_k1  = e50a[i - _ck - 1] if (e50a is not None and i - _ck - 1 >= 0) else _e50_k
            if _e20_k > _e50_k and _e20_k1 <= _e50_k1:   # cross detected
                _ema_cross_recent = True
                break

    # Relaxed strength for breakouts: volume surge OR recent EMA cross
    strength_ok_breakout = (
        cur_v > cur_vavg * 1.5 or      # volume surge confirms breakout
        _ema_cross_recent              # fresh EMA20/50 cross in last 10 bars
    )

    # ── RAW SCORE ─────────────────────────────────────────────────
    score = 0.0

    score += 25 if trend_up else 0
    score += 30 if cur_e20 > cur_e50 else (20 if cur_e20 > cur_e50 * 0.995 else 0)
    score += (25 if cur_r > 60 else 20 if cur_r > 55 else 15 if cur_r > 50 else 5 if cur_r > 45 else 0)
    score += (30 if cur_v > cur_vavg * 2.0 else 20 if cur_v > cur_vavg * 1.5 else 10 if cur_v > cur_vavg * 1.2 else 0)

    # Breakout bonus REMOVED: rewards chasing, and SL is not structure-adjusted
    # for breakout entries. A stock at 10-bar high is already extended.
    # Keep only a small proximity bonus for stocks near but not AT highs.
    hh = _slice_max(_pa.c, max(0, i - 10), i) if i >= 1 else cur_c
    score += (5 if cur_c > hh * 0.98 and cur_c < hh * 1.01 else 0)  # near high, not breakout
    # Removed: score += 10 if cur_c > close[i-2]*1.01 (2-bar momentum — too noisy)

    # RS score: composite multi-TF RS only — rs_top_decile removed (p=0.644, zero edge).
    # Breakpoints tightened to match empirical sweet-spot (rs_composite 0.05–0.15 = best zone).
    # Strong RS (>0.15) earns full 30pts; weak RS (0–0.05) earns only 5pts; negative penalised.
    # [WEIGHT CHANGE v8.1] Max RS contribution reduced 40→30; low-RS bonus compressed.
    score += (
        30 if rs_composite > 0.15 else
        25 if rs_composite > 0.10 else
        20 if rs_composite > 0.05 else
        5  if rs_composite > 0.00 else
        -10 if rs_composite < -0.03 else 0
    )
    # Fresh base breakout bonus — stage-2 entries earn extra points
    score += 15 if fresh_base_breakout else 0

    # Trend Age bonus — direct gate on trend_age_bars replacing freshness proxy.
    # [WEIGHT CHANGE v8.1] Empirical sweet-spot is 21–50 bars (Exp +1.41%, p=0.0003).
    # Bands:
    #   1–5 bars   :  -5  — too early; no momentum confirmation yet (PF 0.81)
    #   6–20 bars  :  +5  — young trend, acceptable (PF 1.14)
    #   21–50 bars : +20  — sweet spot; peak edge (PF 1.45, WR 51%)
    #   51–100 bars:   0  — aged, edge fades (PF 0.81)
    #   >100 bars  : -10  — crowded/extended, mean-reversion risk (PF 0.72)
    # trend_age_bars == 0 (no trend) — no change
    if   trend_age_bars == 0:       score +=  0
    elif trend_age_bars <= 5:       score -=  5   # too early
    elif trend_age_bars <= 20:      score +=  5   # young
    elif trend_age_bars <= 50:      score += 20   # sweet spot
    elif trend_age_bars <= 100:     score +=  0   # aged — neutral
    else:                           score -= 10   # extended
    score += 15 if in_golden    else 0
    score += -20 if near_ext127 else (-30 if near_ext161 else 0)
    score += (20 if mom3 > 20 and mom6 > 20 else 10 if mom3 > 10 and mom6 > 10 else 5  if mom3 > 5 and mom6 > 5 else 0)

    # ADX strength bonus — [WEIGHT CHANGE v8.1]
    # ADX >= 40: raised 15->20 (PF 1.41, WR 51.6%). ADX 25-30: 5pts only (PF 0.91 dead zone).
    score += (20 if cur_adx >= 40 else
              12 if cur_adx >  30 else
               5 if cur_adx >  25 else 0)
    score += 10 if ema20_slope > 0.3 else (5 if ema20_slope > 0 else 0)

    # CCI state bonus — [WEIGHT CHANGE v8.1]
    # Sweet-spot is CCI 50-150 (PF 1.17). Raised OS bonus (pullback entry) +15.
    # CCI < 0 is a mild negative (PF 0.87); extended stays penalised at -15.
    score += 20 if cur_cci < params.cci_os else 8 if cur_cci < 0 else -15 if cci_extended else 0

    # Harmonic/ABCD: halved weight — unvalidated edge, pullback-only
    # Keep signal value but reduce score inflation
    score += 10 if harm_bull else 0
    score += 8  if abcd_bull else 0
    score += -15 if below_cloud else 0

    # Squeeze boost
    if params.t1_squeeze_boost:
        score += params.t1_squeeze_pts if squeeze_release else \
                 (params.t1_no_squeeze_pts if not squeeze_on else 0)

    # CCI rising bonus (early momentum building before cross)
    score += 8 if cci_rising else 0

    # Trend phase modifier
    # ESTABLISHED = no adjustment  |  EMERGING = 10% haircut  |  EXTENDED = 30% penalty
    _score_pre_phase = score          # [audit fix] kept so the audit dict can report the haircut correctly
    if trend_phase == 'EXTENDED':
        score *= 0.70
    elif trend_phase == 'EMERGING':
        score *= 0.90

    # ── TIER 1 PRIME GATE ─────────────────────────────────────────
    # Per-bar regime when available (backtest path — see
    # IndicatorArrays._nifty_regime_arr / build_indicators(nifty_regime_series=)):
    # a trade entered in 2024 is gated by the regime as of 2024, not by
    # today's regime applied retroactively. Falls back to the old
    # single "as of now" scalar for the live scanner, where that reflects
    # actual intent (today's regime, applied to today's scan).
    if ia._nifty_regime_arr is not None:
        _cur_nifty_regime = {1: "bull", -1: "bear", 0: "neutral"}[int(ia._nifty_regime_arr[i])]
    else:
        _cur_nifty_regime = params.nifty_regime_val
    nifty_allows = (
        not params.nifty_regime_filter or
        _cur_nifty_regime == "bull"
    )

    # ── TIER 2 MOMENTUM GATE ──────────────────────────────────────
    # Suggestion 5: hard block EXTENDED phase in Tier-2.
    # Backtest data showed EXTENDED entries have worst SL hit rate.
    # compression_break in an EXTENDED stock is chasing, not buying strength.
    is_tier2_momentum = (
        compression_break        and
        cci_momentum_break       and
        cur_v > cur_vavg * params.t2_vol_mult and
        trend_phase != "EXTENDED"            # HARD BLOCK — not a configurable flag
    )

    # ── NORMALISE ─────────────────────────────────────────────────
    norm_score = min(100, int(score * 100 / params.max_score))

    # ── LL OPPORTUNITY + STOCHASTIC CONVERGENCE (migrated from Five
    #    Pillars — see utils/ll_opportunity.py, utils/stoch_convergence.py) ──
    # Layered ON TOP of norm_score (like pillar_engine's own Opportunity
    # Quality Bonus is layered on its 90pt base), not mixed into the
    # backtest-tuned raw-score budget above. Bar-indexed: every input
    # Series is sliced to :i+1 so this can never see future bars — the
    # same guarantee swing_structure.detect_ll_reversal documents.
    #
    # Two INDEPENDENT gates, not one shared one — they have different
    # structural minimums and conflating them silently suppresses valid
    # early signals:
    #   LL     needs at least one pivot to exist at all: a centred pivot
    #          window is 2*pvt_lb+1 bars, so nothing can be detected
    #          before that regardless of config. Below it, ll_opportunity's
    #          own compute_swing_labels() call would just find zero pivots
    #          and return the default zero signal — same outcome, but this
    #          skips the wasted call. (It typically needs a bit more than
    #          this floor for a SECOND pivot low to exist for comparison,
    #          but score_ll_opportunity() already handles that internally
    #          and returns a graceful zero bonus rather than an error.)
    #   Stoch  has nothing to do with pvt_lb — it only needs enough bars
    #          for %K (14) + %D (3) to produce a real value, plus a small
    #          margin for cross-detection. Tying it to the LL/pivot gate
    #          was the bug: a stock with a real stochastic re-ignition at
    #          bar 20 got silently zeroed out just because pvt_lb=20 made
    #          the (wrong, shared) gate demand 40 bars.
    ll_actionable = ll_defended = False
    ll_distance_atr = ll_price_v = 0.0
    ll_bars_since_reclaim = -1
    ll_bonus = 0
    stoch_k_v = stoch_d_v = 0.0
    stoch_reignition = stoch_confluence = False
    stoch_reignition_kind = ""
    stoch_bars_since_reignition = -1
    stoch_vwap_touch = stoch_vwap_reclaim = False
    stoch_vwap_bars_since_touch = -1
    stoch_bonus = 0

    _ll_min_bars    = 2 * params.pvt_lb + 1   # first bar a pivot can structurally exist
    _stoch_min_bars = 20                       # %K(14)+%D(3) warm-up + cross-detection margin

    if params.enable_ll_stoch_bonus:
        _sl = slice(0, i + 1)

        if i >= _ll_min_bars:
            try:
                from utils.ll_opportunity import score_ll_opportunity
                _swing_labels = getattr(ia, "swing_labels_full", None)
                # CAUSALITY: ia.ph_series/pl_series/swing_labels_full are built
                # from CENTERED windows over the full history, so a pivot at bar
                # j is only knowable from bar j+pvt_lb on. Slicing [0:i+1] would
                # expose pivots (and the labels derived from them) confirmed by
                # bars AFTER i. Blank/truncate the last pvt_lb bars -- the same
                # cutoff the Five-Pillars path applies. No-op for a live final
                # bar (the centered series is already NaN there).
                _lag = int(params.pvt_lb)
                if (_swing_labels is not None and ia.ph_series is not None
                        and ia.pl_series is not None and _perf_ll(ia, _pa)):
                    # [PERF 2026-10-08] numpy twin of score_ll_opportunity():
                    # same rules on full-history float64 arrays + the lag-
                    # truncated label prefix (m), no per-bar Series slicing.
                    # Pinned to the Series version by tests/test_perf_equivalence.py.
                    from utils.ll_opportunity import score_ll_opportunity_fast
                    _ll_sig = score_ll_opportunity_fast(
                        i + 1, _pa.c, _pa.l, _pa.v, _pa.atr, _pa.vavg,
                        _pa.lidx, _pa.lab, _pa.pprice, max(0, i + 1 - _lag),
                        max_bonus=params.ll_bonus_max,
                    )
                else:
                    _ph_v = _pl_v = None
                    _lbl_v = None
                    if _swing_labels is not None:
                        _lbl_v = _swing_labels.iloc[0: max(0, i + 1 - _lag)]
                    if ia.ph_series is not None and ia.pl_series is not None:
                        if _lbl_v is not None:
                            # [PERF 2026-10-08] precomputed (already lag-truncated)
                            # labels are supplied, so score_ll_opportunity never
                            # reads ph/pl beyond a non-empty check -- skip the two
                            # per-bar .copy() + NaN-blanking passes.
                            _ph_v = ia.ph_series.iloc[_sl]
                            _pl_v = ia.pl_series.iloc[_sl]
                        else:
                            _ph_v = ia.ph_series.iloc[_sl].copy()
                            _pl_v = ia.pl_series.iloc[_sl].copy()
                            if _lag > 0 and len(_ph_v) > 0:
                                _ph_v.iloc[-_lag:] = float("nan")
                                _pl_v.iloc[-_lag:] = float("nan")
                    _ll_sig = score_ll_opportunity(
                        close=ia.c.iloc[_sl], low=ia.l.iloc[_sl], volume=ia.v.iloc[_sl],
                        ph_series=_ph_v,
                        pl_series=_pl_v,
                        atr_s=ia.atr_s.iloc[_sl], vol_avg=ia.vol_avg.iloc[_sl],
                        max_bonus=params.ll_bonus_max,
                        precomputed_labels=_lbl_v,
                    )
                ll_actionable   = _ll_sig.actionable_ll
                ll_defended     = _ll_sig.ll_defended
                ll_distance_atr = _ll_sig.distance_atr
                ll_bars_since_reclaim = _ll_sig.bars_since_reclaim
                ll_price_v      = _ll_sig.ll_price
                ll_bonus        = _ll_sig.bonus_pts
            except Exception:
                pass   # non-critical; bonus stays 0, norm_score falls back to pre-migration value

        if i >= _stoch_min_bars:
            try:
                from utils.stoch_convergence import score_stochastic_convergence_fast
                # [PERF 2026-10-08] %K/%D/anchored-VWAP are causal, so they are
                # computed once per symbol (cached on `ia`) and the scorer reads
                # bar i straight off float64 arrays -- no per-bar Series slicing
                # or rolling recompute. Numpy twin of
                # score_stochastic_convergence(); pinned by
                # tests/test_perf_equivalence.py.
                _perf_stoch(ia, _pa)
                _stoch_sig = score_stochastic_convergence_fast(
                    i, _pa.h, _pa.l, _pa.c, _pa.atr, _pa.k, _pa.d, _pa.vwap,
                    max_bonus=params.stoch_bonus_max,
                )
                stoch_k_v        = _stoch_sig.stoch_k
                stoch_d_v        = _stoch_sig.stoch_d
                stoch_reignition = _stoch_sig.reignition
                stoch_reignition_kind = _stoch_sig.reignition_kind
                stoch_bars_since_reignition = _stoch_sig.bars_since_reignition
                stoch_confluence = _stoch_sig.confluence
                stoch_vwap_touch    = _stoch_sig.vwap_touch_found
                stoch_vwap_reclaim  = _stoch_sig.returned_above_vwap
                if _stoch_sig.touch_bar is not None and _stoch_sig.touch_bar >= 0:
                    stoch_vwap_bars_since_touch = i - _stoch_sig.touch_bar   # _sl = slice(0, i+1) → last idx = i
                stoch_bonus      = _stoch_sig.bonus_pts
            except Exception:
                pass

    opportunity_bonus = ll_bonus + stoch_bonus
    norm_score = min(100, norm_score + opportunity_bonus)

    # ── ADAPTIVE THRESHOLD ────────────────────────────────────────
    ts_ratio        = cur_atr / cur_atr_sma20 if cur_atr_sma20 > 0 else 1.0
    score_threshold = 65 if ts_ratio > 1.2 else (75 if ts_ratio < 0.8 else 70)

    # ── BUY TYPE CLASSIFICATION ───────────────────────────────────
    # NOTE: Fib + CCI entries are intentionally kept as buy classifiers
    # but are now routed to Tier-2 only (never qualify for Tier-1 below).
    is_fib_buy_base = trend_up and in_golden     and norm_score >= score_threshold
    is_fib_buy_cci  = trend_up and in_golden_cci and norm_score >= 55 and cci_cross_up_os
    is_abcd_buy     = trend_up and abcd_bull
    is_harm_buy     = trend_up and harm_bull
    is_norm_buy     = trend_up and norm_score >= score_threshold and not in_golden and not cci_extended  # [FIX] was hardcoded 65; now uses adaptive score_threshold (65-75)
    is_cci_buy      = trend_up and cci_cross_up_os and norm_score >= 55

    allow_cloud_buy = above_cloud or (inside_cloud and norm_score >= 65)
    any_buy = (
        is_fib_buy_base or is_fib_buy_cci or is_abcd_buy or
        is_harm_buy or is_norm_buy or is_cci_buy
    ) and allow_cloud_buy

    # ── TIER-1 GATE ───────────────────────────────────────────────
    # Three entry paths — all require RS positive and nifty_allows:
    #
    # Path A — Pullback: in Fib zone + CCI recovery + persistence + structure
    #   (the original "5-pillar" — ideal for established trend leaders)
    #
    # Path B — Norm/Momentum: score >= 75 (or 70 for EMERGING phase stocks)
    #   Catches leaders breaking out on momentum without a deep pullback
    #
    # Path C — Fresh Base Breakout: stage-2/IPO base breakout with volume
    #   Uses relaxed strength gate (volume/EMA cross instead of ADX)
    #   No Fib zone requirement; no CCI recovery requirement
    #   Requires: persistence OR sufficient RS (top-decile leaders OK here)
    _norm_score_thresh_t1 = 70 if trend_phase == "EMERGING" else 75

    _tier1_base = (
        # Path A: established pullback
        (
            trend_up and
            in_golden_relaxed and
            recent_cci_recovery and
            persistent_strength and
            trend_structure and
            not is_fib_buy_base and
            not is_fib_buy_cci  and
            not is_cci_buy
        )
        or
        # Path B: momentum/norm buy with score confirmation
        (
            is_norm_buy and
            norm_score >= _norm_score_thresh_t1
        )
        or
        # Path C: fresh base / stage-2 breakout
        (
            fresh_base_breakout and
            trend_up and
            (persistent_strength or rs >= 0.05)  # either persistence OR strong RS
        )
    )

    # [WEIGHT CHANGE v8.1] rs_positive replaced with rs_composite >= 0.05 in Tier-1 gate.
    # Root cause: rs_positive used 5-bar (1-week) RS — too noisy for pullback entries.
    # rs_positive=False group had rs_composite mean=0.141 (strong RS, PF 1.42 in backtest).
    # Fix: require composite RS > 5% excess — meaningful multi-TF confirmation.
    is_tier1_prime = (
        _tier1_base and
        rs_composite >= 0.05 and       # [v8.1] was: rs_positive (5-bar noise)
        (strength_ok or (fresh_base_breakout and strength_ok_breakout)) and
        nifty_allows
    )

    # ── ELITE TIER ────────────────────────────────────────────────
    # Elite = tier1_prime AND score>=85 AND composite RS top-decile AND vol_ratio>=1.5
    # FIX: was rs >= 0.10 (10% 5-bar excess return — almost never true).
    # Now uses rs_top_decile (rs3 > 8% OR rs_composite > 6%) — properly calibrated.
    _vol_ratio_cur = (cur_v / cur_vavg) if cur_vavg > 0 else 0.0
    is_elite = (
        is_tier1_prime and
        norm_score >= 85 and
        rs_top_decile and              # composite RS in top ~10% of universe
        _vol_ratio_cur >= 1.5
    )

    # ── TIER CLASSIFICATION ───────────────────────────────────────
    # Fib-only entries (Fib, Fib+CCI) are demoted to Watch (not Tier 2)
    is_fib_only = (is_fib_buy_base or is_fib_buy_cci) and not is_tier1_prime

    tier = (
        "Elite"  if is_elite          else
        "Tier 1" if is_tier1_prime    else
        "Tier 2" if is_tier2_momentum else
        "Watch"  if is_fib_only       else
        "Tier 2" if any_buy           else
        "Other"
    )

    # ── SELL SIGNALS ──────────────────────────────────────────────
    pvt_lb_use       = min(params.pvt_lb, max(1, i // 4))
    ema_dn           = cur_e20 < cur_e50
    recent_sw_hi     = _slice_max(_pa.h, max(0, i - pvt_lb_use * 2), i + 1)
    not_breaking_out = cur_c < recent_sw_hi * 1.005
    fib_sell_rej127  = prev_h >= fib_ext127 and cur_c < fib_ext127
    fib_sell_rej161  = prev_h >= fib_ext161 and cur_c < fib_ext161

    # ── CCI STATE / SIGNAL ────────────────────────────────────────
    cci_state  = ("OB"   if cur_cci >= params.cci_ob else
                  "OS"   if cur_cci <= params.cci_os else
                  "BULL" if cur_cci > 0              else "BEAR")
    cci_signal = ("BUY"  if cci_cross_up_os    else
                  "EXIT" if cci_cross_dn_ob    else
                  "EXT"  if cci_extended       else
                  "MOM"  if cci_momentum_break else "-")

    # ── TRADE LEVELS ──────────────────────────────────────────────
    # Signal price = close of bar i (used as reference for SL anchor)
    # Actual entry = open of bar i+1 (typically ~0.3% above close for NSE).
    # Old code anchored SL to signal close → entry gap widened effective risk,
    # making T1 a sub-1:1 trade. Fix: pad the signal close by 0.5% to
    # approximate next-bar open, then anchor SL and targets to that.
    #
    # SL logic: use the larger of (ATR-based) vs (swing-low-based) as the
    # natural structure anchor, but cap at 4*ATR from padded entry.

    # Approximate entry (signal close + 0.5% padding for open slippage)
    _entry_pad = round(cur_c * 1.005, 2)   # padded signal close ≈ next open

    # Suggestion 7: swing-low is PRIMARY anchor; ATR is the floor only.
    # Previous logic used max(swing_low, atr_sl) which meant if ATR-SL was
    # above swing-low, the structural anchor was silently ignored.
    # New logic: use swing-low minus buffer as the default SL.
    #   ATR floor = never tighter than 1.5 ATR (stops intraday noise hits)
    #   ATR ceiling = never wider than 2.5 ATR (FIX: was 4.0 — wide SL pushed
    #     T1/T2 too far from entry, causing >70% TIMEOUT exits on NSE daily bars)

    # Swing-low based SL: lowest low of last pvt_lb bars, minus 0.5*ATR buffer
    _sw_lo_sl = _slice_min(_pa.l, max(0, i - params.pvt_lb), i + 1) - cur_atr * 0.5

    # ATR-based floor (never tighter than 1.5 ATR below padded entry)
    _atr_floor   = _entry_pad - cur_atr * 1.5
    # ATR-based ceiling (never wider than 2.5 ATR below padded entry)
    _atr_ceiling = _entry_pad - cur_atr * 2.5

    # Swing-low is primary; clamp between ATR floor and ATR ceiling
    sl = round(float(np.clip(_sw_lo_sl, _atr_ceiling, _atr_floor)), 2)

    # Risk/Reward: anchored to padded entry
    rk     = max(_entry_pad - sl, cur_atr * 0.5)
    en     = round(cur_c, 2)               # display entry = signal close (clean)
    t1_lv  = round(_entry_pad + rk * 1.5, 2)   # T1 = 1.5R → real R:R > 1:1 after slippage
    t2_lv  = round(_entry_pad + rk * 3.0, 2)   # T2 = 3R
    t3_lv  = round(_entry_pad + rk * 5.0, 2)   # T3 = 5R

    # ── Suggestion 2: Score audit dict ───────────────────────────
    _score_components = {
        "trend_up":         25 if trend_up else 0,
        "ema20>ema50":      30 if cur_e20 > cur_e50 else (20 if cur_e20 > cur_e50 * 0.995 else 0),
        "rsi":              (25 if cur_r > 60 else 20 if cur_r > 55 else 15 if cur_r > 50 else 5 if cur_r > 45 else 0),
        "volume":           (30 if cur_v > cur_vavg * 2.0 else 20 if cur_v > cur_vavg * 1.5 else 10 if cur_v > cur_vavg * 1.2 else 0),
        "near_high":        (5 if cur_c > hh * 0.98 and cur_c < hh * 1.01 else 0),
        "rs_composite":     (30 if rs_composite > 0.15 else 25 if rs_composite > 0.10 else 20 if rs_composite > 0.05 else 5 if rs_composite > 0.00 else -10 if rs_composite < -0.03 else 0),  # [v8.1]
        "fresh_base":       15 if fresh_base_breakout else 0,
        "trend_age":        (0 if trend_age_bars == 0 else -5 if trend_age_bars <= 5 else 5 if trend_age_bars <= 20 else 20 if trend_age_bars <= 50 else 0 if trend_age_bars <= 100 else -10),  # [v8.1] was trend_freshness
        "in_golden":        15 if in_golden else 0,
        "fib_ext_penalty":  (-20 if near_ext127 else -30 if near_ext161 else 0),
        "momentum":         (20 if mom3 > 20 and mom6 > 20 else 10 if mom3 > 10 and mom6 > 10 else 5 if mom3 > 5 and mom6 > 5 else 0),
        "adx_bonus":        (20 if cur_adx >= 40 else 12 if cur_adx > 30 else 5 if cur_adx > 25 else 0),  # [v8.1]
        "ema_slope_bonus":  (10 if ema20_slope > 0.3 else 5 if ema20_slope > 0 else 0),
        "cci_state":        (20 if cur_cci < params.cci_os else 8 if cur_cci < 0 else -15 if cci_extended else 0),  # [v8.1]
        "harmonic":         10 if harm_bull else 0,
        "abcd":             8 if abcd_bull else 0,
        "below_cloud":      -15 if below_cloud else 0,
        "squeeze":          (params.t1_squeeze_pts if squeeze_release else (params.t1_no_squeeze_pts if not squeeze_on else 0)) if params.t1_squeeze_boost else 0,
        "cci_rising":       8 if cci_rising else 0,
        "phase_modifier":   round(_score_pre_phase * (0.70 - 1) if trend_phase == "EXTENDED" else _score_pre_phase * (0.90 - 1) if trend_phase == "EMERGING" else 0, 1),
        "ll_opportunity_bonus":     ll_bonus,      # layered on norm_score, not the raw score above
        "stoch_convergence_bonus": stoch_bonus,    # layered on norm_score, not the raw score above
    }

    # ── Suggestion 3: t1_path audit ──────────────────────────────
    # Order matches _tier1_base evaluation: A → B → C.
    # A stock can satisfy multiple paths (e.g. is_norm_buy=True AND fresh_base_breakout=True).
    # We assign the FIRST path that would have independently caused tier1 to fire,
    # so Path A (structural pullback) takes priority over B (momentum) over C (base breakout).
    # [FIX] was C-first — caused mislabelling when B and C both fired simultaneously.
    _t1_path = ""
    if is_tier1_prime:
        if (trend_up and in_golden_relaxed and recent_cci_recovery
                and persistent_strength and trend_structure
                and not is_fib_buy_base and not is_fib_buy_cci and not is_cci_buy):
            _t1_path = "A"
        elif is_norm_buy and norm_score >= _norm_score_thresh_t1:
            _t1_path = "B"
        else:
            _t1_path = "C"

    # ── LABELS ────────────────────────────────────────────────────
    action    = "✅ BUY" if norm_score >= score_threshold else ("👁 WATCH" if norm_score >= 50 else "⛔ SKIP")
    qual_icon = "⭐" if (qualified and any_buy) else ("✔" if qualified else "✖")

    buy_type = (
        "Fib+CCI" if is_fib_buy_cci    else
        "Fib"     if is_fib_buy_base   else
        "Harm"    if is_harm_buy        else
        "ABCD"    if is_abcd_buy        else
        "CCIRise" if cci_rising         else
        "CCI"     if is_cci_buy         else
        "CmpBrk"  if is_tier2_momentum  else
        "Norm"    if is_norm_buy        else "-"
    )

    # ── Tier-1 structural entry fallback ─────────────────────────
    # Path A can fire (trend + Fib zone + CCI recovery + persistence +
    # structure) on bars where norm_score < 65, making every momentum
    # classifier False and leaving buy_type == "-".  Label these
    # explicitly so they appear in analytics rather than as nulls.
    if buy_type == "-" and is_tier1_prime:
        buy_type = "T1Pullback"

    # True when this bar is a Tier-1 structural entry (no momentum
    # classifier matched).  Carry into BarResult for backtest tracking.
    structural_entry = (is_tier1_prime and buy_type == "T1Pullback")

    # ── SIGNAL_DISPATCH — PHASE 2 (state write-back) ──────────────
    # Runs after buy_type is assigned so we can use the actual signal
    # output rather than a proxy.  Only executed in signal_dispatch mode
    # when a real state dict is available.
    if (params.setup_age_mode == "signal_dispatch"
            and dispatch_state is not None):
        _cur_family = _FAMILY_MAP.get(buy_type, None) if any_buy else None
        _prior_family = dispatch_state.get("active_family", None)

        if _cur_family is None:
            # ── No active signal this bar — expire state ──────────
            dispatch_state["active_family"]   = None
            dispatch_state["active_buy_type"] = None
            # dispatch_bar left stale; Phase 1 won't use it while
            # active_family is None.
        elif _cur_family == _prior_family:
            # ── Same family — signal continues, age accumulates ───
            # dispatch_bar is unchanged (set when this family first fired)
            dispatch_state["active_buy_type"] = buy_type
            # _setup_bar already holds the correct prior dispatch_bar from
            # Phase 1; no adjustment needed.
        else:
            # ── Different family — new signal, reset dispatch ─────
            dispatch_state["dispatch_bar"]    = i
            dispatch_state["active_family"]   = _cur_family
            dispatch_state["active_buy_type"] = buy_type
            # Also fix _setup_bar for the current bar so bars_since_setup
            # reports 0 on the transition bar, not the prior family's age.
            _setup_bar = i

    # ── FINAL SETUP-ACTIVITY DETERMINATION  [FIX v9.1] ─────────────
    # Must run after any_buy / buy_type / dispatch phase-2 are all resolved.
    # Distinguishes "no active setup at all" from "setup fired this bar"
    # (both otherwise read as bars_since_setup == 0 / "Fresh").
    if params.setup_age_mode == "signal_dispatch" and dispatch_state is not None:
        _has_active_setup = dispatch_state.get("active_family", None) is not None
    else:
        _has_active_setup = bool(any_buy) or _setup_bar_matched

    # ── EXECUTION TIER FLAG ───────────────────────────────────────
    # Execution = score>=85 AND rs_composite>=0.10 AND buy_type in [Norm, CmpBrk]
    # [FIX v8.1 consistency] was rs >= 0.10 (5-bar RS) — inconsistent with v8.1 fix that
    # replaced rs_positive with rs_composite in the Tier-1 gate for the same reason.
    # 5-bar RS is too noisy on pullback entries. Now uses rs_composite >= 0.10.
    # buy_type is computed later so we derive it inline here
    _exec_buy_type = (
        "CmpBrk" if is_tier2_momentum else
        "Norm"   if is_norm_buy       else None
    )
    is_execution = (
        norm_score >= 85 and
        rs_composite >= 0.10 and        # [FIX] was: rs >= 0.10 (5-bar noise)
        _exec_buy_type is not None
    )

    acc_tier = (
        "Elite"     if is_elite                    else
        "Execution" if is_execution                else
        "T1★"       if is_tier1_prime              else
        "A"         if (qualified and any_buy)     else
        "B"         if any_buy                     else
        "C"         if norm_score >= 50            else
        "D"
    )
    acc_score = norm_score + (20 if is_tier1_prime else 0) + (10 if qualified else 0)
    hard_stop = trend_down and below_cloud and norm_score < 30
    #pct_chg   = round((cur_c - prev_close) / prev_close * 100, 2) if prev_close else 0.0
    # Unknown (first bar / missing or zero prev close) -> NaN, never 0.0: a silent
    # 0.0 rendered as a real flat day and counted as "unchanged" in breadth stats.
    pct_chg = (round((cur_c - prev_close) / prev_close * 100, 2)
               if (_has_prev_close and prev_close and pd.notna(prev_close) and pd.notna(cur_c))
               else float("nan"))

    high_prob_buy = trend_up and in_golden and norm_score >= 55 and any_buy

    # ── TIER 2 SUB-CONDITIONS ─────────────────────────────────────
    # Fib + CCI entries are now explicitly Tier-2 sub-conditions
    t2_fib_qual   = is_fib_buy_base                 and not is_tier1_prime
    t2_fib_cci    = is_fib_buy_cci                  and not is_tier1_prime
    t2_harmonic   = is_harm_buy
    t2_abcd       = is_abcd_buy
    t2_cci_break  = is_cci_buy and not in_golden
    t2_norm_strong= is_norm_buy and norm_score >= 75
    t2_norm       = is_norm_buy

    # ── TIER 3 WATCH SUB-CONDITIONS ──────────────────────────────
    near_golden    = (not in_golden and
                      cur_c >= fib618 - cur_atr * 1.0 and
                      cur_c <= fib500 + cur_atr * 1.0)
    cci_recovering = (cur_cci < 0 and cur_cci > params.cci_os and
                      cur_cci > prev_cci and trend_up)
    cloud_test     = (not above_cloud and not inside_cloud and
                      cur_c >= cur_cb - cur_atr * 0.5)
    ema_converging = (cur_e20 >= cur_e50 * 0.99 and
                      cur_e20 <= cur_e50 * 1.01 and
                      cur_c   > cur_e200)
    rsi_basing     = (45 < cur_r < 55 and trend_up and norm_score >= 45)
    vol_surge_watch= (cur_v > cur_vavg * 2.0 and trend_up and norm_score < 65)

    # ── SETUP LABEL ───────────────────────────────────────────────
    if is_tier1_prime:
        setup = "All 5 Pillars v3"
    elif is_tier2_momentum:
        setup = "Compression Brk"
    elif any_buy:
        setup = (
            "Fib+Qual"    if t2_fib_qual    else
            "Fib+CCI"     if t2_fib_cci     else
            "Harmonic"    if t2_harmonic    else
            "ABCD"        if t2_abcd        else
            "CCI Break"   if t2_cci_break   else
            "Norm Strong" if t2_norm_strong else
            "Norm Buy"    if t2_norm        else
            "Buy"
        )
    elif norm_score >= 50:
        setup = (
            "Near Golden"  if near_golden    else
            "CCI Recovery" if cci_recovering else
            "Cloud Test"   if cloud_test     else
            "EMA Converge" if ema_converging else
            "RSI Base"     if rsi_basing     else
            "Vol Surge"    if vol_surge_watch else
            "Developing"
        )
    else:
        at_ext = near_ext127 or near_ext161
        setup = (
            "Hard Stop"    if hard_stop          else
            "Fib Resist"   if at_ext             else
            "CCI Extended" if cci_extended       else
            "Downtrend"    if (trend_down and below_cloud) else
            "Weak Mom"     if (mom1 < -5 or mom3 < -10)   else
            "Low Score"
        )

    return BarResult(
        tier1_prime      = is_tier1_prime,
        tier2_momentum   = is_tier2_momentum,
        elite_tier       = is_elite,
        any_buy          = any_buy,
        norm_score       = norm_score,
        score_threshold  = score_threshold,
        entry  = en,
        sl     = sl,
        t1     = t1_lv,
        t2     = t2_lv,
        t3     = t3_lv,
        entry_ref = _entry_pad,     # [C1/H4 fix] true price SL/T1/T2 are anchored to
        cur_low   = cur_l_bar,      # [C1 fix] this bar's actual low
        cur_high  = cur_h_bar,      # [C1 fix] this bar's actual high
        tier       = tier,
        acc_tier   = acc_tier,
        acc_score  = acc_score,
        action     = action,
        setup      = setup,
        buy_type   = buy_type,
        qual_icon  = qual_icon,
        cci_state  = cci_state,
        cci_signal = cci_signal,
        pct_chg    = pct_chg,
        structural_entry = structural_entry,

        ll_actionable          = ll_actionable,
        ll_defended            = ll_defended,
        ll_distance_atr        = round(ll_distance_atr, 2),
        ll_bars_since_reclaim  = ll_bars_since_reclaim,
        ll_price                = ll_price_v,
        ll_bonus_pts             = ll_bonus,
        stoch_k                   = stoch_k_v,
        stoch_d                    = stoch_d_v,
        stoch_reignition             = stoch_reignition,
        stoch_reignition_kind        = stoch_reignition_kind,
        stoch_bars_since_reignition  = stoch_bars_since_reignition,
        stoch_confluence               = stoch_confluence,
        stoch_vwap_touch                = stoch_vwap_touch,
        stoch_vwap_reclaim                = stoch_vwap_reclaim,
        stoch_vwap_bars_since_touch          = stoch_vwap_bars_since_touch,
        stoch_bonus_pts                  = stoch_bonus,
        opportunity_bonus_pts              = opportunity_bonus,
        cur_cci    = cur_cci,
        cur_rsi    = cur_r,
        mom1 = round(mom1, 1),
        mom3 = round(mom3, 1),
        mom6 = round(mom6, 1),
        fib618 = round(fib618) if not np.isnan(fib618) else 0,
        nifty_regime_val = _cur_nifty_regime,
        fib500 = round(fib500) if not np.isnan(fib500) else 0,
        fib382 = round(fib382) if not np.isnan(fib382) else 0,
        fib786 = round(fib786) if not np.isnan(fib786) else 0,
        # NEW strength fields
        rs_val       = round(rs_composite, 4),   # composite RS (primary ranking value)
        adx_val      = round(cur_adx, 1),
        ema20_slope  = round(ema20_slope, 3),
        ema9_bullish = ema9_bullish,
        price_above_ema9 = price_above_ema9,
        ema9_spread_accel = round(ema9_spread_accel, 4),
        price_above_ema50 = price_above_ema50,
        ema50_slope_accel = round(ema50_slope_accel, 4),
        adx_rising = adx_rising,
        rs_positive  = rs_positive,
        strength_ok  = strength_ok,
        # booleans
        qualified           = qualified,
        persistent_strength = persistent_strength,
        high_prob           = high_prob_buy,
        in_golden           = in_golden,
        in_golden_relaxed   = in_golden_relaxed,
        in_golden_cci       = in_golden_cci,
        in_golden_near         = in_golden_near,
        in_golden_relaxed_near = in_golden_relaxed_near,
        above_fib786        = above_fib786,
        above_cloud         = above_cloud,
        inside_cloud        = inside_cloud,
        allow_cloud         = allow_cloud,
        ema_alignment       = ema_alignment,
        trend_structure     = trend_structure,
        squeeze_on          = squeeze_on,
        squeeze_release     = squeeze_release,
        compression_break   = compression_break,
        cci_momentum_break  = cci_momentum_break,
        harm_bull           = harm_bull,
        abcd_bull           = abcd_bull,
        recent_cci_recovery = recent_cci_recovery,
        hard_stop           = hard_stop,
        trend_up            = trend_up,
        trend_down          = trend_down,
        trend_phase         = trend_phase,
        cci_rising          = cci_rising,
        t2_compression  = is_tier2_momentum,
        t2_fib_qual     = t2_fib_qual,
        t2_fib_cci      = t2_fib_cci,
        t2_harmonic     = t2_harmonic,
        t2_abcd         = t2_abcd,
        t2_cci_break    = t2_cci_break,
        t2_norm_strong  = t2_norm_strong,
        t2_norm         = t2_norm,
        t3_near_golden  = near_golden,
        t3_cci_rec      = cci_recovering,
        t3_cloud_test   = cloud_test,
        t3_ema_conv     = ema_converging,
        t4_hard_stop    = hard_stop,
        t4_fib_resist   = (near_ext127 or near_ext161),
        t4_downtrend    = (trend_down and below_cloud),
        vol_ratio           = (cur_v / cur_vavg) if cur_vavg > 0 else 1.0,
        vol_ratio_5d_avg    = vol_ratio_5d_avg,
        vol_ratio_trigger_max = vol_ratio_trigger_max,
        # FIX: fields declared in BarResult but missing from return — silently returned defaults
        rs1                 = round(rs1, 4),
        rs3                 = round(rs3, 4),
        rs6                 = round(rs6, 4),
        rs_composite        = round(rs_composite, 4),
        rs_vs_sector         = round(rs_vs_sector, 4),
        rs_sector_available  = rs_sector_available,
        sector_weekly_available = sector_weekly_available,
        sector_weekly_rr     = round(sector_weekly_rr, 3),
        sector_weekly_rm     = round(sector_weekly_rm, 3),
        sector_weekly_strength = round(sector_weekly_strength, 1),
        sector_dir_available = sector_dir_available,
        sector_dir           = sector_dir,
        sector_dir_net       = round(sector_dir_net, 2),
        rs_consistency       = round(rs_consistency, 4),
        rs_momentum          = round(rs_momentum, 4),
        fresh_base_breakout = fresh_base_breakout,
        rs_top_decile       = rs_top_decile,
        trend_age_bars      = trend_age_bars,
        trend_freshness     = trend_freshness,
        score_components    = _score_components,
        t1_path             = _t1_path,
        # Real measurements for Entry Quality / Extension engines
        ema20_pct_dist      = round(ema20_pct_dist, 2),
        ema50_pct_dist      = round(ema50_pct_dist, 2),
        pivot_high_dist     = round(pivot_high_dist, 2),
        price_move_since_setup = round(price_move_since_setup, 2),
        # [FIX v9.1] -1 sentinel means "no active setup" — was previously
        # indistinguishable from bars_since_setup=0 ("Fresh, just fired").
        has_active_setup    = _has_active_setup,
        bars_since_setup    = (bars_since_setup if _has_active_setup else -1),
        bars_since_setup_actual = (bars_since_setup if _has_active_setup else -1),
        bars_since_setup_band   = (
            "No Signal"  if not _has_active_setup  else
            "Fresh"      if bars_since_setup <= 3  else
            "Actionable" if bars_since_setup <= 7  else
            "Late"       if bars_since_setup <= 14 else
            "Extended"
        ),
        setup_detected_bar  = (_setup_bar if _has_active_setup else -1),
        # ATR-normalised extension (v9 PRIMARY freshness metric)
        atr_at_setup        = round(_atr_at_setup, 4),
        extension_atr       = round(_extension_atr, 3),
        extension_score_atr = _extension_score_atr,
        atr_band            = _atr_band,
    )
