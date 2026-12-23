"""
utils/cv5_shadow.py — CV5 SHADOW scores (settings["cv5_shadow_enabled"]).

Refined Leadership / Conviction / Entry Quality, computed beside CV4 for
comparison. Nothing here gates, tiers or ranks. No network calls: every input
comes from the already-built IndicatorArrays / BarResult, as of bar i.

NOT backtest-validated. Point splits and thresholds are first guesses.

SMC ownership
  Leadership : none
  Conviction : the direction event (sweep+break, or graded tier)
  Entry      : zone retest / freshness / validity only, never the event itself

Variants (so SMC can be ablated):
  conviction / entry_quality        no SMC term, rescaled to 0-100 (matches live)
  conviction_sb                     + validated sweep+break (15)
  conviction_graded                 + graded evidence tier (0/3/7/11/15)
  entry_quality_smc                 + SMC entry structure (25)

Not included: market breadth, India VIX, sector breadth (no per-bar series on
this path), weekly sector RANK (needs cross-section; strength is used), spread.
"""
from __future__ import annotations

import numpy as np

from utils.conviction_score_v1 import (
    _market_regime_score_v4, _trend_persistence_pts, smc_sweep_break_present,
)

MIN_TURNOVER_RS = 10e7   # 20-bar average traded value, Rs 10 crore
_LOOKBACK = 252
# Confirmation bars for recent swing points. The pvt_lb (20-bar) pivots are only
# known 20 bars late, which hid the nearest overhead resistance.
_RECENT_LB = 5


def _ladder(x: float, steps, default=0):
    for cut, pts in steps:
        if x > cut:
            return pts
    return default


def _ret(a: np.ndarray, i: int, n: int) -> float:
    return a[i] / a[i - n] - 1 if i >= n and a[i - n] > 0 else 0.0


def _recent_swings(a: np.ndarray, start: int, pick) -> list:
    """Swing extremes among bars from `start`, each confirmed by _RECENT_LB later bars."""
    k = _RECENT_LB
    return [a[j] for j in range(max(k, start), len(a) - k) if a[j] == pick(a[j - k:j + k + 1])]


def _inputs(ia, i: int, r, pvt_lb: int) -> dict:
    """Extra measurements CV4's BarResult does not carry. Uses bars <= i only."""
    n_bars = len(ia.c)
    i = i if i >= 0 else n_bars + i
    lo_i = max(0, i - _LOOKBACK + 1)

    def arr(s):
        return s.to_numpy(dtype=float)[: i + 1]

    c, h, l, v = arr(ia.c), arr(ia.h), arr(ia.l), arr(ia.v)
    e20, e50 = arr(ia.e20), arr(ia.e50)
    nifty = arr(ia.nifty_aligned)
    atr = float(ia.atr_s.iloc[i])
    atr = atr if np.isfinite(atr) and atr > 0 else c[i] * 0.02
    rs_line = c / np.where(nifty > 0, nifty, np.nan)

    def rs_chg(n):
        x = _ret(rs_line, i, n)
        return x if np.isfinite(x) else 0.0

    nifty_e20 = ia.nifty_aligned.iloc[: i + 1].ewm(span=20, adjust=False).mean().iloc[-1]

    # Pivots are centred windows: a pivot at bar j is only known at j + pvt_lb.
    known = slice(lo_i, max(lo_i, i - pvt_lb + 1))
    res = ia.ph_series.iloc[known].dropna()
    sup = ia.pl_series.iloc[known].dropna()
    recent_from = max(lo_i, i - pvt_lb + 1)
    above = [p for p in [*res, *_recent_swings(h, recent_from, np.max)] if p > c[i]]
    below = [p for p in [*sup, *_recent_swings(l, recent_from, np.min)] if p <= c[i]]
    resistance = float(min(above)) if above else None
    support = float(max(below)) if below else None

    stop = support - 0.25 * atr if support is not None and c[i] - support <= 3 * atr else c[i] - 2 * atr
    risk = max(c[i] - stop, 0.5 * atr)
    room_atr = (resistance - c[i]) / atr if resistance is not None else None
    room_r = (resistance - c[i]) / risk if resistance is not None else None

    # HH/HL continuity on three consecutive 10-bar blocks (fresher than pivots).
    hl_steps = 0
    if i >= 29:
        his = [h[i - 29:i - 19].max(), h[i - 19:i - 9].max(), h[i - 9:i + 1].max()]
        los = [l[i - 29:i - 19].min(), l[i - 19:i - 9].min(), l[i - 9:i + 1].min()]
        hl_steps = sum(b > a for a, b in zip(his, his[1:])) + sum(b > a for a, b in zip(los, los[1:]))

    # New price high that relative strength did not confirm.
    rs_divergence = False
    if i >= 59:
        prior = c[i - 59:i - 9]
        j = i - 59 + int(prior.argmax())
        k = i - 9 + int(c[i - 9:i + 1].argmax())
        rs_divergence = bool(c[k] > c[j] and rs_line[k] < rs_line[j])

    rs_falling_3 = bool(i >= 3 and all(rs_line[i - k] < rs_line[i - k - 1] for k in range(3)))

    up = down = 0.0
    sponsored_days = 0
    vavg = ia.vol_avg.to_numpy(dtype=float)[: i + 1]
    for j in range(max(1, i - 9), i + 1):
        if c[j] > c[j - 1]:
            up += v[j]
            sponsored_days += bool(vavg[j] > 0 and v[j] >= vavg[j])
        elif c[j] < c[j - 1]:
            down += v[j]

    return dict(
        close=c[i], atr=atr,
        rs5=rs_chg(5), rs10=rs_chg(10), rs20=rs_chg(20),
        rs_falling_3=rs_falling_3, rs_divergence=rs_divergence,
        lost_ema20=bool(c[i] < e20[i] and nifty[i] > nifty_e20),
        hl_steps=hl_steps,
        e20_atr=(c[i] - e20[i]) / atr, e50_atr=(c[i] - e50[i]) / atr,
        r10=_ret(c, i, 10), r10_prior=_ret(c, i - 10, 10) if i >= 10 else 0.0,
        up_blocks=sum(_ret(c, i - 5 * k, 5) > 0 for k in range(4) if i >= 5 * k),
        slope_now=_ret(e50, i, 8), slope_prior=_ret(e50, i - 8, 8) if i >= 8 else 0.0,
        ud_ratio=up / down if down > 0 else (2.0 if up > 0 else 1.0),
        up_day=bool(i >= 1 and c[i] > c[i - 1]),
        sponsored_days=sponsored_days,
        dipped_to_ema20=bool((l[max(0, i - 4):i + 1] <= e20[max(0, i - 4):i + 1]).any()),
        turnover=float(np.mean(c[max(0, i - 19):i + 1] * v[max(0, i - 19):i + 1])),
        support_atr=(c[i] - support) / atr if support is not None else None,
        room_atr=room_atr, room_r=room_r,
    )


def _leadership(r, x: dict, swing_label) -> dict:
    # Relative strength vs Nifty only (30)
    mid = _ladder((2 * r.rs3 + r.rs6) / 3, ((0.15, 12), (0.10, 10), (0.05, 8), (0.03, 6), (0.0, 4), (-0.03, 2)))
    short = _ladder(0.7 * r.rs1 + 0.3 * x["rs5"], ((0.06, 8), (0.03, 6), (0.01, 4), (0.0, 3), (-0.02, 1)))
    # Positive timeframes only: CV4's rs_consistency also rewards all-negative.
    consistency = 2.5 * sum(t > 0 for t in (x["rs5"], r.rs1, r.rs3, r.rs6))

    # Trend strength (25). ADX counts only when price is above EMA50.
    trend = 6 * bool(r.trend_up or r.ema_alignment) + 3 * bool(r.ema_alignment) + 5 * bool(r.trend_up)
    if r.price_above_ema50:
        trend += _ladder(r.adx_val, ((40, 6), (30, 4), (25, 2)))
    trend += _ladder(r.ema20_slope, ((0.3, 5), (0.0, 3)))

    persistence = _trend_persistence_pts(r.trend_age_bars) * 7 / 15 + 2 * x["hl_steps"]

    if r.sector_weekly_available:
        sector = _ladder(r.sector_weekly_strength, ((65, 10), (50, 7), (40, 3)))
        sector += 5 * (r.sector_dir > 0) + 2 * (r.sector_dir == 0) if r.sector_dir_available else 2
    else:
        sector = 5

    participation = _ladder(r.vol_ratio_5d_avg, ((1.5, 5), (1.2, 3), (1.0, 2))) + min(x["sponsored_days"], 5)

    structural = 5 if swing_label in ("HH", "HL") else 2 if swing_label in ("EH", "EL") else 0

    return dict(rs=mid + short + consistency, trend=trend, persist=persistence,
                sector=sector, participation=participation, structure=structural)


def _deterioration(r, x: dict) -> int:
    return int(x["rs_falling_3"]) + int(r.sector_dir_available and r.sector_dir < 0) \
        + int(x["lost_ema20"]) + int(x["rs_divergence"])


def _conviction_base(r, x: dict) -> dict:
    """Long thesis, without SMC (max 85)."""
    trend = 7 * bool(r.price_above_ema50) + 7 * (x["slope_now"] > 0) + 6 * (x["slope_now"] > x["slope_prior"])

    if r.mom1 <= -8:          # strongly negative against the thesis
        momentum = 0
    else:
        magnitude = _ladder(r.mom1, ((6, 4), (3, 3), (0, 2))) + _ladder(r.mom3, ((12, 4), (6, 3), (0, 2)))
        accel = 6 if x["r10"] > x["r10_prior"] and x["r10"] > 0 else 3 if x["r10"] > 0 else 0
        momentum = magnitude + accel + 1.5 * x["up_blocks"]

    rel = 4 * (x["rs5"] > 0) + 5 * (x["rs10"] > 0) + 6 * (x["rs20"] > 0)

    volume = _ladder(x["ud_ratio"], ((1.5, 6), (1.2, 4), (1.0, 2)))
    if x["up_day"]:
        volume += _ladder(r.vol_ratio, ((1.5, 4), (1.2, 2)))

    setup = max(
        10 * bool(r.fresh_base_breakout or r.compression_break),
        7 * bool(r.trend_up and x["dipped_to_ema20"] and x["e20_atr"] > 0),
        6 * bool(r.in_golden_relaxed),
        3 * bool(r.squeeze_release),
    )
    return dict(trend=trend, momentum=momentum, rs=rel, volume=volume,
                regime=_market_regime_score_v4(r, "BULLISH"), setup=setup)


def _smc_graded(smc) -> int:
    if smc is None:
        return 0
    if smc.state == "CONFLICT":     # unresolved: only the validated pattern earns
        return 15 if smc_sweep_break_present(smc, "BULLISH") else 0
    if smc.direction != "BULLISH":
        return 0
    return {1: 3, 2: 7, 3: 11, 4: 15}.get(smc.evidence_tier, 0)


def _smc_entry(smc, x: dict) -> int:
    """Zone retest (10) + freshness (10) + not invalidated (5). Needs a bullish FVG zone."""
    if smc is None or smc.direction != "BULLISH" or smc.fvg_low is None or smc.fvg_high is None:
        return 0
    if smc.fvg_retest == "through_filled" or x["close"] < smc.fvg_low:
        return 0
    if x["close"] <= smc.fvg_high:
        retest = 10
    else:
        retest = 6 if x["close"] - smc.fvg_high <= x["atr"] else 0
    fresh = 10 if smc.age_bars <= 3 else 6 if smc.age_bars <= 7 else 3 if smc.age_bars <= 15 else 0
    return retest + fresh + 5


def _entry_base(r, x: dict) -> dict:
    """Entry Quality without SMC (max 75)."""
    trend = 10 * bool(r.ema9_bullish) + 6 * bool(r.price_above_ema9) + 4 * (r.ema9_spread_accel > 0)
    timing = 15 if r.cci_momentum_break else 10 if r.recent_cci_recovery else 5 if r.cci_rising else 0

    breakout = bool((r.fresh_base_breakout or r.compression_break) and r.vol_ratio_trigger_max >= 1.5)
    s = x["support_atr"]
    location = 0 if s is None else 7 if s <= 1 else 4 if s <= 2 else 2 if s <= 3 else 0
    location += 3 if (breakout or x["dipped_to_ema20"] or r.in_golden_relaxed_near) else 0
    rr = x["room_r"]
    location += 5 if rr is None or rr >= 2 else 3 if rr >= 1.5 else 1 if rr >= 1 else 0

    volume = _ladder(r.vol_ratio_trigger_max, ((2.0, 7), (1.5, 5), (1.2, 3), (1.0, 1)))
    volume += 3 * (x["turnover"] >= MIN_TURNOVER_RS)

    stretch = (5 if x["e20_atr"] > 2.5 else 3 if x["e20_atr"] > 1.5 else 0) + 2 * (x["e50_atr"] > 4)
    stretch += 2 * (r.pivot_high_dist > 4)
    # A volume breakout with room left is not "extended" just for being above its averages.
    if breakout and (x["room_atr"] is None or x["room_atr"] >= 2):
        stretch /= 2
    consumed = 3 if r.price_move_since_setup > 5 else 2 if r.price_move_since_setup > 3 else 0
    consumed += 3 * (rr is not None and rr < 1.5) + 2 * (r.bars_since_setup_actual > 7)
    extension = max(0, 15 - stretch - consumed)

    return dict(trend=trend, timing=timing, location=location, volume=volume, extension=extension)


def compute_cv5(ia, i: int, r, smc_state=None, swing_label=None, pvt_lb: int = 20) -> dict:
    x = _inputs(ia, i, r, pvt_lb)
    flags = _deterioration(r, x)
    ls_p = _leadership(r, x, swing_label)
    cv_p = _conviction_base(r, x)
    eq_p = _entry_base(r, x)
    cv, eq = sum(cv_p.values()), sum(eq_p.values())
    clip = lambda val: int(max(0, min(100, round(val))))
    # Sub-factors for the breakdown table, on the same scale as their pillar total.
    parts = {f"_cv5_{pillar}_{name}": round(float(v) * scale, 1)
             for pillar, vals, scale in (("ls", ls_p, 1.0), ("cv", cv_p, 100 / 85), ("eq", eq_p, 100 / 75))
             for name, v in vals.items()}
    return {
        **parts,
        "cv5_leadership":        clip(sum(ls_p.values()) - 4 * flags),
        "cv5_deterioration":     flags,
        "cv5_conviction":        clip(cv * 100 / 85),
        "cv5_conviction_sb":     clip(cv + 15 * smc_sweep_break_present(smc_state, "BULLISH")),
        "cv5_conviction_graded": clip(cv + _smc_graded(smc_state)),
        "cv5_entry_quality":     clip(eq * 100 / 75),
        "cv5_entry_quality_smc": clip(eq + _smc_entry(smc_state, x)),
        "cv5_room_r":            None if x["room_r"] is None else round(float(x["room_r"]), 2),
    }
