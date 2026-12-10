"""Weekly sector strength for the Leadership pillar (replaces the stock-vs-sector duplicate).

[2026-12-08] Same definition as the Sectors page's weekly RRG (utils.sector_rotation.compute_sector_rrg,
timeframe "W"): the sector's equal-weight index relative to Nifty, resampled to Friday weeks, EWM-smoothed
(span 3), then z-scored to a RS-Ratio (level, window 10 weeks) and RS-Momentum (1-week rate of change,
window 10 weeks), both centred on 100. Here it is evaluated *per daily bar and causally*: bar d sees the
latest weekly point whose Friday label is <= d, i.e. the last COMPLETED week. The value therefore does not
wobble intra-week and a backtest sees exactly what a live scan saw.

strength (0-100) = 50 + 50 * (0.65 * level + 0.35 * momentum), level/momentum = clip((x - 100) / 2, -1, 1).
50 is neutral; a sector leading on both axes by 2+ sigma is 100, lagging on both is 0.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

RS_WINDOW = 10        # weeks, RS-Ratio z-score window (same as the RRG default)
MOM_WINDOW = 10       # weeks, RS-Momentum z-score window
SMOOTH_SPAN = 3       # weeks, EWM span on the relative-strength line
MIN_WEEKS = RS_WINDOW + 2
W_LEVEL, W_MOM = 0.65, 0.35


def _zscore_centered(s: pd.Series, window: int) -> pd.Series:
    sd = s.rolling(window, min_periods=window).std(ddof=0).replace(0.0, np.nan)
    return 100.0 + (s - s.rolling(window, min_periods=window).mean()) / sd


def weekly_sector_rrg_daily(sector_aligned: Optional[pd.Series], bench_aligned: Optional[pd.Series]) -> Optional[pd.DataFrame]:
    """Daily-indexed frame with columns rr (RS-Ratio), rm (RS-Momentum), NaN until enough weeks exist.
    Inputs are the sector benchmark and Nifty already aligned to one DatetimeIndex (the stock's bars).
    Returns None when either input is missing or there are too few weeks."""
    if sector_aligned is None or bench_aligned is None or len(sector_aligned) == 0:
        return None
    idx = sector_aligned.index
    if not isinstance(idx, pd.DatetimeIndex):
        return None
    sec = pd.Series(np.asarray(sector_aligned, dtype=float), index=idx)
    ben = pd.Series(np.asarray(bench_aligned.reindex(idx) if hasattr(bench_aligned, "reindex") else bench_aligned,
                               dtype=float), index=idx)
    ok = sec.notna() & ben.notna() & (sec > 0) & (ben > 0)
    if int(ok.sum()) < MIN_WEEKS * 5:
        return None
    sec_w = sec[ok].resample("W-FRI").last().dropna()
    ben_w = ben[ok].resample("W-FRI").last().dropna()
    common = sec_w.index.intersection(ben_w.index)
    if len(common) < MIN_WEEKS:
        return None
    rs = (100.0 * (sec_w.loc[common] / ben_w.loc[common])).ewm(span=SMOOTH_SPAN, adjust=False).mean()
    weekly = pd.DataFrame({"rr": _zscore_centered(rs, RS_WINDOW),
                           "rm": _zscore_centered(rs.pct_change(1), MOM_WINDOW)}
                          ).replace([np.inf, -np.inf], np.nan)
    if weekly.dropna().empty:
        return None
    # causal daily mapping: latest weekly point with Friday label <= the bar's date
    return weekly.reindex(idx.normalize(), method="ffill").set_axis(idx)


def strength_from_rrg(rr: float, rm: float) -> float:
    """0-100 weekly sector strength from RS-Ratio / RS-Momentum (50 = neutral)."""
    if rr is None or rm is None or not np.isfinite(rr) or not np.isfinite(rm):
        return float("nan")
    level = max(-1.0, min(1.0, (rr - 100.0) / 2.0))
    mom = max(-1.0, min(1.0, (rm - 100.0) / 2.0))
    return 50.0 + 50.0 * (W_LEVEL * level + W_MOM * mom)


# ─── 3-point daily DIRECTION (added 2026-12-10) ─────────────────────────────────────────────────────────────
# The weekly strength above only moves when a week completes, so it is identical Monday to Thursday (Friday's own
# close updates it) -- a sector that spikes or collapses on Tuesday keeps last Friday's score for the rest of
# the week. The DIRECTION below reads the last three completed DAILY RRG trail points of the same sector (same
# maths as the Sectors page's daily RRG: smooth span 5, RS-Ratio z-window 20, RS-Momentum = 5-day ROC z-window
# 10) and asks one question: has the sector been moving up or down across those three points? Leadership then
# shifts the weekly strength by +/- DIR_PTS before applying its ladder, so the score reacts within days without
# replacing the weekly anchor.
#
# The trail score is the UNCLIPPED blend 0.65*(RS-Ratio-100) + 0.35*(RS-Momentum-100), in z-score units (0 =
# neutral). It is deliberately not the 0-100 strength: that is clipped at +/-2 sigma, so a real spike pins it at
# 0 / 100 and the second step reads as "no change". Lagged one bar: bar i sees trail points i-3, i-2, i-1 only
# (never its own, still-forming bar), so a live scan and a backtest read identical values.
#
# Thresholds were calibrated on SYNTHETIC sector-vs-Nifty noise (0.5%/day tracking error, 20 seeds x 2000 bars):
# a pure-noise sector reads "rising" on ~6.5% of days and "falling" on ~6.5%; a 3-day spike of +1.0% / +0.6% /
# +0.4% per day (vs Nifty) is flagged within days 3-4 about 76% / 54% / 39% of the time. The net threshold does
# nearly all the work (the per-step minimum barely matters). Raising DIR_MIN_NET to 1.25 cuts false reads to ~4%
# but also detection to 66% / 44% / 31%. They are knobs, not facts -- re-fit them on the real backfill.
DAILY_SMOOTH_SPAN = 5
DAILY_RS_WINDOW = 20
DAILY_MOM_WINDOW = 10
DAILY_ROC_STEP = 5
DIR_MIN_STEP = 0.30    # each of the two steps must move the trail score by at least this much, same sign
DIR_MIN_NET = 1.00     # ...and the net move over the three points must be at least this much (z-units)
DIR_PTS = 10.0         # strength points the direction adds / removes before the Leadership ladder (~one rung)


def daily_sector_trail(sector_aligned: Optional[pd.Series], bench_aligned: Optional[pd.Series]) -> Optional[pd.DataFrame]:
    """Per-bar daily RRG trail: columns rr, rm (z-score centred on 100) and score = 0.65*(rr-100) + 0.35*(rm-100)
    (unclipped, 0 = neutral). Causal -- the row at bar d uses bars <= d only. NaN until enough history.
    None if inputs are missing / too short."""
    if sector_aligned is None or bench_aligned is None or len(sector_aligned) == 0:
        return None
    idx = sector_aligned.index
    if not isinstance(idx, pd.DatetimeIndex):
        return None
    sec = pd.Series(np.asarray(sector_aligned, dtype=float), index=idx)
    ben = pd.Series(np.asarray(bench_aligned.reindex(idx) if hasattr(bench_aligned, "reindex") else bench_aligned,
                               dtype=float), index=idx)
    ok = sec.notna() & ben.notna() & (sec > 0) & (ben > 0)
    if int(ok.sum()) < DAILY_RS_WINDOW + DAILY_ROC_STEP + DAILY_MOM_WINDOW + 5:
        return None
    rs = (100.0 * (sec[ok] / ben[ok])).ewm(span=DAILY_SMOOTH_SPAN, adjust=False).mean()
    rr = _zscore_centered(rs, DAILY_RS_WINDOW)
    rm = _zscore_centered(rs.pct_change(DAILY_ROC_STEP), DAILY_MOM_WINDOW)
    out = pd.DataFrame({"rr": rr, "rm": rm}).replace([np.inf, -np.inf], np.nan)
    out["score"] = W_LEVEL * (out["rr"] - 100.0) + W_MOM * (out["rm"] - 100.0)
    return out.reindex(idx)


def sector_direction_daily(sector_aligned: Optional[pd.Series], bench_aligned: Optional[pd.Series]) -> Optional[pd.DataFrame]:
    """Per-bar 3-point direction of the sector's daily RRG trail, one bar lagged.
    Columns: dir (+1 rising, -1 falling, 0 flat / mixed / unknown), net (trail-score change across the three
    points), ok (True where all three points exist). Returns None when the trail can't be computed."""
    t = daily_sector_trail(sector_aligned, bench_aligned)
    if t is None:
        return None
    s = t["score"]
    p_new, p_mid, p_old = s.shift(1), s.shift(2), s.shift(3)          # points i-1, i-2, i-3
    step_a, step_b, net = p_mid - p_old, p_new - p_mid, p_new - p_old
    up = (step_a >= DIR_MIN_STEP) & (step_b >= DIR_MIN_STEP) & (net >= DIR_MIN_NET)
    dn = (step_a <= -DIR_MIN_STEP) & (step_b <= -DIR_MIN_STEP) & (net <= -DIR_MIN_NET)
    d = pd.Series(0, index=s.index, dtype=np.int8)
    d[up] = 1
    d[dn] = -1
    ok = p_new.notna() & p_mid.notna() & p_old.notna()
    return pd.DataFrame({"dir": d.where(ok, 0).astype(np.int8), "net": net.where(ok, 0.0).fillna(0.0), "ok": ok})
