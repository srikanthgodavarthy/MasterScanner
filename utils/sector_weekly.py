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
