"""
utils/option_pop.py — probability helpers shared by the DORE engine (5-min
scan) and the DORE live refresh (60s), so both always show the same number.

POP here = probability a LONG option is profitable AT EXPIRY: the underlying
finishes beyond breakeven (strike + premium for CE, strike - premium for PE).
Zero drift, lognormal. It is not the probability of hitting T1/T2 earlier.
"""
from __future__ import annotations

import math
from typing import Optional


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def breakeven_pop(spot: Optional[float], strike: Optional[float], premium: Optional[float],
                  is_call: bool, iv_pct: Optional[float] = None, years: Optional[float] = None,
                  fallback_move: Optional[float] = None) -> Optional[float]:
    """POP in percent, or None when it can't be computed honestly.

    iv_pct is annualised IV (e.g. 32.5) over `years` to expiry. Without both,
    fallback_move is used as the 1-sigma move to expiry, in price units.
    """
    if not spot or not strike or not premium or spot <= 0 or strike <= 0 or premium <= 0:
        return None
    if iv_pct and iv_pct > 0 and years and years > 0:
        sigma = iv_pct / 100.0 * math.sqrt(years)
    elif fallback_move and fallback_move > 0:
        sigma = fallback_move / spot
    else:
        return None
    breakeven = strike + premium if is_call else strike - premium
    if breakeven <= 0:
        return 0.0
    d2 = (math.log(spot / breakeven) - 0.5 * sigma * sigma) / sigma
    return round(100.0 * _norm_cdf(d2 if is_call else -d2), 1)


def probability_itm(spot: float, strike: float, is_call: bool, expected_move: float) -> float:
    """Probability of finishing in the money (a delta proxy, NOT POP).
    Signed distance: ITM strikes read above 50, OTM below."""
    if not expected_move or expected_move <= 0:
        return 50.0
    distance = (strike - spot) if is_call else (spot - strike)
    return max(5.0, min(95.0, 100.0 * (1.0 - _norm_cdf(distance / expected_move))))
