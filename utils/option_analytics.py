"""utils/option_analytics.py -- pure option maths shared by Index Scalp and DORE. No I/O.

Everything here is a MODEL: Black-Scholes (r = 0, no dividends) for values and Greeks, driftless Brownian motion
for first-touch probabilities. Nothing is calibrated to outcomes; treat probabilities as relative scores.
IV is in decimals (0.14 = 14%), time in years, Greeks per option unit, theta per calendar day, vega per IV point.
"""
from __future__ import annotations

import math
from datetime import datetime, time
from typing import Optional

YEAR_MIN = 365.0 * 1440.0
ATR_PER_SIGMA = 1.4                 # same ratio as DORE's greeks_atr_to_sigma_ratio default


def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def years_to_expiry(expiry: str, now: datetime) -> Optional[float]:
    """Calendar time to the 15:30 IST close of `expiry` (YYYY-MM-DD). None when unparsable or past."""
    try:
        end = datetime.combine(datetime.strptime(str(expiry)[:10], "%Y-%m-%d").date(), time(15, 30))
    except ValueError:
        return None
    y = (end - now).total_seconds() / 60.0 / YEAR_MIN
    return y if y > 0 else None


# ── valuation and Greeks ─────────────────────────────────────────
def bs_price(spot: float, strike: float, years: float, iv: float, is_call: bool) -> float:
    if years <= 0 or iv <= 0:
        return max(spot - strike, 0.0) if is_call else max(strike - spot, 0.0)
    sd = iv * math.sqrt(years)
    d1 = (math.log(spot / strike) + 0.5 * sd * sd) / sd
    call = spot * _cdf(d1) - strike * _cdf(d1 - sd)
    return call if is_call else call - spot + strike


def bs_greeks(spot: float, strike: float, years: float, iv: float, is_call: bool) -> dict:
    sd = iv * math.sqrt(years)
    d1 = (math.log(spot / strike) + 0.5 * sd * sd) / sd
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return {"delta": _cdf(d1) if is_call else _cdf(d1) - 1.0,
            "gamma": pdf / (spot * sd),
            "theta": -spot * pdf * iv / (2.0 * math.sqrt(years)) / 365.0,
            "vega": spot * pdf * math.sqrt(years) / 100.0}


def implied_vol(price, spot, strike, years, is_call: bool) -> Optional[float]:
    """Bisection. None when the price is at or outside the no-arbitrage range the model can reach."""
    p, s, k, t = _f(price), _f(spot), _f(strike), _f(years)
    if not (p and s and k and t) or min(p, s, k, t) <= 0:
        return None
    lo, hi = 0.005, 5.0
    if not bs_price(s, k, t, lo, is_call) < p < bs_price(s, k, t, hi, is_call):
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_price(s, k, t, mid, is_call) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def project_premium(market: float, spot: float, new_spot: float, strike: float, years: float, iv: float,
                    is_call: bool, elapsed_min: float, iv_shift_pts: float = 0.0) -> float:
    """Premium after the underlying moves to `new_spot` and `elapsed_min` passes: the market premium plus the
    model's full repricing difference (delta, gamma, theta and vega together)."""
    later = max(years - elapsed_min / YEAR_MIN, 0.0)
    vol = max(iv + iv_shift_pts / 100.0, 0.005)
    change = bs_price(new_spot, strike, later, vol, is_call) - bs_price(spot, strike, years, iv, is_call)
    return max(market + change, 0.0)


# ── probability of target before stop ────────────────────────────
def barrier_probabilities(target_dist, stop_dist, sigma: float) -> Optional[dict]:
    """P(target first), P(stop first), P(neither) for driftless Brownian motion. `sigma` is the standard deviation
    of the underlying's move over the whole horizon, in points; distances are positive points."""
    a, b, s = _f(target_dist), _f(stop_dist), _f(sigma)
    if not (a and b and s) or a <= 0 or b <= 0 or s <= 0:
        return None
    width = a + b
    if (s / width) ** 2 < 0.02:                 # barriers many sigmas away: reflection approximation
        up, down = 2.0 * _cdf(-a / s), 2.0 * _cdf(-b / s)
    else:
        def first(dist_from_far):              # P(exit at the barrier `width - dist_from_far` away, within horizon)
            total = dist_from_far / width
            for n in range(1, 200):
                decay = math.exp(-((n * math.pi * s / width) ** 2) / 2.0)
                total += (2.0 / math.pi) * ((-1) ** n / n) * math.sin(n * math.pi * dist_from_far / width) * decay
                if decay < 1e-12:
                    break
            return total
        up, down = first(b), first(a)
    up, down = min(max(up, 0.0), 1.0), min(max(down, 0.0), 1.0)
    return {"target": up, "stop": down, "neither": max(1.0 - up - down, 0.0)}


# ── execution quality (top of book) ──────────────────────────────
def execution_quality(bid, ask, bid_qty=None, ask_qty=None, volume=None, oi=None,
                      order_qty: float = 0.0) -> dict:
    """Grade A-D from spread, top-of-book size, traded volume and OI. D = do not trade. Only level 1 of the book
    is available from the option chain; unavailable fields are reported, never assumed good or bad."""
    b, a = _f(bid), _f(ask)
    if not (b and a) or b <= 0 or a < b:
        return {"grade": "D", "spread_pct": None, "notes": ["no usable two-sided quote"]}
    spread = (a - b) / ((a + b) / 2.0) * 100.0
    level, notes = (0 if spread <= 0.5 else 1 if spread <= 1.5 else 2 if spread <= 3.0 else 3), []
    bq, aq = _f(bid_qty), _f(ask_qty)
    if bq is None or aq is None:
        notes.append("depth unavailable")
    else:
        if aq <= 0 or bq <= 0:
            level, notes = 3, notes + ["one side of the book is empty"]
        elif order_qty and (aq < order_qty or bq < order_qty):
            level, notes = level + 1, notes + ["order is larger than the top of book"]
        if bq + aq > 0:
            imbalance = (bq - aq) / (bq + aq)
            if imbalance < -0.6:
                notes.append("offer-heavy book")
    if _f(volume) == 0:
        level, notes = level + 1, notes + ["no volume today"]
    if _f(oi) == 0:
        level, notes = level + 1, notes + ["no open interest"]
    return {"grade": "ABCD"[min(level, 3)], "spread_pct": round(spread, 2), "notes": notes}


# ── chain: ATM IV, skew, term structure ──────────────────────────
def _quote(row: dict, leg: str) -> tuple:
    """(bid, ask, ltp) from a DORE strike_premiums row."""
    p = "ce" if leg == "CE" else "pe"
    return _f(row.get(f"{p}_bid")), _f(row.get(f"{p}_ask")), _f(row.get(f"{p}_premium"))


def _mid(row: dict, leg: str) -> Optional[float]:
    bid, ask, ltp = _quote(row, leg)
    return (bid + ask) / 2.0 if bid and ask and ask >= bid > 0 else ltp


def chain_iv(strike_premiums: dict, spot: float, years: float, strike: float, leg: str) -> Optional[float]:
    return implied_vol(_mid(strike_premiums.get(strike) or {}, leg), spot, strike, years, leg == "CE")


def atm_iv(strike_premiums: dict, spot: float, years: float) -> Optional[float]:
    if not strike_premiums or not spot:
        return None
    k = min(strike_premiums, key=lambda s: abs(s - spot))
    ivs = [v for v in (chain_iv(strike_premiums, spot, years, k, leg) for leg in ("CE", "PE")) if v]
    return sum(ivs) / len(ivs) if ivs else None


def skew_25d(strike_premiums: dict, spot: float, years: float) -> Optional[float]:
    """25-delta put IV minus 25-delta call IV, in IV points. Positive = downside protection is dearer."""
    found = {}
    for leg in ("CE", "PE"):
        best = None
        for k in strike_premiums or {}:
            iv = chain_iv(strike_premiums, spot, years, k, leg)
            if iv:
                gap = abs(abs(bs_greeks(spot, k, years, iv, leg == "CE")["delta"]) - 0.25)
                if gap <= 0.10 and (best is None or gap < best[0]):
                    best = (gap, iv)
        if best is None:
            return None
        found[leg] = best[1]
    return round((found["PE"] - found["CE"]) * 100.0, 2)


def term_structure(near_iv: Optional[float], next_iv: Optional[float]) -> Optional[dict]:
    if not (near_iv and next_iv):
        return None
    slope = (next_iv - near_iv) * 100.0
    shape = "inverted" if slope < -0.5 else "upward" if slope > 0.5 else "flat"
    return {"near_iv": round(near_iv * 100, 2), "next_iv": round(next_iv * 100, 2),
            "slope_pts": round(slope, 2), "shape": shape}


# ── Greek-aware strike ranking and debit spreads ─────────────────
def evaluate_structure(legs: list, spot: float, direction: str, target: float, stop: float, years: float,
                       hold_days: float, sigma_day: float) -> Optional[dict]:
    """Model expected value of a long option or debit spread. `legs` = [(+1 | -1, strike, iv, fill_in, mid)]:
    fill_in is the price paid (ask) or received (bid) now; exits are valued at mid minus the same half spread.
    Target / stop are underlying levels, assumed reached half way through the hold."""
    probs = barrier_probabilities(abs(target - spot), abs(spot - stop), sigma_day * math.sqrt(hold_days))
    if probs is None or not years:
        return None
    is_call = direction == "CE"
    mins = hold_days * 1440.0
    debit = sum(side * fill for side, _, _, fill, _ in legs)
    if debit <= 0:
        return None

    def value(at_spot, elapsed):
        return sum(side * project_premium(mid, spot, at_spot, k, years, iv, is_call, elapsed)
                   - abs(fill - mid) for side, k, iv, fill, mid in legs)

    pnl = {"target": value(target, mins / 2) - debit, "stop": value(stop, mins / 2) - debit,
           "neither": value(spot, mins) - debit}
    ev = sum(probs[k] * pnl[k] for k in probs)
    return {"debit": round(debit, 2), "ev": round(ev, 2), "ev_pct": round(ev / debit * 100.0, 2),
            "p_target": round(probs["target"], 3), "p_stop": round(probs["stop"], 3),
            "gain_at_target": round(pnl["target"], 2), "loss_at_stop": round(pnl["stop"], 2)}


def _leg(strike_premiums, spot, years, strike, leg, side):
    row = strike_premiums.get(strike) or {}
    bid, ask, _ = _quote(row, leg)
    mid, iv = _mid(row, leg), chain_iv(strike_premiums, spot, years, strike, leg)
    if not (iv and mid and bid and ask and bid > 0 and ask >= bid):
        return None
    return (side, strike, iv, ask if side > 0 else bid, mid)


def strike_report(strike_premiums: dict, strike: float, spot: float, direction: str, target: float, stop: float,
                  years: float, hold_days: float, sigma_day: float, order_qty: float = 0.0) -> Optional[dict]:
    """Single-option analytics for one DORE candidate: IV, fair value at ATM IV, execution grade and EV."""
    leg = _leg(strike_premiums, spot, years, strike, direction, 1) if years else None
    if leg is None:
        return None
    p = direction.lower()
    row = strike_premiums[strike]
    res = evaluate_structure([leg], spot, direction, target, stop, years, hold_days, sigma_day)
    if res is None:
        return None
    ref_iv = atm_iv(strike_premiums, spot, years)
    fair = bs_price(spot, strike, years, ref_iv, direction == "CE") if ref_iv else None
    ex = execution_quality(row.get(f"{p}_bid"), row.get(f"{p}_ask"), row.get(f"{p}_bid_qty"),
                           row.get(f"{p}_ask_qty"), row.get(f"{p}_volume"), row.get(f"{p}_oi"), order_qty)
    res.update(strike=strike, iv=round(leg[2] * 100, 2), atm_iv=round(ref_iv * 100, 2) if ref_iv else None,
               fair_atm=round(fair, 2) if fair else None,
               rich_pct=round((leg[4] / fair - 1) * 100, 1) if fair and fair > 0.5 else None,
               exec_grade=ex["grade"], exec_notes=ex["notes"])
    return res


def best_debit_spread(strike_premiums: dict, long_strike: float, spot: float, direction: str, target: float,
                      stop: float, years: float, hold_days: float, sigma_day: float,
                      max_width_strikes: int = 8) -> Optional[dict]:
    """Highest-EV% debit vertical with the given long strike, buying at the ask and selling at the bid."""
    long_leg = _leg(strike_premiums, spot, years, long_strike, direction, 1) if years else None
    if long_leg is None:
        return None
    further = sorted((k for k in strike_premiums if (k > long_strike if direction == "CE" else k < long_strike)),
                     key=lambda k: abs(k - long_strike))[:max_width_strikes]
    best = None
    for k in further:
        short = _leg(strike_premiums, spot, years, k, direction, -1)
        if short is None or (strike_premiums[k].get(f"{direction.lower()}_oi") == 0):
            continue
        res = evaluate_structure([long_leg, short], spot, direction, target, stop, years, hold_days, sigma_day)
        if res and res["debit"] < abs(k - long_strike) and (best is None or res["ev_pct"] > best["ev_pct"]):
            best = {**res, "long_strike": long_strike, "short_strike": k,
                    "max_profit": round(abs(k - long_strike) - res["debit"], 2)}
    return best
