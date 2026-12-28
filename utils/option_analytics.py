"""utils/option_analytics.py -- pure option maths shared by Index Scalp and DORE. No I/O.

* ONE CLOCK: trading time (252 sessions of 375 minutes). IV is solved on it, theta decays on it and realised
  volatility is measured on it, so they are comparable. IV here therefore differs from a calendar-day IV feed.
* Black-76 on the FORWARD implied by put-call parity (r = 0), so the futures basis does not distort IV.
* First touch and EV: the underlying follows a driftless (martingale) lognormal process with a FORECAST
  volatility; the position is valued where and WHEN each barrier is first hit, and over the whole distribution of
  where it ends when neither is. If forecast vol = IV and there is no spread, EV is zero: a positive EV means only
  that the forecast volatility exceeds the implied. No directional edge is assumed. Not calibrated to outcomes.
IV / vol are decimals per year, years are trading years, theta is per TRADING day, vega per IV point.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from typing import Callable, Optional

import numpy as np

from utils.nse_calendar import is_trading_day

TD_YEAR, SESSION_MIN = 252.0, 375.0
YEAR_MIN = TD_YEAR * SESSION_MIN
_OPEN, _CLOSE = time(9, 15), time(15, 30)


def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


_erf = np.vectorize(math.erf, otypes=[float])


def trading_minutes(start: datetime, end: datetime) -> float:
    """Session minutes between two naive IST datetimes."""
    total, day = 0.0, start.date()
    while day <= end.date():
        if is_trading_day(day):
            lo = max(start, datetime.combine(day, _OPEN))
            hi = min(end, datetime.combine(day, _CLOSE))
            total += max((hi - lo).total_seconds() / 60.0, 0.0)
        day += timedelta(days=1)
    return total


def years_to_expiry(expiry: str, now: datetime) -> Optional[float]:
    """Trading years to the 15:30 IST close of `expiry` (YYYY-MM-DD). None when unparsable or past."""
    try:
        end = datetime.combine(date.fromisoformat(str(expiry)[:10]), _CLOSE)
    except ValueError:
        return None
    y = trading_minutes(now, end) / YEAR_MIN
    return y if y > 0 else None


# -- valuation and Greeks ---------------------------------------------------
def bs_price(forward: float, strike: float, years: float, iv: float, is_call: bool) -> float:
    if years <= 0 or iv <= 0:
        return max(forward - strike, 0.0) if is_call else max(strike - forward, 0.0)
    sd = iv * math.sqrt(years)
    d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
    call = forward * _cdf(d1) - strike * _cdf(d1 - sd)
    return call if is_call else call - forward + strike


def bs_price_vec(forwards: np.ndarray, strike: float, years: float, iv: float, is_call: bool) -> np.ndarray:
    if years <= 0 or iv <= 0:
        return np.maximum(forwards - strike if is_call else strike - forwards, 0.0)
    sd = iv * math.sqrt(years)
    d1 = (np.log(forwards / strike) + 0.5 * sd * sd) / sd
    call = forwards * 0.5 * (1 + _erf(d1 / math.sqrt(2))) - strike * 0.5 * (1 + _erf((d1 - sd) / math.sqrt(2)))
    return call if is_call else call - forwards + strike


def bs_greeks(forward: float, strike: float, years: float, iv: float, is_call: bool) -> dict:
    sd = iv * math.sqrt(years)
    d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return {"delta": _cdf(d1) if is_call else _cdf(d1) - 1.0,
            "gamma": pdf / (forward * sd),
            "theta": -forward * pdf * iv / (2.0 * math.sqrt(years)) / TD_YEAR,
            "vega": forward * pdf * math.sqrt(years) / 100.0}


def implied_forward(quotes: list, spot: float) -> float:
    """Median of K + C - P over the three strikes nearest spot. `quotes` = [(strike, call_mid, put_mid)].
    Falls back to spot when parity is unavailable or implausibly far (> 1.5%) from it."""
    usable = sorted(((k, c, p) for k, c, p in quotes if k and c and p), key=lambda q: abs(q[0] - spot))[:3]
    if not usable:
        return spot
    fwd = sorted(k + c - p for k, c, p in usable)[len(usable) // 2]
    return fwd if abs(fwd / spot - 1.0) <= 0.015 else spot


def implied_vol(price, forward, strike, years, is_call: bool) -> Optional[float]:
    """Bisection. None outside the no-arbitrage range, or when the quote has too little time value to pin IV down."""
    p, f, k, t = _f(price), _f(forward), _f(strike), _f(years)
    if not (p and f and k and t) or min(p, f, k, t) <= 0:
        return None
    lo, hi = 0.005, 5.0
    if not bs_price(f, k, t, lo, is_call) < p < bs_price(f, k, t, hi, is_call):
        return None
    if p - bs_price(f, k, t, 0.0, is_call) < 0.05:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_price(f, k, t, mid, is_call) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def project_premium(market: float, forward: float, new_forward: float, strike: float, years: float, iv: float,
                    is_call: bool, elapsed_years: float, iv_shift_pts: float = 0.0) -> float:
    """Mid premium after the forward moves to `new_forward` and `elapsed_years` of trading time passes."""
    vol = max(iv + iv_shift_pts / 100.0, 0.005)
    change = (bs_price(new_forward, strike, max(years - elapsed_years, 0.0), vol, is_call)
              - bs_price(forward, strike, years, iv, is_call))
    return max(market + change, 0.0)


# -- realised volatility ----------------------------------------------------
def realised_vol_intraday(bars, window: int = 75, halflife: float = 24.0) -> Optional[float]:
    """Annualised (trading clock) EWMA Parkinson volatility of 5-minute bars. Uses each bar's own high-low range,
    so overnight gaps never enter. None with fewer than 20 usable bars."""
    if bars is None or len(bars) < 20:
        return None
    hl = np.log(bars["high"].astype(float) / bars["low"].astype(float)).to_numpy()[-window:]
    hl = hl[np.isfinite(hl)]
    if len(hl) < 20:
        return None
    w = 0.5 ** (np.arange(len(hl))[::-1] / halflife)
    var5 = float(np.sum(w * hl ** 2) / np.sum(w)) / (4.0 * math.log(2.0))
    return math.sqrt(var5 * YEAR_MIN / 5.0) if var5 > 0 else None


def realised_vol_daily(opens, highs, lows, closes, window: int = 20) -> Optional[float]:
    """Annualised volatility of daily bars: Yang-Zhang when opens are given, else close-to-close."""
    try:
        c = np.asarray(closes, float)[-(window + 1):]
        if len(c) < 11:
            return None
        if opens is None or highs is None or lows is None or min(len(opens), len(highs), len(lows)) < len(c):
            var = float(np.var(np.diff(np.log(c)), ddof=1))
        else:
            o, h, l = (np.asarray(x, float)[-len(c):][1:] for x in (opens, highs, lows))
            night, day = np.log(o / c[:-1]), np.log(c[1:] / o)
            u, d = np.log(h / o), np.log(l / o)
            rs = float(np.mean(u * (u - day) + d * (d - day)))
            n = len(o)
            k = 0.34 / (1.34 + (n + 1) / (n - 1))
            var = float(np.var(night, ddof=1)) + k * float(np.var(day, ddof=1)) + (1 - k) * rs
        return math.sqrt(var * TD_YEAR) if var > 0 and math.isfinite(var) else None
    except (TypeError, ValueError):
        return None


# -- first touch ------------------------------------------------------------
def first_touch(forward: float, up_pts: float, down_pts: float, sigma: float, years: float,
                value: Optional[Callable] = None, nodes: int = 160, steps: int = 160) -> Optional[dict]:
    """Crank-Nicolson evolution of the log-price density with absorbing barriers at forward + up_pts and
    forward - down_pts. `value(forwards_array, elapsed_years)` prices the position. Returns P(up first),
    P(down first), P(neither), mean hit times (years) and, with `value`, its expectation at first touch or at
    the horizon."""
    f, a, b, s, t = (_f(x) for x in (forward, up_pts, down_pts, sigma, years))
    if not all((f, a, b, s, t)) or min(f, a, b, s, t) <= 0 or b >= f:
        return None
    sd = s * math.sqrt(t)
    lo, hi = max(math.log1p(-b / f), -6.0 * sd), min(math.log1p(a / f), 6.0 * sd)
    real_lo, real_hi = lo > -6.0 * sd, hi < 6.0 * sd
    dx = (hi - lo) / nodes
    x = lo + dx * np.arange(1, nodes)
    mu = -0.5 * s * s
    ru = s * s / (2 * dx * dx) + mu / (2 * dx)
    rd = s * s / (2 * dx * dx) - mu / (2 * dx)
    n = len(x)
    gen = np.zeros((n, n))                      # forward (Fokker-Planck) generator
    i = np.arange(n)
    gen[i, i] = -(ru + rd)
    gen[i[1:], i[1:] - 1] = ru
    gen[i[:-1], i[:-1] + 1] = rd
    dt = t / steps
    eye = np.eye(n)
    implicit = np.linalg.inv(eye - dt * gen)
    cn = np.linalg.solve(eye - 0.5 * dt * gen, eye + 0.5 * dt * gen)
    p = np.zeros(n)                             # unit mass at x = 0, split between neighbours
    pos = min(max((0.0 - lo) / dx - 1.0, 0.0), n - 1.000001)
    j = int(pos)
    p[j], p[j + 1] = 1 - (pos - j), pos - j
    up = down = t_up = t_down = ev = 0.0
    for step in range(steps):
        new = (implicit if step < 4 else cn) @ p
        mid = new if step < 4 else 0.5 * (p + new)
        fu, fd = dt * ru * mid[-1], dt * rd * mid[0]
        when = (step + 0.5) * dt
        up, down, t_up, t_down = up + fu, down + fd, t_up + fu * when, t_down + fd * when
        if value is not None:
            v = value(np.array([f * math.exp(hi), f * math.exp(lo)]), when)
            ev += fu * float(v[0]) + fd * float(v[1])
        p = new
    if value is not None:
        ev += float(np.sum(p * value(f * np.exp(x), t)))
    if not real_hi:
        up = 0.0
    if not real_lo:
        down = 0.0
    return {"up": max(up, 0.0), "down": max(down, 0.0), "neither": max(1.0 - up - down, 0.0),
            "t_up": t_up / up if up > 1e-9 else t, "t_down": t_down / down if down > 1e-9 else t,
            "ev": ev if value is not None else None}


# ── execution quality (top of book) ──────────────────────────────
def execution_quality(bid, ask, bid_qty=None, ask_qty=None, volume=None, oi=None,
                      order_qty: float = 0.0, require_depth: bool = False) -> dict:
    """Grade A-D for an order of `order_qty` UNITS (lots x lot size), from level 1 of the book (all the option
    chain carries). D = do not trade. With require_depth, an unknown order size or unknown / insufficient size on
    either side is D: entry buys at the ask and the exit must be able to sell at the bid."""
    b, a = _f(bid), _f(ask)
    if not (b and a) or b <= 0 or a < b:
        return {"grade": "D", "spread_pct": None, "notes": ["no usable two-sided quote"], "depth_ok": False}
    spread = (a - b) / ((a + b) / 2.0) * 100.0
    level, notes = (0 if spread <= 0.5 else 1 if spread <= 1.5 else 2 if spread <= 3.0 else 3), []
    bq, aq = _f(bid_qty), _f(ask_qty)
    depth_ok = bool(order_qty and bq and aq and bq >= order_qty and aq >= order_qty)
    if not order_qty:
        notes.append("order size unknown (no lot size)")
    elif bq is None or aq is None:
        notes.append("depth unavailable")
    elif not depth_ok:
        level, notes = level + 1, notes + [f"top of book {min(bq, aq):g} < order {order_qty:g}"]
    if require_depth and not depth_ok:
        level = 3
    if bq is not None and aq is not None:
        if aq <= 0 or bq <= 0:
            level, notes = 3, notes + ["one side of the book is empty"]
        elif (bq - aq) / (bq + aq) < -0.6:
            notes.append("offer-heavy book")
    if _f(volume) == 0:
        level, notes = level + 1, notes + ["no volume today"]
    if _f(oi) == 0:
        level, notes = level + 1, notes + ["no open interest"]
    return {"grade": "ABCD"[min(level, 3)], "spread_pct": round(spread, 2), "notes": notes, "depth_ok": depth_ok}


# ── chain: ATM IV, skew, term structure ──────────────────────────
def _quote(row: dict, leg: str) -> tuple:
    """(bid, ask, ltp) from a DORE strike_premiums row."""
    p = "ce" if leg == "CE" else "pe"
    return _f(row.get(f"{p}_bid")), _f(row.get(f"{p}_ask")), _f(row.get(f"{p}_premium"))


def _mid(row: dict, leg: str) -> Optional[float]:
    bid, ask, ltp = _quote(row, leg)
    return (bid + ask) / 2.0 if bid and ask and ask >= bid > 0 else ltp


def chain_forward(strike_premiums: dict, spot: float) -> float:
    return implied_forward([(k, _mid(r, "CE"), _mid(r, "PE")) for k, r in (strike_premiums or {}).items()], spot)


def chain_iv(strike_premiums: dict, forward: float, years: float, strike: float, leg: str) -> Optional[float]:
    return implied_vol(_mid(strike_premiums.get(strike) or {}, leg), forward, strike, years, leg == "CE")


def atm_iv(strike_premiums: dict, spot: float, years: float) -> Optional[float]:
    if not strike_premiums or not spot:
        return None
    fwd = chain_forward(strike_premiums, spot)
    k = min(strike_premiums, key=lambda s: abs(s - fwd))
    ivs = [v for v in (chain_iv(strike_premiums, fwd, years, k, leg) for leg in ("CE", "PE")) if v]
    return sum(ivs) / len(ivs) if ivs else None


def skew_25d(strike_premiums: dict, spot: float, years: float) -> Optional[float]:
    """25-delta put IV minus 25-delta call IV, in IV points. Positive = downside protection is dearer."""
    found, fwd = {}, chain_forward(strike_premiums, spot)
    for leg in ("CE", "PE"):
        best = None
        for k in strike_premiums or {}:
            iv = chain_iv(strike_premiums, fwd, years, k, leg)
            if iv:
                gap = abs(abs(bs_greeks(fwd, k, years, iv, leg == "CE")["delta"]) - 0.25)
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


# -- strike ranking and debit spreads ---------------------------------------
def evaluate_structure(legs: list, forward: float, direction: str, target: float, stop: float, years: float,
                       horizon_years: float, sigma: float) -> Optional[dict]:
    """Model EV of a long option or debit spread. `legs` = [(+1 | -1, strike, iv, fill_in, mid)]: fill_in is the
    ask paid or bid received now; each exit is at projected mid less that leg's current half spread. `target` /
    `stop` are underlying distances in points, `sigma` the forecast volatility."""
    is_call = direction == "CE"
    debit = sum(side * fill for side, _, _, fill, _ in legs)
    if debit <= 0 or not years:
        return None
    base = [(side, k, iv, mid, abs(fill - mid), bs_price(forward, k, years, iv, is_call))
            for side, k, iv, fill, mid in legs]

    def value(fwds, elapsed):
        total = 0.0
        for side, k, iv, mid, half, now_px in base:
            px = np.maximum(mid + bs_price_vec(fwds, k, max(years - elapsed, 0.0), iv, is_call) - now_px, 0.0)
            total = total + side * px - half
        return total

    horizon = min(horizon_years, years)
    up, down = (target, stop) if is_call else (stop, target)
    res = first_touch(forward, up, down, sigma, horizon, value)
    if res is None:
        return None
    p_t, p_s = (res["up"], res["down"]) if is_call else (res["down"], res["up"])
    t_t, t_s = (res["t_up"], res["t_down"]) if is_call else (res["t_down"], res["t_up"])
    sign = 1.0 if is_call else -1.0
    at = lambda pts, when: float(value(np.array([forward + pts]), when)[0]) - debit
    ev = res["ev"] - debit
    return {"debit": round(debit, 2), "ev": round(ev, 2), "ev_pct": round(ev / debit * 100.0, 2),
            "p_target": round(p_t, 3), "p_stop": round(p_s, 3),
            "gain_at_target": round(at(sign * target, t_t), 2), "loss_at_stop": round(at(-sign * stop, t_s), 2)}


def _leg(strike_premiums, forward, years, strike, leg, side):
    row = strike_premiums.get(strike) or {}
    bid, ask, _ = _quote(row, leg)
    mid, iv = _mid(row, leg), chain_iv(strike_premiums, forward, years, strike, leg)
    if not (iv and mid and bid and ask and bid > 0 and ask >= bid):
        return None
    return (side, strike, iv, ask if side > 0 else bid, mid)


def strike_report(strike_premiums: dict, strike: float, spot: float, direction: str, target: float, stop: float,
                  years: float, horizon_years: float, sigma: float, order_qty: float = 0.0) -> Optional[dict]:
    """Single-option analytics for one DORE candidate: IV, value at ATM IV, execution grade and EV."""
    if not years:
        return None
    fwd = chain_forward(strike_premiums, spot)
    leg = _leg(strike_premiums, fwd, years, strike, direction, 1)
    if leg is None:
        return None
    p = direction.lower()
    row = strike_premiums[strike]
    res = evaluate_structure([leg], fwd, direction, target, stop, years, horizon_years, sigma)
    if res is None:
        return None
    ref_iv = atm_iv(strike_premiums, spot, years)
    fair = bs_price(fwd, strike, years, ref_iv, direction == "CE") if ref_iv else None
    ex = execution_quality(row.get(f"{p}_bid"), row.get(f"{p}_ask"), row.get(f"{p}_bid_qty"),
                           row.get(f"{p}_ask_qty"), row.get(f"{p}_volume"), row.get(f"{p}_oi"), order_qty)
    res.update(strike=strike, iv=round(leg[2] * 100, 2), atm_iv=round(ref_iv * 100, 2) if ref_iv else None,
               realised_vol=round(sigma * 100, 2), fair_atm=round(fair, 2) if fair else None,
               rich_pct=round((leg[4] / fair - 1) * 100, 1) if fair and fair > 0.5 else None,
               exec_grade=ex["grade"], exec_notes=ex["notes"])
    return res


def best_debit_spread(strike_premiums: dict, long_strike: float, spot: float, direction: str, target: float,
                      stop: float, years: float, horizon_years: float, sigma: float,
                      max_width_strikes: int = 6) -> Optional[dict]:
    """Highest-EV% debit vertical with the given long strike, buying at the ask and selling at the bid."""
    if not years:
        return None
    fwd = chain_forward(strike_premiums, spot)
    long_leg = _leg(strike_premiums, fwd, years, long_strike, direction, 1)
    if long_leg is None:
        return None
    further = sorted((k for k in strike_premiums if (k > long_strike if direction == "CE" else k < long_strike)),
                     key=lambda k: abs(k - long_strike))[:max_width_strikes]
    best = None
    for k in further:
        short = _leg(strike_premiums, fwd, years, k, direction, -1)
        if short is None or strike_premiums[k].get(f"{direction.lower()}_oi") == 0:
            continue
        res = evaluate_structure([long_leg, short], fwd, direction, target, stop, years, horizon_years, sigma)
        if res and res["debit"] < abs(k - long_strike) and (best is None or res["ev_pct"] > best["ev_pct"]):
            best = {**res, "long_strike": long_strike, "short_strike": k,
                    "max_profit": round(abs(k - long_strike) - res["debit"], 2)}
    return best
