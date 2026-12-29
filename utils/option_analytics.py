"""utils/option_analytics.py -- pure option maths shared by Index Scalp and DORE. No I/O.

* ONE CLOCK: trading time (252 sessions of 375 minutes). IV is solved on it, theta decays on it and realised
  volatility is measured on it, so they are comparable. IV here therefore differs from a calendar-day IV feed.
* Black-76 on the FORWARD implied by put-call parity (r = 0), so the futures basis does not distort IV.
* First touch and EV: the underlying follows a driftless (martingale) lognormal process with a FORECAST
  volatility; the position is valued where and WHEN each barrier is first hit, and over the whole distribution of
  where it ends when neither is. If forecast vol = IV and there is no spread, EV is zero: a positive EV means only
  that the forecast volatility exceeds the implied. No directional edge is assumed. Not calibrated to outcomes.
IV / vol are decimals per year, years are trading years, theta is per TRADING day, vega per IV point.

CONVENTIONS (V3 -- stated once, relied on everywhere; none of the V2 conventions was changed)
  time        trading years: 1 year = TD_YEAR (252) sessions x SESSION_MIN (375) minutes. A holding period given in SESSIONS
              converts as sessions / TD_YEAR (sessions_to_years). Calendar days are never divided by 365 and then used on this
              clock. DoreOptionsSettings.greeks_scenario_hold_days is CALENDAR days and belongs to the older Greek scenario
              (Upstox theta is per calendar day); the analytics here use option_analytics_hold_sessions (trading sessions).
  forward     Black-76 on the parity forward F = K + C - P (r = 0, dividends implicit in F). The Greeks are with respect to F;
              spot and F differ by the basis, which callers keep separate (see forward_from_spot).
  vol         annualised on the trading clock, decimals (0.13 = 13%). IV is solved on that clock, so it is not the calendar-day IV
              a vendor shows. "IV point" = 0.01 of volatility; vega is per IV point; theta per trading day; gamma per index point.
  rates       r = 0. For options of days to weeks the discount factor is within ~0.1% of 1; an explicit r would move IV by far
              less than the bid-ask spread. Dividends enter only through the parity forward. Not modelled: early exercise
              (stock options here are European-style cash-settled / the models are used before expiry).
  volatility  three distinct things are kept apart: REALISED (history), IMPLIED (the market's price) and FORECAST (what the model
              uses for the future path; forecast_vol). Realised is never silently used as the forecast.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Callable, Optional, Sequence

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


def sessions_to_years(sessions: float) -> float:
    """Trading years in `sessions` trading sessions: sessions / TD_YEAR. The one conversion for holding periods given in
    sessions. Never use calendar days / 365 on the trading clock."""
    s = _f(sessions)
    if s is None or s < 0:
        raise ValueError(f"sessions must be a finite number >= 0, got {sessions!r}")
    return s / TD_YEAR


def forward_from_spot(spot: float, basis: float) -> float:
    """Forward = spot + basis (basis in index points, from parity). Spot and forward are different quantities."""
    return float(spot) + float(basis)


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


# -- forecast volatility -----------------------------------------------------
@dataclass(frozen=True)
class VolForecastConfig:
    """How the volatility used for the FUTURE path is built. Realised, implied and forecast are three different numbers.

    forecast^2 = w_realised * realised^2 + w_implied * implied^2   (a variance blend; all vols annualised on the trading
    clock, decimals). Weights are renormalised if one input is missing; with only one input that input is used and flagged.
    Near expiry (<= near_expiry_sessions of trading time left) a 20-day realised window says little about the last session,
    so the implied weight rises to near_expiry_w_implied; if implied cannot be solved there, realised is used and flagged.
    The defaults are a STARTING POINT meant to be tuned by walk-forward testing (walk_forward_blend), not calibrated values."""
    w_realised: float = 0.40
    w_implied: float = 0.60
    horizon_sessions: float = 2.0
    near_expiry_sessions: float = 1.0
    near_expiry_w_implied: float = 0.85
    min_vol: float = 0.05
    max_vol: float = 1.50


def forecast_vol(realised, implied, years_to_expiry: float, cfg: VolForecastConfig = VolForecastConfig()) -> Optional[dict]:
    """Forecast volatility for the hold horizon, from information available NOW (no future data enters). None when neither
    a realised nor an implied volatility is usable. Returns {sigma, realised, implied, w_realised, w_implied, source, flags}."""
    rv, iv = _f(realised), _f(implied)
    rv = rv if rv and rv > 0 else None
    iv = iv if iv and iv > 0 else None
    flags = []
    if rv is None and iv is None:
        return None
    yrs = _f(years_to_expiry)
    near = bool(yrs is not None and yrs <= cfg.near_expiry_sessions / TD_YEAR)
    if rv is not None and iv is not None:
        wr, wi = cfg.w_realised, cfg.w_implied
        if near:
            wi, wr = cfg.near_expiry_w_implied, 1.0 - cfg.near_expiry_w_implied
            flags.append("near_expiry: implied weight raised")
        tot = wr + wi
        wr, wi = wr / tot, wi / tot
        var, source = wr * rv * rv + wi * iv * iv, "blend"
    elif rv is not None:
        wr, wi, var, source = 1.0, 0.0, rv * rv, "realised_only"
        flags.append("no implied volatility: forecast is realised only" + (" (near expiry)" if near else ""))
    else:
        wr, wi, var, source = 0.0, 1.0, iv * iv, "implied_only"
        flags.append("no realised volatility: forecast is implied only")
    sigma = math.sqrt(var)
    clamped = min(max(sigma, cfg.min_vol), cfg.max_vol)
    if clamped != sigma:
        flags.append(f"clamped to [{cfg.min_vol:g}, {cfg.max_vol:g}]")
    return {"sigma": clamped, "realised": rv, "implied": iv, "w_realised": wr, "w_implied": wi, "source": source,
            "near_expiry": near, "horizon_years": sessions_to_years(cfg.horizon_sessions), "flags": flags}


def describe_forecast(an: dict) -> str:
    """Plain label for how a stored forecast volatility was built, so it is never read as a fitted forecast."""
    source = an.get("vol_source")
    if source == "implied_only":
        return "implied only (no realised vol)"
    if source == "realised_only":
        return "realised only (no implied vol)"
    w = an.get("vol_weights")
    if source != "blend" or not w:
        return "method not recorded"
    near = ", near expiry" if an.get("vol_near_expiry") else ""
    return f"untuned blend {w[0]:.0%} realised / {w[1]:.0%} implied{near}"


def walk_forward_blend(rows: Sequence[dict], grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0), min_train: int = 30,
                       outcome_lag: int = 1) -> dict:
    """Walk-forward check of the realised/implied blend weight. `rows` are chronological dicts
    {"rv", "iv", "future_rv"}: the volatility known at row t and the realised volatility of the horizon AFTER t.
    The outcome of row s only becomes known at row s + outcome_lag, so predicting row t trains on rows s <= t - outcome_lag
    only. For every t >= min_train it picks the weight on realised variance that minimised the squared error on that
    training set, forecasts row t with it, and the function reports out-of-sample RMSE for the walk-forward blend, for
    realised-only and for implied-only. Use it to tune VolForecastConfig; nothing here sees the future."""
    preds, errs = [], {"walk_forward": [], "realised_only": [], "implied_only": []}
    for t in range(min_train, len(rows)):
        train = [r for r in rows[:max(t - outcome_lag + 1, 0)] if all(_f(r.get(k)) for k in ("rv", "iv", "future_rv"))]
        cur = rows[t]
        if len(train) < 5 or not all(_f(cur.get(k)) for k in ("rv", "iv", "future_rv")):
            continue
        def sse(w):
            return sum((math.sqrt(w * r["rv"] ** 2 + (1 - w) * r["iv"] ** 2) - r["future_rv"]) ** 2 for r in train)
        w = min(grid, key=sse)
        f = math.sqrt(w * cur["rv"] ** 2 + (1 - w) * cur["iv"] ** 2)
        preds.append({"t": t, "w_realised": w, "forecast": f, "actual": cur["future_rv"]})
        errs["walk_forward"].append((f - cur["future_rv"]) ** 2)
        errs["realised_only"].append((cur["rv"] - cur["future_rv"]) ** 2)
        errs["implied_only"].append((cur["iv"] - cur["future_rv"]) ** 2)
    rmse = {k: (math.sqrt(sum(v) / len(v)) if v else None) for k, v in errs.items()}
    return {"n": len(preds), "rmse": rmse, "predictions": preds,
            "status": "ok" if preds else "insufficient history for a walk-forward test"}


# -- first touch ------------------------------------------------------------
def first_touch(forward: float, up_pts: float, down_pts: float, sigma: float, years: float,
                value: Optional[Callable] = None, nodes: int = 160, steps: int = 160, detail: bool = False) -> Optional[dict]:
    """Crank-Nicolson evolution of the log-price density with absorbing barriers at forward + up_pts and
    forward - down_pts. `value(forwards_array, elapsed_years)` prices the position. Returns P(up first),
    P(down first), P(neither), mean hit times (years) and, with `value`, its expectation at first touch or at
    the horizon.

    The process is the martingale dX = -s^2/2 dt + s dW on X = ln(F_t/F_0), discretised as a continuous-time Markov chain whose
    generator conserves probability exactly: up + down + sum(final density) = 1 (up/down accumulate the flux into the barrier
    nodes). Validated against an exact eigenfunction series, an exact matrix exponential of the lattice and an independent
    Monte Carlo (tests/test_option_analytics_v3_math.py); error falls ~4x per doubling of nodes (second order).

    BOUNDARY TREATMENT: the grid spans the barriers, truncated at +/-6 sigma*sqrt(T). A barrier further than that is "outside the
    grid": its hit probability is below ~1e-8, up/down are reported as 0, and `up_in_grid` / `down_in_grid` say so. Mass that
    reaches a truncation edge is valued there and counted as `neither` (it did not touch a real barrier); `edge_mass` reports it.

    With `value`, the result also carries the expectation CONDITIONAL on each outcome (ev_up / ev_down / ev_neither) so that
    ev = up*ev_up + down*ev_down + neither*ev_neither. With detail=True it also returns the terminal distribution of the
    paths that touched neither barrier, CONDITIONED on that survival (pmf sums to 1)."""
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
    ev_up_mass = ev_down_mass = 0.0
    for step in range(steps):
        new = (implicit if step < 4 else cn) @ p
        mid = new if step < 4 else 0.5 * (p + new)
        fu, fd = dt * ru * mid[-1], dt * rd * mid[0]
        when = (step + 0.5) * dt
        up, down, t_up, t_down = up + fu, down + fd, t_up + fu * when, t_down + fd * when
        if value is not None:
            v = value(np.array([f * math.exp(hi), f * math.exp(lo)]), when)
            ev += fu * float(v[0]) + fd * float(v[1])
            ev_up_mass += fu * float(v[0])
            ev_down_mass += fd * float(v[1])
        p = new
    survive = float(np.sum(p))
    terminal_prices = f * np.exp(x)
    ev_neither_mass = float(np.sum(p * value(terminal_prices, t))) if value is not None else 0.0
    if value is not None:
        ev += ev_neither_mass
    edge_up = 0.0 if real_hi else up
    edge_down = 0.0 if real_lo else down
    if not real_hi:                    # mass that reached a truncation edge did not touch a real barrier: it is "neither"
        up, ev_neither_mass, ev_up_mass = 0.0, ev_neither_mass + ev_up_mass, 0.0
    if not real_lo:
        down, ev_neither_mass, ev_down_mass = 0.0, ev_neither_mass + ev_down_mass, 0.0
    neither = max(1.0 - up - down, 0.0)
    out = {"up": max(up, 0.0), "down": max(down, 0.0), "neither": neither,
           "t_up": t_up / up if up > 1e-9 else t, "t_down": t_down / down if down > 1e-9 else t,
           "ev": ev if value is not None else None,
           "up_in_grid": bool(real_hi), "down_in_grid": bool(real_lo), "edge_mass": edge_up + edge_down,
           "conservation_error": abs((up + edge_up) + (down + edge_down) + survive - 1.0)}
    if value is not None:
        out.update(ev_up=ev_up_mass / up if up > 1e-9 else None, ev_down=ev_down_mass / down if down > 1e-9 else None,
                   ev_neither=ev_neither_mass / neither if neither > 1e-9 else None)
    if detail and survive > 1e-12:
        out["terminal"] = {"prices": terminal_prices, "pmf": p / survive, "survival": survive}
    return out


# ── execution quality (top of book) ──────────────────────────────
DEPTH_BASIS_L1 = "level1_top_of_book"
DEPTH_NOTE_L1 = ("Top-of-book (Level-1) check only: the option chain carries the best bid/ask and their sizes, not the order "
                 "book. It says whether the first level could take the order, not what a market order would actually fill at.")


def execution_quality(bid, ask, bid_qty=None, ask_qty=None, volume=None, oi=None,
                      order_qty: float = 0.0, require_depth: bool = False) -> dict:
    """Grade A-D for an order of `order_qty` UNITS (lots x lot size), from LEVEL 1 of the book (all the option chain
    carries; this is NOT a depth simulation -- see execution_estimate for that). D = do not trade. With require_depth, an
    unknown order size or unknown / insufficient size on either side is D: entry buys at the ask and the exit must be able
    to sell at the bid. The result is labelled `basis` / `depth_note` so no caller can present it as more than it is."""
    b, a = _f(bid), _f(ask)
    if not (b and a) or b <= 0 or a < b:
        return {"grade": "D", "spread_pct": None, "notes": ["no usable two-sided quote"], "depth_ok": False,
                "basis": DEPTH_BASIS_L1, "depth_note": DEPTH_NOTE_L1}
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
    return {"grade": "ABCD"[min(level, 3)], "spread_pct": round(spread, 2), "notes": notes, "depth_ok": depth_ok,
            "basis": DEPTH_BASIS_L1, "depth_note": DEPTH_NOTE_L1}


def _walk_book(levels, qty: float, buying: bool):
    """Quantity-weighted price of `qty` units against `levels` [(price, size), ...] best first. Returns
    (vwap or None, filled_qty, worst_price). Unfilled remainder is NOT priced here."""
    got, cost, worst = 0.0, 0.0, None
    for px, sz in levels:
        px, sz = _f(px), _f(sz)
        if px is None or sz is None or px <= 0 or sz <= 0:
            continue
        take = min(sz, qty - got)
        got += take
        cost += take * px
        worst = px
        if got >= qty - 1e-9:
            break
    return (cost / got if got else None), got, worst


def execution_estimate(bid, ask, order_qty: float, bid_levels=None, ask_levels=None, bid_qty=None, ask_qty=None,
                       round_trip_cost_per_unit: float = 0.0, overflow_spreads: float = 1.0) -> dict:
    """Expected entry and exit prices, slippage and friction for an order of `order_qty` UNITS.

    * With multi-level depth (`ask_levels` / `bid_levels`, best first) the entry price is the quantity-weighted price of buying
      against the asks and the exit price that of selling into the bids: depth_basis = "multi_level".
    * With only the top of the book (everything the option chain gives) depth_basis = "level1_top_of_book". Units beyond the first
      level cannot be priced from data we do not have: they are ASSUMED to fill `overflow_spreads` spreads worse than the touch
      price. That is a stated penalty, not a simulation, and `fill_confidence` is "top_of_book_only".
    * Any quantity the visible book cannot absorb at all is `unfilled_*` and priced at the worst visible level plus the same
      penalty, so insufficient liquidity always costs money.
    `round_trip_cost_per_unit` is charges per unit (brokerage, STT, ...); the half-spread already inside buying the ask and selling
    the bid is NOT in `friction_per_unit` (it is in the model EV already); friction = extra slippage + charges."""
    b, a, q = _f(bid), _f(ask), _f(order_qty)
    if not (b and a and q and q > 0) or b <= 0 or a < b:
        return {"ok": False, "reason": "no usable two-sided quote or order size", "depth_basis": DEPTH_BASIS_L1,
                "fill_confidence": "none"}
    spread = a - b
    multi = bool(ask_levels) and bool(bid_levels)
    a_lv = list(ask_levels) if multi else [(a, ask_qty)] if _f(ask_qty) else []
    b_lv = list(bid_levels) if multi else [(b, bid_qty)] if _f(bid_qty) else []
    pen = max(float(overflow_spreads), 0.0) * spread
    notes = []

    def side(levels, touch, buying):
        vwap, got, worst = _walk_book(levels, q, buying)
        sign = 1.0 if buying else -1.0
        if vwap is None:                                  # no size known at all: price the whole order at touch + penalty
            return touch + sign * pen, 0.0, q, "touch size unknown"
        extra = q - got
        if extra > 1e-9:
            tail = (worst if multi else touch) + sign * pen
            vwap = (vwap * got + tail * extra) / q
        return vwap, got, max(extra, 0.0), None

    entry, got_in, short_in, n1 = side(a_lv, a, True)
    exit_, got_out, short_out, n2 = side(b_lv, b, False)
    notes += [n for n in (n1, n2) if n]
    if short_in > 1e-9:
        notes.append(f"entry: visible book covers {got_in:g} of {q:g} units")
    if short_out > 1e-9:
        notes.append(f"exit: visible book covers {got_out:g} of {q:g} units")
    slip_in, slip_out = entry - a, b - exit_
    return {"ok": True, "order_qty": q, "depth_basis": "multi_level" if multi else DEPTH_BASIS_L1,
            "fill_confidence": "book_walk" if multi else "top_of_book_only",
            "entry_price": entry, "exit_price": exit_, "slippage_entry": slip_in, "slippage_exit": slip_out,
            "round_trip_cost_per_unit": float(round_trip_cost_per_unit),
            "friction_per_unit": max(slip_in, 0.0) + max(slip_out, 0.0) + float(round_trip_cost_per_unit),
            "unfilled_entry": short_in, "unfilled_exit": short_out, "liquidity_penalty_applied": bool(short_in or short_out),
            "spread": spread, "notes": notes,
            "label": ("multi-level book walk" if multi else
                      "Top-of-book (Level-1) estimate; units beyond the first level carry an assumed penalty -- not a full execution simulation")}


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
                       horizon_years: float, sigma: float, friction: float = 0.0, iv_shift_pts: float = 0.0,
                       detail: bool = False) -> Optional[dict]:
    """Model EV of a long option or debit spread. `legs` = [(+1 | -1, strike, iv, fill_in, mid)]: fill_in is the
    ask paid or bid received now; each exit is at projected mid less that leg's current half spread. `target` /
    `stop` are underlying distances in points, `sigma` the forecast volatility.

    `friction` (per unit, >= 0) is subtracted from EVERY outcome: extra slippage beyond the touch plus round-trip charges
    (execution_estimate().friction_per_unit). `iv_shift_pts` re-prices every later valuation at IV + shift (a stated scenario:
    the model otherwise holds IV at today's level). Both default to 0 so existing results are unchanged. The result carries the
    outcome decomposition (p_neither, ev_*_pct conditional on each outcome) so the terminal distribution is not hidden in one
    number; detail=True adds the survival-conditioned terminal distribution of the paths that touched neither barrier."""
    is_call = direction == "CE"
    debit = sum(side * fill for side, _, _, fill, _ in legs)
    if debit <= 0 or not years:
        return None
    base = [(side, k, iv, mid, abs(fill - mid), bs_price(forward, k, years, iv, is_call))
            for side, k, iv, fill, mid in legs]

    shift = float(iv_shift_pts) / 100.0

    def value(fwds, elapsed):
        total = 0.0
        for side, k, iv, mid, half, now_px in base:
            vol = max(iv + shift, 0.005)
            px = np.maximum(mid + bs_price_vec(fwds, k, max(years - elapsed, 0.0), vol, is_call) - now_px, 0.0)
            total = total + side * px - half
        return total

    horizon = min(horizon_years, years)
    up, down = (target, stop) if is_call else (stop, target)
    res = first_touch(forward, up, down, sigma, horizon, value, detail=detail)
    if res is None:
        return None
    p_t, p_s = (res["up"], res["down"]) if is_call else (res["down"], res["up"])
    t_t, t_s = (res["t_up"], res["t_down"]) if is_call else (res["t_down"], res["t_up"])
    sign = 1.0 if is_call else -1.0
    at = lambda pts, when: float(value(np.array([forward + pts]), when)[0]) - debit
    friction = max(float(friction or 0.0), 0.0)
    ev = res["ev"] - debit - friction
    ev_t, ev_s = ((res["ev_up"], res["ev_down"]) if is_call else (res["ev_down"], res["ev_up"]))
    pct = lambda v: None if v is None else round((v - debit - friction) / debit * 100.0, 2)
    out = {"debit": round(debit, 2), "ev": round(ev, 2), "ev_pct": round(ev / debit * 100.0, 2),
           "p_target": round(p_t, 3), "p_stop": round(p_s, 3), "p_neither": round(res["neither"], 3),
           "ev_target_pct": pct(ev_t), "ev_stop_pct": pct(ev_s), "ev_neither_pct": pct(res["ev_neither"]),
           "friction": round(friction, 3), "iv_shift_pts": float(iv_shift_pts),
           "barriers_in_grid": bool(res["up_in_grid"] and res["down_in_grid"]),
           "gain_at_target": round(at(sign * target, t_t), 2), "loss_at_stop": round(at(-sign * stop, t_s), 2)}
    if detail and "terminal" in res:
        out["terminal"] = res["terminal"]
    return out


def _leg(strike_premiums, forward, years, strike, leg, side):
    row = strike_premiums.get(strike) or {}
    bid, ask, _ = _quote(row, leg)
    mid, iv = _mid(row, leg), chain_iv(strike_premiums, forward, years, strike, leg)
    if not (iv and mid and bid and ask and bid > 0 and ask >= bid):
        return None
    return (side, strike, iv, ask if side > 0 else bid, mid)


def strike_report(strike_premiums: dict, strike: float, spot: float, direction: str, target: float, stop: float,
                  years: float, horizon_years: float, sigma: float, order_qty: float = 0.0,
                  cost_per_unit: float = 0.0, depth: Optional[dict] = None,
                  realised: Optional[float] = None) -> Optional[dict]:
    """Single-option analytics for one DORE candidate: IV, value at ATM IV, execution (Level-1 grade AND a quantity-aware
    estimate) and EV net of the estimated friction. `depth` = {"bid_levels": [...], "ask_levels": [...]} when a multi-level
    book is available; the option chain alone gives Level-1 only, and the report says which it used."""
    if not years:
        return None
    fwd = chain_forward(strike_premiums, spot)
    leg = _leg(strike_premiums, fwd, years, strike, direction, 1)
    if leg is None:
        return None
    p = direction.lower()
    row = strike_premiums[strike]
    ex = execution_quality(row.get(f"{p}_bid"), row.get(f"{p}_ask"), row.get(f"{p}_bid_qty"),
                           row.get(f"{p}_ask_qty"), row.get(f"{p}_volume"), row.get(f"{p}_oi"), order_qty)
    est = execution_estimate(row.get(f"{p}_bid"), row.get(f"{p}_ask"), order_qty,
                             bid_levels=(depth or {}).get("bid_levels"), ask_levels=(depth or {}).get("ask_levels"),
                             bid_qty=row.get(f"{p}_bid_qty"), ask_qty=row.get(f"{p}_ask_qty"),
                             round_trip_cost_per_unit=cost_per_unit) if order_qty else {"ok": False}
    friction = est["friction_per_unit"] if est.get("ok") else 0.0
    res = evaluate_structure([leg], fwd, direction, target, stop, years, horizon_years, sigma, friction=friction)
    if res is None:
        return None
    ref_iv = atm_iv(strike_premiums, spot, years)
    fair = bs_price(fwd, strike, years, ref_iv, direction == "CE") if ref_iv else None
    res.update(strike=strike, iv=round(leg[2] * 100, 2), atm_iv=round(ref_iv * 100, 2) if ref_iv else None,
               # three separate numbers, in percent. `sigma` is the FORECAST; `realised` is history (None if not supplied)
               implied_vol=round(leg[2] * 100, 2), forecast_vol=round(sigma * 100, 2),
               realised_vol=round(realised * 100, 2) if realised else None,
               fair_atm=round(fair, 2) if fair else None,
               rich_pct=round((leg[4] / fair - 1) * 100, 1) if fair and fair > 0.5 else None,
               exec_grade=ex["grade"], exec_notes=ex["notes"], exec_basis=ex["basis"], exec_depth_ok=ex["depth_ok"],
               exec_estimate=est if est.get("ok") else None)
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
