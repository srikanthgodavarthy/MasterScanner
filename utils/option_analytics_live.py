"""utils/option_analytics_live.py -- on-demand analytics for open DORE / Index Scalp plans (network I/O here only).
Called from a button, so it adds no calls to any refresh loop: per underlying 1 contract list + up to 2 chains."""
from __future__ import annotations

import logging
import math
from datetime import datetime

from utils import option_analytics as oa
from utils.book_greeks import book_greeks

logger = logging.getLogger(__name__)


def _contracts(symbol: str) -> tuple:
    """(instrument_key, sorted future expiries, lot size)."""
    from utils import upstox_client as uc
    key = uc._INDEX_INSTRUMENT_KEYS.get(symbol.upper()) or uc.resolve_instrument_key(symbol)
    resp = uc.requests.get(f"{uc.BASE_URL}/v2/option/contract", params={"instrument_key": key},
                           headers=uc._auth_headers(), timeout=10)
    resp.raise_for_status()
    data = resp.json().get("data") or []
    today = datetime.now().date().isoformat()
    expiries = sorted({str(d.get("expiry"))[:10] for d in data if str(d.get("expiry"))[:10] >= today})
    lot = next((d.get("lot_size") for d in data if d.get("lot_size")), None)
    return key, expiries, lot


def strike_premiums_of(chain: list) -> tuple:
    """(strike_premiums in DORE's row shape, underlying spot)."""
    out, spot = {}, None
    for r in chain or []:
        row = {}
        for leg, p in (("call_options", "ce"), ("put_options", "pe")):
            md = (r.get(leg) or {}).get("market_data") or {}
            for dst, src in (("premium", "ltp"), ("bid", "bid_price"), ("ask", "ask_price"), ("oi", "oi"),
                             ("volume", "volume"), ("bid_qty", "bid_qty"), ("ask_qty", "ask_qty")):
                if md.get(src) is not None:
                    row[f"{p}_{dst}"] = md[src]
        if r.get("strike_price") is not None:
            out[float(r["strike_price"])] = row
            spot = spot or r.get("underlying_spot_price")
    return out, spot


def analyse_plan(plan: dict, strike_premiums: dict, spot: float, next_premiums: dict, next_expiry,
                 now: datetime, lot: float) -> dict:
    """One row of the panel. Target / stop are a model convention here: +1 / -0.7 sigma of the hold (ATM IV)."""
    symbol, direction, strike = plan["symbol"], plan["direction"], float(plan["strike"])
    row = {"Plan": f"{symbol} {strike:g} {direction}", "Status": plan.get("status") or ""}
    years = oa.years_to_expiry(plan.get("expiry"), now)
    near = oa.atm_iv(strike_premiums, spot, years) if years else None
    if near is None:
        row["Note"] = "no usable ATM IV"
        return row
    horizon = min(2.0 / oa.TD_YEAR, years)
    move = spot * near * math.sqrt(horizon)          # no forecast on this screen: implied vol is used for both
    args = (spot, direction, move, 0.7 * move, years, horizon, near)
    rep = oa.strike_report(strike_premiums, strike, *args, order_qty=lot or 0)
    spread = oa.best_debit_spread(strike_premiums, strike, *args)
    term = None
    if next_premiums:
        term = oa.term_structure(near, oa.atm_iv(next_premiums, spot, oa.years_to_expiry(next_expiry, now)))
    skew = oa.skew_25d(strike_premiums, spot, years)
    if rep:
        row.update({"IV": rep["iv"], "vs ATM %": rep["rich_pct"], "Exec": rep["exec_grade"]})
    row["Skew 25d"] = skew
    row["Term"] = f"{term['shape']} ({term['slope_pts']:+.1f})" if term else None
    if spread:
        row["Best spread"] = f"{spread['long_strike']:g}/{spread['short_strike']:g} debit {spread['debit']:g}"
    return row


def portfolio(dore_rows: list, scalp_plans: list, spots: dict, lots: dict, filled: dict = None) -> dict:
    """Net Greeks of ENTERED positions. `filled` = {plan key: open units from recorded fills}: those plans count at
    their filled size (0 = closed, excluded); the rest at one lot (one unit where the lot size is unknown)."""
    filled = filled or {}
    rows = [dict(r, _key=r.get("contract_key")) for r in dore_rows if r.get("status") == "ACTIVE"]
    for p in scalp_plans:
        live = (p.get("contract") or {}).get("live") or {}
        rows.append({"symbol": p["index_name"], "status": "OPEN", "live_delta": live.get("delta"),
                     "live_theta": live.get("theta"), "live_vega": live.get("vega"), "_key": p.get("plan_id")})
        spots.setdefault(p["index_name"], live.get("spot"))
    sized = []
    for r in rows:
        units = filled.get(r.get("_key"), lots.get(r["symbol"], 1))
        if units == 0:
            continue
        sized.append(dict(r, **{k: r[k] * units for k in ("live_delta", "live_theta", "live_vega")
                                if r.get(k) is not None}))
    out = book_greeks(sized, spots)
    out["lot_defaulted"] = sorted({r["symbol"] for r in sized if r.get("_key") not in filled and r["symbol"] not in lots})
    return out


def load(dore_rows: list, scalp_plans: list, now: datetime, filled: dict = None) -> tuple:
    """(analytics rows for DORE plans, portfolio dict). One failing symbol never hides the others."""
    from utils import upstox_client as uc
    cache, spots, lots, out = {}, {}, {}, []
    symbols = {r["symbol"] for r in dore_rows} | {p["index_name"] for p in scalp_plans}
    for symbol in sorted(symbols):
        try:
            key, expiries, lot = _contracts(symbol)
            if lot:
                lots[symbol] = lot
            for plan in [r for r in dore_rows if r["symbol"] == symbol]:
                expiry = str(plan.get("expiry"))[:10]
                later = next((e for e in expiries if e > expiry), None)
                for e in (expiry, later):
                    if e and (symbol, e) not in cache:
                        cache[symbol, e] = strike_premiums_of(uc._get_option_chain_with_retry(key, e) or [])
                premiums, spot = cache[symbol, expiry]
                if not spot:
                    out.append({"Plan": f"{symbol} {plan['strike']:g} {plan['direction']}", "Note": "no chain"})
                    continue
                spots[symbol] = spot
                out.append(analyse_plan(plan, premiums, spot, cache.get((symbol, later), ({}, None))[0], later,
                                        now, lot or 0))
        except Exception:                                       # noqa: BLE001
            logger.warning("[option_analytics] %s failed", symbol, exc_info=True)
            out.append({"Plan": symbol, "Note": "could not load"})
    return out, portfolio(dore_rows, scalp_plans, spots, lots, filled)
