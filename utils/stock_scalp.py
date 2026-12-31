"""utils/stock_scalp.py -- intraday single-stock OPTION scalp, PAPER trading only (no order code exists here).

Signal: the stock's own 5-minute bars through index_scalp.evaluate_direction (same four votes; the stock is
passed as both the price and the volume feed, so VWAP is the stock's own). Contract and premium levels:
index_scalp.pick_contract / build_levels, unmodified. Expiry: DORE's stock rollover rule. Greeks: DORE's
validator. DORE's plan lifecycle and confidence score are not used.

Two entry points, run as separate scheduler jobs so discovery can never delay risk checks:
  scan()     every 5 min, bulk Upstox priority  (throttled first)
  monitor()  every 60 s,  critical priority     (one batch quote call for all open plans)
"""
from __future__ import annotations

import io
import logging
import math
import os
import threading
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from typing import Optional

import pandas as pd

from utils import index_scalp as ix
from utils import stock_scalp_persistence as persist
from utils.market_session import continuous_end
from utils.nse_calendar import in_stock_rollover_window, is_trading_day

logger = logging.getLogger(__name__)

NIFTY200_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"


def stock_scalp_enabled() -> bool:
    return os.environ.get("STOCK_SCALP_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")


def _env_num(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, default))
        return v if math.isfinite(v) and v >= 0 else default
    except ValueError:
        return default


@dataclass(frozen=True)
class StockScalpSettings:
    """Starting engineering defaults -- NOT validated trading parameters."""
    # -- risk
    capital: float = 500_000.0
    risk_per_trade_pct: float = 0.5
    daily_loss_pct: float = 1.5
    max_open: int = 5
    max_open_per_direction: int = 3             # open CE (or PE) trades at once; 0 = no limit
    max_open_per_sector: int = 2                # same sector AND direction; 0 = no limit
    max_premium_outlay_pct: float = 20.0        # one trade's premium as % of capital
    max_premium_per_trade: float = 15_000.0     # rupee cap on one trade's premium; 0 = no rupee cap
    # -- universe / stock filters
    shortlist: int = 20
    min_price: float = 100.0
    min_avg_traded_value_cr: float = 100.0      # mean daily value over the warm-up sessions
    min_rvol: float = 1.5                       # today's volume vs the same time on earlier sessions
    min_prior_sessions: int = 3
    max_underlying_spread_pct: float = 0.10
    circuit_buffer_pct: float = 2.0
    require_circuit_data: bool = True
    max_day_move_pct: float = 8.0
    max_bar_range_atr: float = 4.0
    # -- option filters
    min_option_premium: float = 5.0
    min_oi_lots: int = 100
    min_volume_lots: int = 50
    max_option_spread_pct: float = 3.0
    max_chain_spot_divergence_pct: float = 0.5
    # -- levels (underlying): stop = nearer of recent structure or 1 ATR, targets in multiples of the stop
    structure_bars: int = 6
    stop_atr_min: float = 0.5
    stop_atr_max: float = 1.0
    t1_r: float = 1.5
    t2_r: float = 2.5
    # -- timing
    last_entry: time = time(14, 45)
    square_off: time = time(15, 15)
    # -- exit data quality
    quote_max_age_secs: int = 180
    entry_quote_max_age_secs: int = 60          # underlying quote age allowed when opening a trade
    exit_max_spread_pct: float = 8.0            # a premium SL/target is not confirmed on a wider market

    @property
    def risk_per_trade(self) -> float:
        return self.capital * self.risk_per_trade_pct / 100.0

    @property
    def max_outlay(self) -> float:
        by_pct = self.capital * self.max_premium_outlay_pct / 100.0
        return min(by_pct, self.max_premium_per_trade) if self.max_premium_per_trade > 0 else by_pct

    @property
    def daily_loss_limit(self) -> float:
        return self.capital * self.daily_loss_pct / 100.0


def settings_from_env() -> StockScalpSettings:
    base = StockScalpSettings()
    return replace(base, capital=_env_num("STOCK_SCALP_CAPITAL", base.capital),
                   risk_per_trade_pct=_env_num("STOCK_SCALP_RISK_PCT", base.risk_per_trade_pct),
                   max_open_per_direction=int(_env_num("STOCK_SCALP_MAX_PER_DIRECTION", base.max_open_per_direction)),
                   max_open_per_sector=int(_env_num("STOCK_SCALP_MAX_PER_SECTOR", base.max_open_per_sector)),
                   daily_loss_pct=_env_num("STOCK_SCALP_DAILY_LOSS_PCT", base.daily_loss_pct),
                   max_premium_per_trade=_env_num("STOCK_SCALP_MAX_PREMIUM", base.max_premium_per_trade))


def signal_settings(S: StockScalpSettings) -> ix.ScalpSettings:
    return replace(ix.DEFAULT_SETTINGS, last_entry=S.last_entry, hard_exit=S.square_off,
                   max_spread_pct=S.max_option_spread_pct,
                   max_spot_divergence_pct=S.max_chain_spot_divergence_pct)


# ══════════════════════════════════════════════════════════════════
#  Small helpers
# ══════════════════════════════════════════════════════════════════

def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def best_bid_ask(quote: dict) -> tuple:
    depth = (quote or {}).get("depth") or {}

    def top(side):
        levels = depth.get(side) or []
        px = _num(levels[0].get("price")) if levels else None
        return px if px and px > 0 else None
    return top("buy"), top("sell")


def spread_pct(bid, ask) -> Optional[float]:
    if not bid or not ask or ask < bid:
        return None
    return (ask - bid) / ((ask + bid) / 2.0) * 100.0


def _quote_time(value) -> Optional[datetime]:
    """Upstox quote times arrive as ISO strings or epoch milliseconds. Returns naive IST."""
    if value in (None, ""):
        return None
    try:
        if str(value).isdigit():
            ts = pd.Timestamp(int(value), unit="ms", tz="UTC")
        else:
            ts = pd.Timestamp(value)
            if ts.tzinfo is None:
                return ts.to_pydatetime()
        return ts.tz_convert("Asia/Kolkata").tz_localize(None).to_pydatetime()
    except (ValueError, TypeError, OverflowError):
        return None


LAST_TRADE_FALLBACK_SECS = 60


FUTURE_SKEW_SECS = 60        # exit data: tolerate clock skew rather than stop checking stops
ENTRY_FUTURE_SKEW_SECS = 5   # entry data: a later stamp means a wrong clock or a bad quote


def quote_is_fresh(quote: Optional[dict], now: datetime, max_age_secs: int,
                   future_skew_secs: int = FUTURE_SKEW_SECS) -> bool:
    """False when there is no quote or no readable time on it: an unknown age never confirms anything.
    last_trade_time is used only when `timestamp` is absent (not when it is present but unreadable), and
    then under a limit no looser than LAST_TRADE_FALLBACK_SECS."""
    if not quote:
        return False
    raw, limit = quote.get("timestamp"), max_age_secs
    if raw in (None, ""):
        raw, limit = quote.get("last_trade_time"), min(max_age_secs, LAST_TRADE_FALLBACK_SECS)
    stamp = _quote_time(raw)
    return stamp is not None and -future_skew_secs <= (now - stamp).total_seconds() <= limit


def underlying_entry_error(quote: Optional[dict], now: datetime, S: "StockScalpSettings") -> Optional[str]:
    """Why this underlying quote is too old to open a trade on, or None. A recent snapshot of a stock that
    has stopped trading is rejected too: last_trade_time, when sent, must be equally recent."""
    for field in ("timestamp", "last_trade_time"):
        stamp = _quote_time((quote or {}).get(field))
        if stamp is not None and (stamp - now).total_seconds() > ENTRY_FUTURE_SKEW_SECS:
            return "future-dated underlying quote"
    if not quote_is_fresh(quote, now, S.entry_quote_max_age_secs, ENTRY_FUTURE_SKEW_SECS):
        return "stale or undated underlying quote"
    if quote.get("last_trade_time") not in (None, ""):
        traded = _quote_time(quote.get("last_trade_time"))
        if traded is None or (now - traded).total_seconds() > S.entry_quote_max_age_secs:
            return "stale underlying last trade"
    return None


def in_session(now: datetime) -> bool:
    return is_trading_day(now.date()) and time(9, 15) <= now.time() < continuous_end(now.date(), True)


# ══════════════════════════════════════════════════════════════════
#  Universe and shortlist
# ══════════════════════════════════════════════════════════════════

_UNIVERSE: dict = {}


def nifty200_symbols(today: date) -> list:
    """NSE's Nifty 200 list, fetched once a day. On failure: yesterday's list, else empty (no guessing)."""
    if today in _UNIVERSE:
        return _UNIVERSE[today]
    try:
        import requests
        from utils.scanner_engine import _NSE_HEADERS, _NSE_HOME_URL
        s = requests.Session()
        s.headers.update(_NSE_HEADERS)
        s.get(_NSE_HOME_URL, timeout=10)
        resp = s.get(NIFTY200_URL, timeout=10)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        col = next(c for c in df.columns if c.strip().lower() == "symbol")
        symbols = [x for x in df[col].astype(str).str.strip().unique() if x and not x.startswith("DUMMY")]
        if len(symbols) < 180:
            raise ValueError(f"only {len(symbols)} symbols")
    except Exception:
        logger.warning("[stock_scalp] Nifty 200 list unavailable", exc_info=True)
        return next(iter(_UNIVERSE.values()), [])
    _UNIVERSE.clear()
    _UNIVERSE[today] = symbols
    return symbols


def rank_shortlist(quotes: dict, live_rows: dict, S: StockScalpSettings) -> list:
    """Stage 1 (no per-symbol requests): rank by today's move and traded value (batch quote) plus the Live
    Scanner's volume ratio and relative strength. Stocks outside the top `shortlist` are NOT examined."""
    rows = []
    for sym, q in quotes.items():
        px, vol = _num(q.get("last_price")), _num(q.get("volume"))
        if not px or px < S.min_price or not vol:
            continue
        prev = px - (_num(q.get("net_change")) or 0.0)
        live = live_rows.get(sym) or {}
        rows.append({"symbol": sym,
                     "move": abs(px / prev - 1.0) if prev > 0 else 0.0,
                     "value": vol * (_num(q.get("average_price")) or px),
                     "vol_ratio": _num(live.get("VolRatio")) or 0.0,
                     "rs": abs(_num(live.get("RS")) or 0.0)})
    if not rows:
        return []
    df = pd.DataFrame(rows).set_index("symbol")
    score = df.rank(pct=True).sum(axis=1)
    return list(score.sort_values(ascending=False).head(S.shortlist).index)


# ══════════════════════════════════════════════════════════════════
#  Stage 2 filters and levels (pure)
# ══════════════════════════════════════════════════════════════════

def volume_stats(bars: pd.DataFrame, now: datetime) -> dict:
    """{avg_value_cr, rvol, sessions} from completed bars: prior sessions vs today up to the same clock time."""
    bars = ix._completed(bars, now)
    if bars.empty:
        return {"avg_value_cr": None, "rvol": None, "sessions": 0}
    days = pd.DatetimeIndex(bars.index).date
    today, prior = bars[days == now.date()], bars[days < now.date()]
    sessions = len(set(pd.DatetimeIndex(prior.index).date))
    if today.empty or not sessions:
        return {"avg_value_cr": None, "rvol": None, "sessions": sessions}
    value = (prior["close"] * prior["volume"]).groupby(pd.DatetimeIndex(prior.index).date).sum()
    cut = today.index[-1].time()
    same = prior[[t <= cut for t in pd.DatetimeIndex(prior.index).time]]
    base = same["volume"].groupby(pd.DatetimeIndex(same.index).date).sum().mean() if not same.empty else 0
    return {"avg_value_cr": float(value.mean()) / 1e7,
            "rvol": float(today["volume"].sum()) / float(base) if base and base > 0 else None,
            "sessions": sessions}


def quote_filters(quote: dict, S: StockScalpSettings, stats: dict) -> Optional[str]:
    """Checks that need only the live quote: price, spread, circuit room, day move."""
    px = _num(quote.get("last_price"))
    if not px or px < S.min_price:
        return "price unsuitable"
    bid, ask = best_bid_ask(quote)
    sp = spread_pct(bid, ask)
    stats["spread_pct"] = sp
    if sp is None:
        return "no underlying bid/ask"
    if sp > S.max_underlying_spread_pct:
        return "wide underlying spread"
    lo, hi = _num(quote.get("lower_circuit_limit")), _num(quote.get("upper_circuit_limit"))
    if not lo or not hi:
        if S.require_circuit_data:
            return "circuit limits unavailable"
    elif (hi - px) / px * 100 < S.circuit_buffer_pct or (px - lo) / px * 100 < S.circuit_buffer_pct:
        return "near circuit limit"
    prev = px - (_num(quote.get("net_change")) or 0.0)
    if prev > 0 and abs(px / prev - 1.0) * 100 > S.max_day_move_pct:
        return "abnormal day move"
    return None


def price_confirms(px: Optional[float], direction: str, ref: float, atr: float, L: ix.ScalpSettings) -> bool:
    """The live price has neither broken the stop nor run half way to T1 since the signal bar."""
    sign = 1.0 if direction == ix.CE else -1.0
    return bool(px) and -L.stop_atr * atr < sign * (px - ref) < L.t1_atr * atr * 0.5


def stock_filters(quote: dict, bars: pd.DataFrame, now: datetime, S: StockScalpSettings) -> tuple:
    """(reason to reject | None, stats)."""
    stats = volume_stats(bars, now)
    if stats["sessions"] < S.min_prior_sessions or stats["rvol"] is None:
        return "not enough candle history", stats
    if stats["avg_value_cr"] < S.min_avg_traded_value_cr:
        return "low traded value", stats
    if stats["rvol"] < S.min_rvol:
        return "low relative volume", stats
    why = quote_filters(quote, S, stats)
    if why:
        return why, stats
    done = ix._completed(bars, now)
    atr = _num(ix.atr_series(done, ix.DEFAULT_SETTINGS.atr_period).iloc[-1]) if not done.empty else None
    if atr and float(done["high"].iloc[-1] - done["low"].iloc[-1]) > S.max_bar_range_atr * atr:
        return "abnormal bar range", stats
    return None, stats


def level_settings(bars: pd.DataFrame, direction: str, ref: float, atr: float,
                   base: ix.ScalpSettings, S: StockScalpSettings) -> ix.ScalpSettings:
    """Stop at the nearer of the recent swing (+0.1 ATR) or 1 ATR, floored at stop_atr_min; targets in R."""
    recent = bars.tail(S.structure_bars)
    swing = (ref - float(recent["low"].min())) if direction == ix.CE else (float(recent["high"].max()) - ref)
    stop = min(S.stop_atr_max, max(S.stop_atr_min, swing / atr + 0.1))
    return replace(base, stop_atr=stop, t1_atr=S.t1_r * stop, t2_atr=S.t2_r * stop,
                   t1_min_atr=1.2 * stop, t2_min_atr=2.0 * stop)


def greeks_error(chain_rows: list, strike: float, direction: str, premium: float) -> Optional[str]:
    """DORE's validator on the raw chain Greeks. A missing or implausible Greek rejects the contract."""
    from utils.dore_options_engine import validate_raw_greeks
    leg = "call_options" if direction == ix.CE else "put_options"
    for row in chain_rows:
        if _num(row.get("strike_price")) == strike:
            res = validate_raw_greeks((row.get(leg) or {}).get("option_greeks") or {}, direction, premium,
                                      _num(row.get("underlying_spot_price")))
            if res is None:
                return "Greeks missing"
            return None if res["ok"] else "Greeks rejected: " + ", ".join(res["errors"])
    return "Greeks missing"


def affordable_chain(chain_rows: list, direction: str, lot: int, max_outlay: float) -> tuple:
    """(rows, hidden): the chain with every leg whose one-lot premium exceeds max_outlay blanked, so the
    contract picker takes the delta closest to its target among strikes that fit. Rows are kept, so the
    strike window around ATM does not move."""
    leg = "call_options" if direction == ix.CE else "put_options"
    out, hidden = [], 0
    for row in chain_rows:
        ask = _num(((row.get(leg) or {}).get("market_data") or {}).get("ask_price"))
        if ask and ask * lot > max_outlay:
            row, hidden = dict(row, **{leg: {}}), hidden + 1
        out.append(row)
    return out, hidden


def size_position(levels: dict, lot: int, symbol: str, budget_left: float, base: ix.ScalpSettings,
                  S: StockScalpSettings) -> tuple:
    """(lots, planned risk in rupees, reason). Never rounds up to one lot."""
    prem = levels["premium"]
    entry, stop = prem["entry"], prem["stop_est"]
    slip = base.slippage_pct / 100.0
    entry_fill, stop_fill = entry * (1 + slip), stop * (1 - slip)
    fees, _ = ix.round_trip_fees_per_unit(entry_fill, stop_fill, symbol, replace(base, lot_size={symbol: lot}))
    per_lot = (entry_fill - stop_fill + fees) * lot
    if per_lot <= 0:
        return 0, 0.0, "risk per lot cannot be computed"
    lots = int(min(S.risk_per_trade, budget_left) // per_lot)
    lots = min(lots, int(S.max_outlay // (entry * lot)))
    if lots < 1:
        if per_lot > S.risk_per_trade:
            return 0, per_lot, f"one lot risks Rs {per_lot:,.0f}, above Rs {S.risk_per_trade:,.0f}"
        if per_lot > budget_left:
            return 0, per_lot, "daily loss budget used up"
        return 0, per_lot, "premium outlay above limit"
    return lots, per_lot * lots, ""


def daily_budget_left(open_plans: list, closed_today: list, S: StockScalpSettings) -> float:
    """Daily limit minus realised net LOSS and the planned risk still open. Profits do not add budget."""
    realised = sum(p["net_pnl"] for p in closed_today if p.get("net_pnl") is not None)
    at_risk = sum(p["risk_amount"] for p in open_plans)
    # an unpriced exit counts as its full planned risk
    at_risk += sum(p["risk_amount"] for p in closed_today if p.get("net_pnl") is None)
    return S.daily_loss_limit - max(0.0, -realised) - at_risk


def concentration_reason(symbol: str, direction: str, open_plans: list, S: StockScalpSettings) -> Optional[str]:
    """Why another `direction` trade on `symbol` would crowd the book, or None."""
    from utils.sector_map import DEFAULT_SECTOR, get_sector
    same = [p for p in open_plans if p["direction"] == direction]
    if S.max_open_per_direction and len(same) >= S.max_open_per_direction:
        return f"direction limit: {len(same)} {direction} trades already open"
    sector = get_sector(symbol)
    n = sum(get_sector(p["symbol"]) == sector for p in same)
    if sector != DEFAULT_SECTOR and S.max_open_per_sector and n >= S.max_open_per_sector:
        return f"sector limit: {n} {sector} {direction} trades already open"
    return None


def evaluate_stock(symbol: str, bars: pd.DataFrame, quote: dict, chain_loader, now: datetime,
                   S: StockScalpSettings, quoted_at: Optional[datetime] = None) -> tuple:
    """(candidate | None, reason). chain_loader() -> (rows, expiry, lot), called only for a live signal.
    quoted_at is when `quote` was received (default now): its age and future skew are judged from then."""
    base = signal_settings(S)
    why = underlying_entry_error(quote, quoted_at or now, S)
    if why:
        return None, why
    why, stats = stock_filters(quote, bars, now, S)
    if why:
        return None, why
    dr = ix.evaluate_direction(bars, bars, now, base)           # the stock's own volume drives VWAP
    if dr["direction"] is None:
        return None, "no signal: " + (dr["blocked"] or "")
    if not dr["vwap_available"]:
        return None, "stock VWAP unavailable"
    direction, ref, atr = dr["direction"], dr["close"], dr["atr"]
    # entry confirmation: the live price has not already broken the stop or run to T1
    px = _num(quote.get("last_price"))
    L = level_settings(ix._completed(bars, now), direction, ref, atr, base, S)
    if not price_confirms(px, direction, ref, atr, L):
        return None, "price moved away from the signal bar"
    rows, expiry, lot = chain_loader()
    if not rows or not lot:
        return None, "option chain or lot size unavailable"
    C = replace(L, lot_size={symbol: lot}, require_depth=True, min_oi={symbol: S.min_oi_lots * lot},
                min_volume={symbol: S.min_volume_lots * lot}, min_premium_pct_of_spot=0.0)
    fits, hidden = affordable_chain(rows, direction, int(lot), S.max_outlay)
    contract, why = ix.pick_contract(fits, direction, ref, symbol, C)
    if contract is None:
        if hidden:                                  # was it the cap, or would nothing have qualified anyway?
            contract, why_all = ix.pick_contract(rows, direction, ref, symbol, C)
            if contract is not None:
                return None, f"no suitable strike within Rs {S.max_outlay:,.0f} premium"
            why = why_all
        return None, why
    if (contract.get("ask") or 0) < S.min_option_premium:
        return None, "option premium too low"
    why = greeks_error(rows, contract["strike"], direction, contract["ltp"])
    if why:
        return None, why
    time_stop = ix.slot_end(now, C)
    pricing = ix._pricing(rows, expiry, dict(dr, time_stop=time_stop), now, bars)
    levels, why = ix.build_levels(direction, ref, atr, contract, C, symbol, dr["fvg"], pricing)
    if levels is None:
        return None, why
    return {"symbol": symbol, "direction": direction, "expiry": expiry, "lot": int(lot), "contract": contract,
            "levels": levels, "signal_at": pd.Timestamp(dr["since"]).to_pydatetime(), "time_stop": time_stop,
            "votes": dr["votes"], "score": dr["score"], "atr": atr, "vwap": dr["vwap"], "ref": ref,
            "stats": stats, "settings": C}, ""


def confirm_entry(c: dict, quote: Optional[dict], at: datetime, S: StockScalpSettings) -> Optional[str]:
    """Last check before a paper entry, on a quote re-fetched after the candles and chain were loaded."""
    if not in_session(at) or at.time() > S.last_entry or at >= c["time_stop"]:
        return "entry window passed"
    why = underlying_entry_error(quote, at, S) or quote_filters(quote, S, {})
    if why:
        return why
    if not price_confirms(_num(quote.get("last_price")), c["direction"], c["ref"], c["atr"], c["settings"]):
        return "price moved away from the signal bar"
    return None


def plan_row(c: dict, lots: int, risk: float, underlying_key: str, now: datetime) -> dict:
    ct, prem, und = c["contract"], c["levels"]["premium"], c["levels"]["index"]
    greeks = (c["levels"].get("analytics") or {}).get("greeks") or {}
    return {
        "plan_id": f"{c['symbol']}|{c['direction']}|{c['signal_at']:%Y%m%d%H%M}|{c['expiry']}",
        "symbol": c["symbol"], "underlying_key": underlying_key, "option_key": ct["instrument_key"],
        "direction": c["direction"], "expiry": c["expiry"], "strike": ct["strike"],
        "signal_at": c["signal_at"], "seen_at": now, "time_stop": c["time_stop"],
        "lot_size": c["lot"], "lots": lots, "qty": lots * c["lot"], "entry_premium": prem["entry"],
        "stop_premium": prem["stop_est"], "t1_premium": prem["t1_est"], "t2_premium": prem["t2_est"],
        "risk_amount": round(risk, 2), "delta": ct.get("delta"),
        "gamma": ct.get("gamma") if ct.get("gamma") is not None else greeks.get("gamma"), "iv": ct.get("iv"),
        "underlying": {"entry": und["ref"], "stop": und["stop"], "t1": und["t1"], "t2": und["t2"],
                       "atr": round(c["atr"], 2), "vwap": round(c["vwap"], 2) if c["vwap"] else None,
                       "fvg": und.get("fvg")},
        "meta": {"votes": c["votes"], "score": c["score"], "rr_gross": c["levels"]["rr_gross"],
                 "rr_net": c["levels"]["rr_net"], "method": prem["method"], "spread_pct": ct["spread_pct"],
                 "oi": ct["oi"], "volume": ct["volume"], "rvol": c["stats"]["rvol"],
                 "avg_value_cr": c["stats"]["avg_value_cr"]},
        "last_premium": ct.get("bid"),
    }


# ══════════════════════════════════════════════════════════════════
#  Exits (pure)
# ══════════════════════════════════════════════════════════════════

def charges(entry: float, exit_: float, qty: int, symbol: str,
            base: ix.ScalpSettings = ix.DEFAULT_SETTINGS) -> float:
    """Slippage both sides plus statutory charges and brokerage, using Index Scalp's assumed rates."""
    slip = base.slippage_pct / 100.0
    fees, _ = ix.round_trip_fees_per_unit(entry * (1 + slip), exit_ * (1 - slip), symbol,
                                          replace(base, lot_size={symbol: qty}))
    return (fees + (entry + exit_) * slip) * qty


def _close(plan: dict, bid: Optional[float], reason: str, now: datetime) -> dict:
    out = {"status": "CLOSED", "closed_at": now, "closed_reason": reason, "exit_premium": bid}
    if bid is not None:
        gross = (bid - plan["entry_premium"]) * plan["qty"]
        out["gross_pnl"] = round(gross, 2)
        out["net_pnl"] = round(gross - charges(plan["entry_premium"], bid, plan["qty"], plan["symbol"]), 2)
    return out


def advance(plan: dict, option_q: Optional[dict], under_q: Optional[dict], now: datetime,
            S: StockScalpSettings) -> dict:
    """Fields to update for one OPEN plan. Paper exits fill at the observed BID, never at the level.
    Stale or missing data changes nothing (except retiring a plan that outlived its day)."""
    past_day = now.date() > plan["seen_at"].date()
    time_up = past_day or now >= plan["time_stop"] or now.time() >= S.square_off
    bid = ask = None
    if quote_is_fresh(option_q, now, S.quote_max_age_secs):
        bid, ask = best_bid_ask(option_q)
    if time_up and bid is not None:
        reason = "LATE_CLOSE" if past_day else "SQUARE_OFF" if now.time() >= S.square_off else "TIME"
        return _close(plan, bid, reason, now)
    if past_day:
        # retire only when no price can exist (contract expired) or a live quote shows no bid;
        # a missing or stale quote is unknown, so the plan stays open
        if (plan.get("expiry") or "9999") < now.date().isoformat() or quote_is_fresh(option_q, now, S.quote_max_age_secs):
            return _close(plan, None, "UNPRICED", now)
        return {}

    change: dict = {}
    if bid is not None:
        change.update(last_premium=bid, last_quote_at=now)
    under_px = None
    if quote_is_fresh(under_q, now, S.quote_max_age_secs):
        under_px = _num(under_q.get("last_price"))
    u, sign = plan["underlying"], 1.0 if plan["direction"] == ix.CE else -1.0
    if bid is None:
        return change                                    # cannot price an exit
    if under_px is not None and sign * (under_px - u["stop"]) <= 0:
        return _close(plan, bid, "UNDERLYING_STOP", now)
    sp = spread_pct(bid, ask)
    if sp is None or sp > S.exit_max_spread_pct:
        change["meta"] = dict(plan["meta"], warning="wide or one-sided option market")
        return change                                    # premium levels not confirmed
    t1_done = plan.get("t1_hit_at") is not None
    stop = plan["entry_premium"] if t1_done else plan["stop_premium"]
    if bid <= stop:
        return _close(plan, bid, "BREAKEVEN" if t1_done else "SL", now)
    if plan.get("t2_premium") is not None and bid >= plan["t2_premium"]:
        return _close(plan, bid, "T2", now)
    if bid >= plan["t1_premium"] and not t1_done:
        if plan.get("t2_premium") is None:
            return _close(plan, bid, "T1", now)
        change["t1_hit_at"] = now                        # run to T2 with the stop at entry
    return change


# ══════════════════════════════════════════════════════════════════
#  Fetch layer and jobs
# ══════════════════════════════════════════════════════════════════

_WARM: dict = {}                        # {(day, key): DataFrame}
_CONTRACTS: dict = {}                   # {(day, symbol): (underlying_key, {expiry: lot})}
_SCAN_LOCK = threading.Lock()


def _bars(key: str, today: date) -> pd.DataFrame:
    from utils import upstox_client as uc
    for k in [k for k in _WARM if k[0] != today]:
        _WARM.pop(k, None)
    warm = _WARM.get((today, key))
    if warm is None:
        to = today - timedelta(days=1)
        warm = uc._fetch_candles(key, to - timedelta(days=ix.WARMUP_CALENDAR_DAYS), to,
                                 unit="minutes", interval="5", keep_time=True)
        if not warm.empty:
            _WARM[today, key] = warm
    live = uc._fetch_intraday_candles(key, unit="minutes", interval="5")
    if live.empty:
        return pd.DataFrame()
    both = pd.concat([warm, live])
    return both[~both.index.duplicated(keep="last")].sort_index()


def _quotes(keys: list) -> dict:
    from utils import upstox_client as uc
    out = {}
    for i in range(0, len(keys), 500):
        out.update(uc._fetch_quotes_batch(keys[i:i + 500]))
    return out


def _contracts(symbol: str, today: date) -> tuple:
    if (today, symbol) not in _CONTRACTS:
        from utils import upstox_client as uc
        key = uc.resolve_instrument_key(symbol)
        if not key or not uc._BUDGET.acquire("option_contract"):
            return key, {}
        resp = uc.requests.get(f"{uc.BASE_URL}/v2/option/contract", params={"instrument_key": key},
                               headers=uc._auth_headers(), timeout=10)
        if resp.status_code == 429:
            uc._BUDGET.note_429("option_contract")
        resp.raise_for_status()
        lots = {str(d["expiry"])[:10]: int(d["lot_size"]) for d in resp.json().get("data") or []
                if d.get("expiry") and d.get("lot_size")}
        if not lots:
            return key, {}
        _CONTRACTS[today, symbol] = (key, lots)
    return _CONTRACTS[today, symbol]


def pick_expiry(expiries, today: date) -> Optional[str]:
    """Nearest expiry outside DORE's stock no-fresh-buy window."""
    from utils.dore_options_engine import DORE_OPTIONS_DEFAULTS
    window = int(getattr(DORE_OPTIONS_DEFAULTS, "stock_expiry_rollover_sessions", 1))
    for e in sorted(x for x in expiries if x >= today.isoformat()):
        if not in_stock_rollover_window(e, window, today):
            return e
    return None


def _chain_loader(symbol: str, today: date):
    def load():
        from utils import upstox_client as uc
        key, lots = _contracts(symbol, today)
        expiry = pick_expiry(lots, today)
        if not expiry:
            return [], None, None
        return uc._get_option_chain_with_retry(key, expiry) or [], expiry, lots[expiry]
    return load


def _live_rows() -> dict:
    try:
        from utils.scan_state import load_snapshot_payload_cached
        snap = load_snapshot_payload_cached("live_scanner") or {}
        return {r.get("Stock"): r for r in (snap.get("payload") or {}).get("data", []) if r.get("Stock")}
    except Exception:
        logger.warning("[stock_scalp] Live Scanner rows unavailable", exc_info=True)
        return {}


def _shared_usage() -> str:
    """The process-wide budget (every module, not just this one) for the log line."""
    from utils.upstox_budget import BUDGET
    u = BUDGET.usage()
    shared = BUDGET._shared.last if BUDGET._shared is not None else {}
    if shared:
        return (f"all processes 60s {shared[60]}/{BUDGET.caps[60]:.0f}, "
                f"30m {shared[1800]}/{BUDGET.caps[1800]:.0f}, 429s {shared['n429']}")
    return (f"this process 60s {u['counts'][60]}/{BUDGET.caps[60]:.0f}, "
            f"30m {u['counts'][1800]}/{BUDGET.caps[1800]:.0f}, 429s {u['n429']}")


def scan(now: Optional[datetime] = None, settings: Optional[StockScalpSettings] = None, store=None,
         clock=None) -> dict:
    """One discovery pass. Returns {"minted": [...], "rejected": {symbol: reason}, "calls": {tag: granted},
    "budget": {granted, refused, rate_limited, retries}} -- this pass's share of the shared Upstox budget."""
    from utils.time_utils import now_ist
    from utils import upstox_client as uc
    from utils.upstox_budget import BUDGET
    S = settings or settings_from_env()
    if clock is None:                                   # entry is confirmed at the time it happens
        clock = (lambda: now) if now else (lambda: now_ist().replace(tzinfo=None))
    now = now or clock()
    out: dict = {"minted": [], "rejected": {}, "calls": {}}
    if not stock_scalp_enabled() or not in_session(now) or not (time(9, 30) <= now.time() <= S.last_entry):
        return out
    store = store if store is not None else persist.default_store()
    if store is None or not _SCAN_LOCK.acquire(blocking=False):
        return out
    with BUDGET.track() as used:
        try:
            open_plans = store.load_open()                  # raises if the table is missing: no table, no trades
            blind = sorted(p["symbol"] for p in open_plans if (p.get("meta") or {}).get("unmonitored_since"))
            if blind:                                       # no new risk while open risk cannot be checked
                out["paused"] = "quotes unavailable for open plans: " + ", ".join(blind)
                logger.error("[stock_scalp] new entries paused, %s", out["paused"])
                return out
            if len(open_plans) >= S.max_open or daily_budget_left(open_plans, store.closed_on(now.date()), S) <= 0:
                return out
            eligible = uc.fo_eligible_symbols()
            keys = {s: uc.resolve_instrument_key(s) for s in nifty200_symbols(now.date()) if s in eligible}
            keys = {s: k for s, k in keys.items() if k}
            raw = _quotes(list(keys.values()))
            quoted_at = clock()
            quotes = {s: raw[k] for s, k in keys.items() if k in raw}
            held = {p["symbol"] for p in open_plans}
            for symbol in rank_shortlist(quotes, _live_rows(), S):
                if symbol in held:
                    continue                                 # one active plan per underlying
                try:
                    bars = _bars(keys[symbol], now.date())
                    if bars.empty:
                        out["rejected"][symbol] = "candles unavailable"
                        continue
                    c, why = evaluate_stock(symbol, bars, quotes[symbol], _chain_loader(symbol, now.date()), now, S,
                                           quoted_at)
                    if c is None:
                        out["rejected"][symbol] = why
                        continue
                    # re-read: the monitor thread may have closed plans meanwhile
                    open_plans = store.load_open()
                    if any((p.get("meta") or {}).get("unmonitored_since") for p in open_plans):
                        out["paused"] = "quotes unavailable for an open plan"
                        break
                    if len(open_plans) >= S.max_open:
                        break
                    why = concentration_reason(symbol, c["direction"], open_plans, S)
                    if why:
                        out["rejected"][symbol] = why
                        continue
                    left = daily_budget_left(open_plans, store.closed_on(now.date()), S)
                    lots, risk, why = size_position(c["levels"], c["lot"], symbol, left, c["settings"], S)
                    if not lots:
                        out["rejected"][symbol] = why
                        continue
                    key = keys[symbol]
                    live = _quotes([key]).get(key)          # the scan-start quote may be minutes old by now
                    at = clock()
                    why = confirm_entry(c, live, at, S)
                    if why:
                        out["rejected"][symbol] = why
                        continue
                    row = plan_row(c, lots, risk, key, at)
                    if not store.exists(row["plan_id"]) and store.mint(row):
                        out["minted"].append(row["plan_id"])
                        held.add(symbol)
                        logger.info("[stock_scalp] PAPER %s %s %g x%d @%.2f SL %.2f T1 %.2f risk %.0f", symbol,
                                    c["direction"], row["strike"], row["qty"], row["entry_premium"],
                                    row["stop_premium"], row["t1_premium"], risk)
                except Exception:
                    logger.exception("[stock_scalp] %s failed (non-fatal)", symbol)
                    out["rejected"][symbol] = "error"
        finally:
            _SCAN_LOCK.release()
            out["budget"] = {k: dict(v) for k, v in used.items()}       # also on an early return
            out["calls"] = dict(used["granted"])
    logger.info("[stock_scalp] scan: %d new, rejects %s, budget %s | %s", len(out["minted"]),
                dict(Counter(v.split(":")[0].split(" (")[0] for v in out["rejected"].values())), out["budget"],
                _shared_usage())
    return out


def monitor(now: Optional[datetime] = None, settings: Optional[StockScalpSettings] = None, store=None) -> dict:
    """Check every OPEN plan. Runs even when STOCK_SCALP_ENABLED is off, so open trades are never orphaned."""
    from utils.time_utils import now_ist
    from utils.upstox_budget import BUDGET, critical
    S = settings or settings_from_env()
    now = now or now_ist().replace(tzinfo=None)
    store = store if store is not None else persist.default_store()
    if store is None or not in_session(now):
        return {}
    plans = store.load_open()
    if not plans:
        return {"open": 0, "closed": []}
    with critical(), BUDGET.track() as used:
        quotes = _quotes([k for p in plans for k in (p["option_key"], p["underlying_key"])])
    closed, blind = [], []
    for p in plans:
        try:
            option_q, under_q = quotes.get(p["option_key"]), quotes.get(p["underlying_key"])
            meta = dict(p.get("meta") or {})
            missing = [name for name, q in (("option", option_q), ("underlying", under_q))
                       if not quote_is_fresh(q, now, S.quote_max_age_secs)]
            since = meta.pop("unmonitored_since", None)
            meta.pop("unmonitored_missing", None)
            if missing:
                # refused, failed, partial or stale: whatever can still be checked is, and the gap is flagged
                meta.update(unmonitored_since=since or f"{now:%d %b %H:%M}", unmonitored_missing=missing)
            change = advance(dict(p, meta=meta), option_q, under_q, now, S)
            if meta != (p.get("meta") or {}):
                change.setdefault("meta", meta)
            if missing and change.get("status") != "CLOSED":
                blind.append(p["plan_id"])
            if not change:
                continue
            store.update(p["plan_id"], change)
            if change.get("status") == "CLOSED":
                closed.append(p["plan_id"])
                logger.info("[stock_scalp] closed %s %s @%s net %s", p["plan_id"], change["closed_reason"],
                            change["exit_premium"], change.get("net_pnl"))
        except Exception:
            logger.exception("[stock_scalp] monitor failed for %s", p.get("plan_id"))
    if blind:
        logger.error("[stock_scalp] %d open plan(s) NOT fully monitored (quotes denied, partial or stale), retrying "
                     "next cycle: %s | budget %s | %s", len(blind), blind,
                     {k: dict(v) for k, v in used.items()}, _shared_usage())
    return {"open": len(plans) - len(closed), "closed": closed, "unmonitored": blind}
