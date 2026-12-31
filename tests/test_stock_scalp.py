"""Stock Scalp: filters, signal, contract, sizing, exits, scan / monitor with fake feeds (no network)."""
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from utils import index_scalp as ix
from utils import stock_scalp as ss
from utils import stock_scalp_persistence as persist
from utils import upstox_client as uc

NOW = datetime(2026, 12, 29, 10, 16)
S = ss.StockScalpSettings()
EXPIRY = "2027-01-28"


def make_bars(sign=1, price=1000.0, today_volume=900_000):
    rows, idx = [], []
    for d in (date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 28)):
        t = datetime.combine(d, datetime.min.time()).replace(hour=9, minute=15)
        for i in range(75):
            o = price + (0.4 if i % 2 else -0.4)
            rows.append((o, o + 3.5, o - 3.5, price, 300_000, 0))
            idx.append(t + timedelta(minutes=5 * i))
    t, p = datetime(2026, 12, 29, 9, 15), price
    for i in range(12):
        o, p = p, p + sign * 2.4
        rows.append((o, max(o, p) + 3.0, min(o, p) - 3.0, p, today_volume, 0))
        idx.append(t + timedelta(minutes=5 * i))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "open_interest"], index=idx)


def quote(px, bid=None, ask=None, now=NOW, **extra):
    bid, ask = bid if bid is not None else px - 0.1, ask if ask is not None else px + 0.1
    q = {"last_price": px, "volume": 2_000_000, "average_price": px, "net_change": 5.0,
         "lower_circuit_limit": px * 0.9, "upper_circuit_limit": px * 1.1, "timestamp": now.isoformat(),
         "depth": {"buy": [{"price": bid}], "sell": [{"price": ask}]}}
    q.update(extra)
    return q


def make_chain(spot, lot=500, direction="CE", greeks=True, spread=0.2, oi_lots=1000):
    rows = []
    for k in range(940, 1070, 10):
        row = {"strike_price": k, "underlying_spot_price": spot}
        for leg, is_call in (("call_options", True), ("put_options", False)):
            years = ix.oa.years_to_expiry(EXPIRY, NOW)
            mid = ix.oa.bs_price(spot, k, years, 0.30, is_call)
            g = ix.oa.bs_greeks(spot, k, years, 0.30, is_call)
            row[leg] = {"instrument_key": f"NSE_FO|{k}{'C' if is_call else 'P'}",
                        "market_data": {"ltp": mid, "bid_price": mid - spread / 2, "ask_price": mid + spread / 2,
                                        "oi": oi_lots * lot, "volume": oi_lots * lot,
                                        "bid_qty": 20 * lot, "ask_qty": 20 * lot},
                        "option_greeks": ({"delta": g["delta"], "gamma": g["gamma"], "theta": -0.8,
                                           "vega": 1.0, "iv": 30.0} if greeks else {})}
        rows.append(row)
    return rows


def run_eval(sign=1, settings=S, chain_kw=None, q=None, bars=None):
    bars = make_bars(sign) if bars is None else bars
    px = float(bars["close"].iloc[-1])
    q = q or quote(px)
    loader = lambda: (make_chain(px, **(chain_kw or {})), EXPIRY, 500)
    return ss.evaluate_stock("ABC", bars, q, loader, NOW, settings)


@pytest.mark.parametrize("sign,direction", [(1, "CE"), (-1, "PE")])
def test_direction_maps_to_option_type(sign, direction):
    c, why = run_eval(sign)
    assert c, why
    assert c["direction"] == direction and c["contract"]["instrument_key"].endswith(direction[0])
    assert abs(c["score"]) >= 3 and set(c["votes"]) == {"EMA9/21", "VWAP", "ORB", "Open"}
    prem, und = c["levels"]["premium"], c["levels"]["index"]
    assert prem["stop_est"] < prem["entry"] < prem["t1_est"]
    assert (und["stop"] < und["ref"] < und["t1"]) if sign > 0 else (und["stop"] > und["ref"] > und["t1"])
    assert "repricing" in prem["method"]                      # not a delta multiple


def test_vwap_is_the_stocks_own():
    bars = make_bars()
    c, why = run_eval(bars=bars)
    today = bars[bars.index.date == NOW.date()]
    today = today[today.index + ix.BAR <= NOW]
    assert c["vwap"] == pytest.approx(ix.session_vwap_series(today).iloc[-1])


@pytest.mark.parametrize("change,reason", [
    (dict(bars=make_bars(today_volume=100_000)), "low relative volume"),
    (dict(q=quote(1010.8, bid=1000, ask=1011)), "wide underlying spread"),
    (dict(q=quote(1010.8, lower_circuit_limit=None)), "circuit limits unavailable"),
    (dict(q=quote(1010.8, upper_circuit_limit=1012)), "near circuit limit"),
    (dict(q=quote(1040.0)), "price moved away from the signal bar"),
])
def test_stock_filters_reject(change, reason):
    assert run_eval(**change) == (None, reason)


def test_stale_candles_give_no_signal():
    bars = make_bars()
    c, why = run_eval(bars=bars[bars.index < datetime(2026, 12, 29, 9, 45)])
    assert c is None and "Stale" in why


def test_costly_contract_fails_the_net_rr_gate():
    c, why = run_eval(chain_kw=dict(spread=0.9),          # inside the 3% spread filter, too costly to trade
                      settings=ss.StockScalpSettings(max_premium_per_trade=0))
    assert c is None and "R:R" in why


@pytest.mark.parametrize("chain_kw,fragment", [
    (dict(greeks=False), "liquid strike"),
    (dict(spread=8.0), "wide spread"),
    (dict(oi_lots=10), "low OI"),
])
def test_bad_contracts_rejected(chain_kw, fragment):
    c, why = run_eval(chain_kw=chain_kw)
    if chain_kw.get("greeks") is False:
        assert c is None and ("Greeks" in why or "delta" in why)
    else:
        assert c is None and fragment in why


def test_structural_stop_is_bounded():
    bars = make_bars()
    for atr, expected in ((100.0, S.stop_atr_min), (0.5, S.stop_atr_max)):
        L = ss.level_settings(bars, "CE", float(bars["close"].iloc[-1]), atr, ss.signal_settings(S), S)
        assert L.stop_atr == expected and L.t1_atr == pytest.approx(1.5 * expected)


def test_expiry_skips_rollover_window():
    assert ss.pick_expiry(["2026-12-29", EXPIRY], date(2026, 12, 29)) == EXPIRY
    assert ss.pick_expiry([], date(2026, 12, 29)) is None


LEVELS = {"premium": {"entry": 30.0, "stop_est": 27.0}}


def test_sizing_never_rounds_up_and_respects_limits():
    base = ss.signal_settings(S)
    lots, risk, _ = ss.size_position(LEVELS, 250, "ABC", 7500, base, S)
    assert lots >= 1 and risk <= S.risk_per_trade
    lots, _, why = ss.size_position(LEVELS, 1500, "ABC", 7500, base, S)
    assert lots == 0 and "one lot risks" in why
    lots, _, why = ss.size_position(LEVELS, 250, "ABC", 100, base, S)
    assert lots == 0 and "daily loss" in why


def test_daily_budget():
    assert ss.daily_budget_left([], [], S) == 7500
    open_plans = [{"risk_amount": 2500}]
    closed = [{"net_pnl": -3000, "risk_amount": 2500}]
    assert ss.daily_budget_left(open_plans, closed, S) == 2000
    assert ss.daily_budget_left([], [{"net_pnl": 9000, "risk_amount": 1}], S) == 7500
    assert ss.daily_budget_left([], [{"net_pnl": None, "risk_amount": 2500}], S) == 5000


def plan(**kw):
    p = {"plan_id": "ABC|CE|x", "symbol": "ABC", "direction": "CE", "option_key": "O", "underlying_key": "U",
         "seen_at": NOW, "time_stop": NOW + timedelta(minutes=60), "entry_premium": 30.0, "stop_premium": 27.0,
         "t1_premium": 34.0, "t2_premium": 38.0, "qty": 500, "risk_amount": 1900.0,
         "underlying": {"stop": 995.0}, "meta": {}}
    p.update(kw)
    return p


def opt(bid, ask=None, now=NOW):
    return quote(bid, bid=bid, ask=ask or bid + 0.2, now=now)


@pytest.mark.parametrize("bid,under,extra,reason", [
    (26.5, 1000, {}, "SL"), (38.5, 1000, {}, "T2"), (31.0, 994, {}, "UNDERLYING_STOP"),
    (29.9, 1000, {"t1_hit_at": NOW}, "BREAKEVEN"), (34.5, 1000, {"t2_premium": None}, "T1"),
])
def test_exits_fill_at_bid(bid, under, extra, reason):
    ch = ss.advance(plan(**extra), opt(bid), quote(under), NOW, S)
    assert ch["closed_reason"] == reason and ch["exit_premium"] == bid
    assert ch["net_pnl"] < ch["gross_pnl"] == pytest.approx((bid - 30) * 500)


def test_t1_moves_on_to_t2():
    ch = ss.advance(plan(), opt(34.5), quote(1000), NOW, S)
    assert ch["t1_hit_at"] == NOW and "status" not in ch


def test_no_exit_on_stale_missing_or_wide_data():
    old = NOW - timedelta(minutes=30)
    assert ss.advance(plan(), opt(10.0, now=old), quote(900, now=old), NOW, S) == {}
    assert ss.advance(plan(), None, quote(900), NOW, S) == {}
    ch = ss.advance(plan(), opt(10.0, ask=14.0), quote(1000), NOW, S)
    assert "status" not in ch and ch["meta"]["warning"]
    no_time = opt(10.0)
    del no_time["timestamp"]
    assert ss.advance(plan(), no_time, quote(1000), NOW, S) == {}


def test_time_and_square_off_exits():
    later = NOW + timedelta(minutes=61)
    assert ss.advance(plan(), opt(31, now=later), None, later, S)["closed_reason"] == "TIME"
    late = NOW.replace(hour=15, minute=16)
    assert ss.advance(plan(time_stop=late + timedelta(hours=1)), opt(31, now=late), None, late,
                      S)["closed_reason"] == "SQUARE_OFF"
    tomorrow = NOW + timedelta(days=1)
    assert ss.advance(plan(expiry="2027-01-28"), None, None, tomorrow, S) == {}      # live contract: unknown
    ch = ss.advance(plan(expiry=NOW.date().isoformat()), None, None, tomorrow, S)    # expired contract
    assert ch["closed_reason"] == "UNPRICED" and "net_pnl" not in ch


def test_performance_excludes_unpriced():
    r = persist.performance([{"net_pnl": 1000, "gross_pnl": 1100}, {"net_pnl": -500, "gross_pnl": -450},
                             {"net_pnl": None, "gross_pnl": None}])
    assert (r["closed"], r["unpriced"], r["net_pnl"], r["profit_factor"], r["win_rate"]) == (3, 1, 500, 2.0, 50.0)


def test_shortlist_is_capped():
    quotes = {f"S{i}": quote(500, volume=1000 * (i + 1), net_change=0.1 * i) for i in range(60)}
    got = ss.rank_shortlist(quotes, {}, S)
    assert len(got) == 20 and "S59" in got


class MemStore:
    def __init__(self):
        self.rows = {}

    def load_open(self):
        return [dict(r) for r in self.rows.values() if r["status"] == "OPEN"]

    def closed_on(self, day):
        return [r for r in self.rows.values() if r["status"] == "CLOSED" and r["closed_at"].date() == day]

    def exists(self, pid):
        return pid in self.rows

    def mint(self, row):
        if any(r["symbol"] == row["symbol"] for r in self.load_open()):
            return False
        self.rows[row["plan_id"]] = dict(row, status="OPEN")
        return True

    def update(self, pid, fields):
        self.rows[pid].update(fields)


def test_scan_mints_once_then_monitor_exits(monkeypatch):
    bars = make_bars()
    px = float(bars["close"].iloc[-1])
    monkeypatch.delenv("STOCK_SCALP_ENABLED", raising=False)
    monkeypatch.setattr(uc, "fo_eligible_symbols", lambda: {"ABC"})
    monkeypatch.setattr(uc, "resolve_instrument_key", lambda s: "NSE_EQ|ABC")
    monkeypatch.setattr(ss, "nifty200_symbols", lambda d: ["ABC", "NOTFNO"])
    monkeypatch.setattr(ss, "_quotes", lambda keys: {"NSE_EQ|ABC": quote(px)})
    monkeypatch.setattr(ss, "_bars", lambda key, today: bars)
    monkeypatch.setattr(ss, "_live_rows", lambda: {})
    monkeypatch.setattr(ss, "_chain_loader", lambda s, d: lambda: (make_chain(px, lot=100), EXPIRY, 100))
    store = MemStore()
    first = ss.scan(NOW, S, store)
    assert len(first["minted"]) == 1, first
    assert ss.scan(NOW, S, store)["minted"] == []                   # one active plan per underlying
    row = next(iter(store.rows.values()))
    assert row["qty"] == row["lots"] * 100 and row["risk_amount"] <= S.risk_per_trade
    assert row["gamma"] is not None and row["iv"] is not None

    later = NOW + timedelta(minutes=1)
    monkeypatch.setattr(ss, "_quotes", lambda keys: {
        row["option_key"]: opt(row["stop_premium"] - 0.5, now=later), "NSE_EQ|ABC": quote(px, now=later)})
    assert ss.monitor(later, S, store)["closed"] == [row["plan_id"]]
    assert ss.scan(NOW, S, store)["minted"] == []                   # the same window is not re-entered


def test_disabled_scan_and_closed_market(monkeypatch):
    monkeypatch.setenv("STOCK_SCALP_ENABLED", "false")
    assert ss.scan(NOW, S, MemStore())["minted"] == []
    assert ss.monitor(datetime(2026, 12, 27, 10, 0), S, MemStore()) == {}


def test_schema_registered():
    from utils.supabase_client import SCHEMA_SQL
    assert "stock_scalp_plans" in SCHEMA_SQL


def test_premium_cap_steps_down_to_an_affordable_strike_or_skips():
    def row(k, ask):
        return {"strike_price": k, "put_options": {"market_data": {"ask_price": ask}},
                "call_options": {"market_data": {"ask_price": 1.0}}}
    chain = [row(11400, 236.0), row(11600, 345.0)]
    fits, hidden = ss.affordable_chain(chain, "PE", 50, 15_000)
    assert hidden == 1 and len(fits) == 2
    assert fits[0]["put_options"] and fits[1]["put_options"] == {} and fits[1]["call_options"]
    assert chain[1]["put_options"]                                   # the fetched chain is not modified
    assert S.max_outlay == 15_000
    assert ss.StockScalpSettings(max_premium_per_trade=0).max_outlay == 100_000


def test_premium_cap_limits_evaluation_and_lots():
    tight = ss.StockScalpSettings(max_premium_per_trade=1.0)
    c, why = run_eval(settings=tight)
    assert c is None and why == "no suitable strike within Rs 1 premium"
    levels = {"premium": {"entry": 20.0, "stop_est": 19.5}}
    lots, _, _ = ss.size_position(levels, 500, "ABC", 10_000.0, ix.DEFAULT_SETTINGS, S)
    assert lots * 500 * 20.0 <= 15_000


def test_premium_cap_env(monkeypatch):
    monkeypatch.setenv("STOCK_SCALP_MAX_PREMIUM", "12000")
    assert ss.settings_from_env().max_outlay == 12_000
