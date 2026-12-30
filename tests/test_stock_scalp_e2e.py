"""End-to-end PAPER trade: the real Upstox fetchers, budget, scan and monitor, with only the HTTP transport
faked. Payloads follow the documented shapes of the v2 quotes / option contract / option chain and v3 candle
endpoints; they are NOT captured from a live account. Set TEST_DATABASE_URL to use a real Postgres store."""
import os
from datetime import datetime, timedelta

import pytest

from test_stock_scalp import EXPIRY, NOW, S, MemStore, make_bars, make_chain
from test_stock_scalp_freshness import ms
from utils import db
from utils import option_chain_diagnostics as ocd
from utils import stock_scalp as ss
from utils import stock_scalp_persistence as persist
from utils import upstox_client as uc

EQ, LOT = "NSE_EQ|INE000A01001", 100


class Resp:
    def __init__(self, data):
        self.status_code, self._data = 200, {"status": "success", "data": data}

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


def full_quote(key, px, bid, ask, now):
    return {"instrument_token": key, "symbol": "ABC", "last_price": px, "volume": 2_000_000,
            "average_price": px, "net_change": 5.0, "oi": 0.0,
            "lower_circuit_limit": round(px * 0.9, 2), "upper_circuit_limit": round(px * 1.1, 2),
            "ohlc": {"open": px, "high": px, "low": px, "close": px},
            "timestamp": now.strftime("%Y-%m-%dT%H:%M:%S.000+05:30"), "last_trade_time": ms(now),
            "depth": {"buy": [{"quantity": 500, "price": bid, "orders": 3}],
                      "sell": [{"quantity": 500, "price": ask, "orders": 3}]}}


def candles(frame):
    """v3 shape: newest first, [ISO time, open, high, low, close, volume, oi]."""
    return {"candles": [[t.strftime("%Y-%m-%dT%H:%M:%S+05:30"), r.open, r.high, r.low, r.close, int(r.volume), 0]
                        for t, r in frame[::-1].iterrows()]}


class Exchange:
    def __init__(self):
        bars = make_bars()
        self.warm, self.today = bars[bars.index.date < NOW.date()], bars[bars.index.date == NOW.date()]
        self.px = float(bars["close"].iloc[-1])
        self.chain = make_chain(self.px, lot=LOT)
        for row in self.chain:                                   # extra fields a real chain carries
            row.update(expiry=EXPIRY, underlying_key=EQ, pcr=1.0)
        self.now, self.quote_age, self.option_bid, self.log = NOW, 0, {}, []

    def get(self, url, headers=None, params=None, timeout=None):
        path = url.replace(uc.BASE_URL, "")
        self.log.append(path.split("/NSE_EQ")[0])
        stamp = self.now - timedelta(seconds=self.quote_age)
        if path == "/v2/market-quote/quotes":
            data = {}
            for key in params["instrument_key"].split(","):
                if key == EQ:
                    data["NSE_EQ:ABC"] = full_quote(key, self.px, self.px - 0.1, self.px + 0.1, stamp)
                else:
                    bid = self.option_bid[key]
                    data["NSE_FO:" + key] = full_quote(key, bid, bid, bid + 0.2, stamp)
            return Resp(data)
        if path == "/v2/option/contract":
            return Resp([{"expiry": EXPIRY, "lot_size": LOT, "instrument_type": "CE"}])
        if path == "/v2/option/chain":
            return Resp(self.chain)
        if "/historical-candle/intraday/" in path:
            return Resp(candles(self.today))
        if "/historical-candle/" in path:
            return Resp(candles(self.warm))
        raise AssertionError("unexpected request " + url)


@pytest.fixture
def exchange(monkeypatch):
    ex = Exchange()
    monkeypatch.delenv("STOCK_SCALP_ENABLED", raising=False)
    monkeypatch.setattr(uc.requests, "get", ex.get)
    monkeypatch.setattr(uc, "_auth_headers", lambda: {"Authorization": "Bearer test"})
    monkeypatch.setattr(uc, "fo_eligible_symbols", lambda: {"ABC"})
    monkeypatch.setattr(uc, "resolve_instrument_key", lambda s: EQ)
    monkeypatch.setattr(ss, "nifty200_symbols", lambda d: ["ABC"])
    monkeypatch.setattr(ss, "_live_rows", lambda: {})
    monkeypatch.setattr(ocd, "get_cached_chain", lambda *a: None)
    ss._WARM.clear()
    ss._CONTRACTS.clear()
    return ex


@pytest.fixture
def store(monkeypatch):
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        yield MemStore()
        return
    monkeypatch.setattr(db, "_connection_string", lambda: url)
    db.execute("DROP TABLE IF EXISTS stock_scalp_plans")
    with db.connection() as conn, conn.cursor() as cur:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cur.execute(open(os.path.join(here, "migrations", "2026-12-30_stock_scalp_plans.sql")).read())
    yield persist.DbStore()


def test_paper_trade_from_scan_to_t2(exchange, store):
    result = ss.scan(NOW, S, store)
    assert len(result["minted"]) == 1, result
    plan = store.load_open()[0]
    assert plan["direction"] == "CE" and plan["qty"] == plan["lots"] * LOT
    assert plan["risk_amount"] <= S.risk_per_trade
    assert result["calls"] == {"quote_batch": 2, "candle": 1, "intraday": 1, "option_contract": 1,
                               "option_chain": 1}
    assert result["budget"]["refused"] == {}

    for minute, bid, closed in ((1, plan["t1_premium"] + 0.05, False), (2, plan["t2_premium"] + 0.05, True)):
        exchange.now = NOW + timedelta(minutes=minute)
        exchange.option_bid[plan["option_key"]] = round(float(bid), 2)
        out = ss.monitor(exchange.now, S, store)
        assert bool(out["closed"]) is closed
    done = store.closed_on(NOW.date())[0]
    assert done["closed_reason"] == "T2" and 0 < done["net_pnl"] < done["gross_pnl"]


def test_no_entry_when_the_requote_is_stale(exchange, store, monkeypatch):
    real = exchange.get
    quotes = []

    def get(url, **kw):
        if url.endswith("/market-quote/quotes"):
            quotes.append(url)
            exchange.quote_age = 0 if len(quotes) == 1 else 90
        return real(url, **kw)

    monkeypatch.setattr(uc.requests, "get", get)
    result = ss.scan(NOW, S, store)
    assert result["minted"] == [] and result["rejected"] == {"ABC": "stale or undated underlying quote"}
    assert store.load_open() == []
