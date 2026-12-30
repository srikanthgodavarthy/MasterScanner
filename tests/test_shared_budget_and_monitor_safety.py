"""[2026-12-30] Cross-process Upstox budget, future-dated quotes, monitoring when quotes are denied.

The ledger tests need a throwaway Postgres in TEST_DATABASE_URL (they truncate the two budget tables)."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta

import pytest

from utils import stock_scalp as ss
from utils.upstox_budget import UpstoxBudget
from utils.upstox_budget_shared import SharedLedger

DSN = os.environ.get("TEST_DATABASE_URL")
needs_pg = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
NOW = datetime(2026, 12, 30, 11, 0)
S = ss.StockScalpSettings()


def _budget(ledger, per_min=10):
    b = UpstoxBudget(shared=ledger)
    b.caps = {1: 1000, 60: per_min, 1800: 1000}
    b.bulk_fraction = 0.5
    return b


@pytest.fixture
def ledger():
    led = SharedLedger(DSN)
    assert led._execute("TRUNCATE upstox_request_log, upstox_budget_state")
    return led


@needs_pg
def test_two_budgets_share_one_window(ledger):
    a, b = _budget(ledger), _budget(SharedLedger(DSN))
    assert sum(a.acquire("a", priority="critical", max_wait=0) for _ in range(6)) == 6
    assert sum(b.acquire("b", priority="critical", max_wait=0) for _ in range(6)) == 4


@needs_pg
def test_bulk_in_one_process_leaves_room_for_critical_in_another(ledger):
    scan, monitor = _budget(ledger), _budget(SharedLedger(DSN))
    assert sum(scan.acquire("s", priority="bulk", max_wait=0) for _ in range(10)) == 5
    assert all(monitor.acquire("m", priority="critical", max_wait=0) for _ in range(5))


@needs_pg
def test_a_429_cools_down_the_other_process(ledger):
    a, b = _budget(ledger), _budget(SharedLedger(DSN))
    a.note_429("x")
    assert b.acquire("b", priority="critical", max_wait=0) is False


@needs_pg
def test_concurrent_processes_never_exceed_the_cap(ledger):
    code = ("from utils.upstox_budget import UpstoxBudget\n"
            "from utils.upstox_budget_shared import SharedLedger\n"
            f"b = UpstoxBudget(shared=SharedLedger({DSN!r}))\n"
            "b.caps = {1: 1000, 60: 40, 1800: 1000}\n"
            "print(sum(b.acquire('p', priority='critical', max_wait=0) for _ in range(30)))\n")
    procs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(4)]
    assert sum(int(p.communicate(timeout=60)[0]) for p in procs) == 40


def test_unreachable_ledger_falls_back_to_local_windows():
    b = _budget(SharedLedger("postgresql://u:p@127.0.0.1:1/none"), per_min=3)
    assert sum(b.acquire("t", priority="critical", max_wait=0) for _ in range(5)) == 3


@pytest.mark.parametrize("field", ["timestamp", "last_trade_time"])
def test_future_dated_underlying_quote_is_rejected_for_entry(field):
    q = {"timestamp": NOW.isoformat(), field: (NOW + timedelta(seconds=30)).isoformat()}
    assert ss.underlying_entry_error(q, NOW, S) == "future-dated underlying quote"
    q[field] = (NOW + timedelta(seconds=3)).isoformat()
    assert ss.underlying_entry_error(q, NOW, S) is None


class Store:
    def __init__(self, plan):
        self.plan = plan

    def load_open(self):
        return [self.plan] if self.plan.get("status", "OPEN") == "OPEN" else []

    def closed_on(self, day):
        return []

    def update(self, _pid, fields):
        self.plan.update(fields)


def _plan(seen=NOW):
    return {"plan_id": "p", "symbol": "ABC", "direction": "CE", "option_key": "O", "underlying_key": "U",
            "seen_at": seen, "time_stop": seen + timedelta(hours=1), "entry_premium": 20.0,
            "stop_premium": 15.0, "t1_premium": 30.0, "t2_premium": None, "qty": 100, "risk_amount": 500.0,
            "underlying": {"stop": 990.0}, "meta": {"votes": 4}, "expiry": "2027-01-28"}


def test_denied_quotes_never_close_a_carried_plan_and_are_flagged(monkeypatch):
    store = Store(_plan(seen=NOW - timedelta(days=1)))
    monkeypatch.setattr(ss, "_quotes", lambda keys: {})
    out = ss.monitor(NOW, S, store)
    assert out == {"open": 1, "closed": [], "unmonitored": ["p"]}
    assert store.plan.get("status", "OPEN") == "OPEN" and store.plan["meta"]["unmonitored_since"]

    paused = ss.scan(NOW, S, store)
    assert "ABC" in paused["paused"] and paused["minted"] == []

    q = {"timestamp": NOW.isoformat(), "last_price": 20.0,
         "depth": {"buy": [{"price": 19.9}], "sell": [{"price": 20.1}]}}
    monkeypatch.setattr(ss, "_quotes", lambda keys: {"O": q})
    assert ss.monitor(NOW, S, store)["closed"] == ["p"]                  # retried, then closed as late
    assert store.plan["closed_reason"] == "LATE_CLOSE"


def _opt(at=NOW, bid=19.9):
    return {"timestamp": at.isoformat(), "depth": {"buy": [{"price": bid}] if bid else [],
                                                   "sell": [{"price": (bid or 19.9) + 0.2}]}}


def _und(px=1000.0, at=NOW):
    return {"timestamp": at.isoformat(), "last_price": px}


def _run(monkeypatch, quotes, seen=NOW, expiry="2027-01-28"):
    store = Store(dict(_plan(seen), expiry=expiry))
    monkeypatch.setattr(ss, "_quotes", lambda keys: quotes)
    return store, ss.monitor(NOW, S, store)


STALE = NOW - timedelta(minutes=10)
YESTERDAY = NOW - timedelta(days=1)


@pytest.mark.parametrize("quotes,missing", [
    ({}, ["option", "underlying"]),
    ({"U": _und()}, ["option"]),
    ({"O": _opt()}, ["underlying"]),
    ({"O": _opt(STALE), "U": _und()}, ["option"]),
    ({"O": _opt(), "U": _und(at=STALE)}, ["underlying"]),
])
def test_partial_quotes_keep_the_plan_open_and_flag_the_gap(monkeypatch, quotes, missing):
    store, out = _run(monkeypatch, quotes)
    assert out["unmonitored"] == ["p"] and out["closed"] == []
    assert store.plan["meta"]["unmonitored_missing"] == missing


def test_option_only_still_enforces_the_premium_stop(monkeypatch):
    store, out = _run(monkeypatch, {"O": _opt(bid=14.0)})
    assert out["closed"] == ["p"] and store.plan["closed_reason"] == "SL"


@pytest.mark.parametrize("quotes", [{"U": _und()}, {"O": _opt(STALE), "U": _und()}])
def test_carried_plan_is_not_retired_on_a_missing_or_stale_option(monkeypatch, quotes):
    store, out = _run(monkeypatch, quotes, seen=YESTERDAY)
    assert out["closed"] == [] and store.plan.get("status", "OPEN") == "OPEN"


@pytest.mark.parametrize("quotes,expiry", [({"U": _und()}, "2026-12-29"),
                                           ({"O": _opt(bid=None), "U": _und()}, "2027-01-28")])
def test_carried_plan_is_retired_when_expired_or_live_without_a_bid(monkeypatch, quotes, expiry):
    store, _ = _run(monkeypatch, quotes, seen=YESTERDAY, expiry=expiry)
    assert store.plan["closed_reason"] == "UNPRICED"


def test_flag_clears_only_when_both_quotes_return(monkeypatch):
    store, _ = _run(monkeypatch, {})
    monkeypatch.setattr(ss, "_quotes", lambda keys: {"U": _und()})
    ss.monitor(NOW, S, store)
    assert store.plan["meta"]["unmonitored_missing"] == ["option"]
    monkeypatch.setattr(ss, "_quotes", lambda keys: {"O": _opt(), "U": _und()})
    assert ss.monitor(NOW, S, store)["unmonitored"] == []
    assert store.plan["meta"] == {"votes": 4}


@needs_pg
@pytest.mark.parametrize("isolation", ["read committed", "repeatable read", "serializable"])
def test_contended_cap_holds_whatever_the_default_isolation(ledger, isolation):
    dsn = DSN + ("&" if "?" in DSN else "?") + \
        "options=-c%20default_transaction_isolation%3D" + isolation.replace(" ", "%5C%20")
    granted = []

    def run():
        led = SharedLedger(dsn)
        for _ in range(20):
            if led.reserve("p", {1: 1000, 60: 20, 1800: 1000}) == 0:
                granted.append(1)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(granted) == 20


@needs_pg
def test_processes_starting_together_on_an_empty_database_all_share(ledger):
    assert ledger._execute("DROP TABLE upstox_request_log, upstox_budget_state")
    code = ("from utils.upstox_budget_shared import SharedLedger\n"
            f"print(SharedLedger({DSN!r}).reserve('p', {{1: 1000, 60: 100, 1800: 1000}}))\n")
    procs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(6)]
    assert [p.communicate(timeout=60)[0].strip() for p in procs] == ["0.0"] * 6
