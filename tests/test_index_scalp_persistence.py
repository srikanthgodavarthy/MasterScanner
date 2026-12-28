"""Index Scalp trade persistence."""
import copy
from datetime import datetime, timedelta

import pandas as pd
import pytest

import pages.scanner as scanner
from test_index_scalp import BAR, _chain_for, _day, _loader, _series
from utils import index_scalp as sc
from utils import index_scalp_persistence as ps


class MemoryStore:
    def __init__(self):
        self.rows = {}

    def load_open(self):
        return [copy.deepcopy(r) for r in self.rows.values() if r["status"] == "OPEN"]

    def get(self, pid):
        return copy.deepcopy(self.rows.get(pid))

    def mint(self, row):
        self.rows.setdefault(row["plan_id"], {"status": "OPEN", "t1_hit_at": None, **copy.deepcopy(row)})

    def update(self, pid, fields):
        if self.rows[pid]["status"] == "OPEN":
            self.rows[pid].update(fields)


def _setup():
    td = _day(-4.0, 36)
    now = td.index[-1].to_pydatetime() + BAR
    res = sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(td=td), now)
    return td, now, res, _chain_for(td)


def _sync(store, res, bars, rows, now):
    return ps.sync_index("NIFTY", copy.deepcopy(res), bars, rows, lambda: (rows, "2026-12-24", 2), now, store)


def _bar(ts, lo, hi):
    return pd.DataFrame([(hi, lo, (hi + lo) / 2)], columns=["high", "low", "close"], index=[ts])


def test_signal_mints_once_and_entry_survives_later_ticks():
    td, now, res, rows = _setup()
    store = MemoryStore()
    _sync(store, res, _series(td), rows, now)
    moved = copy.deepcopy(res)
    moved["levels"]["premium"]["entry"] += 7
    later = _sync(store, moved, _series(td), rows, now + timedelta(minutes=2))
    assert len(store.rows) == 1 and later["levels"]["premium"]["entry"] == res["levels"]["premium"]["entry"]
    assert later["entry_seen_at"] == now


def test_open_plan_closes_at_stop_after_signal_is_gone_and_stays_closed():
    td, now, res, rows = _setup()
    store = MemoryStore()
    _sync(store, res, _series(td), rows, now)
    stop = res["levels"]["index"]["stop"]
    hit = _bar(pd.Timestamp(now), stop - 5, stop + 1)                    # PE: high reaches the stop
    _sync(store, {"status": "NO_SIGNAL"}, hit, rows, now + BAR)
    plan = next(iter(store.rows.values()))
    assert plan["status"] == "CLOSED" and plan["closed_reason"] == "SL" and plan["result_r"] == -1.0
    assert plan["exit_premium"] is not None
    again = _sync(store, res, hit, rows, now + BAR)
    assert again["status"] == "NO_SIGNAL" and "already closed" in again["reason"]
    assert "SL" in scanner._index_scalp_plans_html([plan], closed=True)


def test_t1_is_a_milestone_t2_and_time_close():
    td, now, res, rows = _setup()
    store = MemoryStore()
    _sync(store, res, _series(td), rows, now)
    plan = store.load_open()[0]
    lv = plan["levels"]["index"]
    one = ps.advance(plan, _bar(pd.Timestamp(now), lv["t1"] - 1, lv["ref"]), now + BAR)
    assert one == {"t1_hit_at": now + BAR}
    two = ps.advance(plan, _bar(pd.Timestamp(now), lv["t2"] - 1, lv["ref"]), now + BAR)
    assert two["closed_reason"] == "T2" and two["result_r"] > 0
    assert ps.advance(plan, None, plan["time_stop"] + timedelta(minutes=31)) == {"t1_hit_at": None}
    late = ps.advance(plan, None, plan["time_stop"] + timedelta(days=1))
    assert late["closed_reason"] == "TIME" and late["result_r"] is None
    assert "≈" in scanner._index_scalp_plans_html([plan], closed=False)


@pytest.mark.parametrize("direction,sign", [("CE", 1), ("PE", -1)])
@pytest.mark.parametrize("t2", [130.0, None])
def test_prices_from_before_entry_cannot_trigger_a_plan(direction, sign, t2):
    """Seen at 10:02: the 10:00 bar's high / low may predate entry, so only its close counts."""
    px = lambda v: None if v is None else 100.0 + sign * (v - 100.0)
    plan = {"seen_at": datetime(2026, 12, 22, 10, 2), "time_stop": datetime(2026, 12, 22, 11, 0),
            "direction": direction, "t1_hit_at": None,
            "levels": {"index": {"ref": 100.0, "stop": px(90.0), "stop_pts": 10.0, "t1": px(115.0), "t2": px(t2)}}}
    t0, later = datetime(2026, 12, 22, 10, 0), datetime(2026, 12, 22, 10, 5)

    def bar(ts, close):                                # range spans stop, T1 and T2
        return pd.DataFrame({"high": [150.0], "low": [50.0], "close": [close]}, index=[ts])
    assert ps.advance(plan, bar(t0, 100.0), later) == {"t1_hit_at": None}
    stopped = ps.advance(plan, bar(t0, px(85.0)), later)
    assert (stopped["closed_reason"], stopped["result_r"]) == ("SL", -1.5)
    hit = ps.advance(plan, bar(t0, px(116.0)), later)
    assert hit["t1_hit_at"] == later and hit.get("closed_reason") == (None if t2 else "T1")
    full = ps.advance(plan, bar(later, 100.0), later + BAR)          # a bar wholly after entry: full range
    assert full["closed_reason"] == "SL" and full["result_r"] == -1.0

