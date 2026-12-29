"""Forward validation and fills against a real PostgreSQL (pgserver, requirements-dev.txt)."""
import tempfile
import threading
from datetime import datetime, timedelta

import pandas as pd
import pytest

pgserver = pytest.importorskip("pgserver")

from test_dore_gamma_blast import _plan                                    # noqa: E402
from test_index_scalp import BAR, _chain_for, _day, _series                # noqa: E402
from test_index_scalp_persistence import _bar, _setup, _sync               # noqa: E402
from utils import db                                                       # noqa: E402
from utils import index_scalp_persistence as ps                            # noqa: E402
from utils import option_validation as ov                                  # noqa: E402
from utils import position_accounting as pa                                # noqa: E402
from utils.dore_options_engine import DoreOptionsSettings                  # noqa: E402


@pytest.fixture(scope="module")
def server():
    srv = pgserver.get_server(tempfile.mkdtemp(), cleanup_mode="stop")
    yield srv
    srv.cleanup()


@pytest.fixture
def pg(server, monkeypatch):
    monkeypatch.setenv("NEON_DATABASE_URL", server.get_uri())
    assert db.is_available()
    schema = ps.INDEX_SCALP_SCHEMA_SQL + ov.VALIDATION_SCHEMA_SQL + pa.FILLS_SCHEMA_SQL
    for table in ("index_scalp_plans", "option_validation_log", "option_trade_fills"):
        db.execute(f"DROP TABLE IF EXISTS {table}")
    for stmt in "\n".join(l for l in schema.splitlines() if not l.startswith("--")).split(";"):
        if stmt.strip():
            db.execute(stmt)


def test_scalp_prediction_is_pending_then_reconciled_on_close(pg):
    td, now, res, rows = _setup()
    store = ps.DbStore()
    _sync(store, res, _series(td), rows, now)
    (pred,) = ov.records("scalp_prediction")
    assert pred["completed_at"] is None and 0 <= pred["payload"]["p_t1"] <= 1
    assert ov.calibration(ov.records("scalp_prediction"))["n"] == 0
    _sync(store, res, _series(td), rows, now + timedelta(minutes=2))
    sample = ov.records("scalp_forecast")[0]["payload"]
    assert sample["observed"] > 0 and sample["predicted"] >= 0
    stop = res["levels"]["index"]["stop"]
    _sync(store, {"status": "NO_SIGNAL"}, _bar(pd.Timestamp(now), stop - 5, stop + 1), rows, now + BAR)
    (done,) = ov.records("scalp_prediction")
    assert done["outcome"]["t1_hit"] is False and done["outcome"]["reason"] == "SL"
    assert ov.calibration([done])["n"] == 1 and ov.status_counts([done])["completed"] == 1


def test_dore_picks_pending_then_priced_independently(pg):
    plan = _plan(DoreOptionsSettings())
    plan.analytics.update(ranked_strike=plan.analytics["baseline_strike"] + 50, ranked_debit=100.0,
                          baseline_debit=200.0)
    made = datetime(2026, 12, 21, 10, 0)
    plan.expiry = "2026-12-31"
    ov.log_dore_shadow(plan, made)
    ov.log_dore_shadow(plan, made + timedelta(hours=1))
    asked = []

    def price(symbol, leg, strike, expiry, day):
        asked.append(strike)
        return 220.0 if strike == plan.analytics["baseline_strike"] else 150.0

    assert ov.reconcile_dore(made + timedelta(hours=2), price)["pending"] == 1 and not asked
    status = ov.reconcile_dore(datetime(2026, 12, 24, 16, 0), price)
    assert status == {"pending": 0, "completed": 1, "unavailable": 0, "not_reached": 0}
    out = ov.records("dore_pick")[0]["outcome"]
    assert out["baseline_return_pct"] == 10.0 and out["ranked_return_pct"] == 50.0 and out["differs"]


def test_unpriceable_pick_is_unavailable_only_after_expiry(pg):
    plan = _plan(DoreOptionsSettings())
    plan.expiry = "2026-12-24"
    ov.log_dore_shadow(plan, datetime(2026, 12, 21, 10, 0))
    assert ov.reconcile_dore(datetime(2026, 12, 23, 16, 0), lambda *a: None)["pending"] == 1
    assert ov.reconcile_dore(datetime(2026, 12, 29, 16, 0), lambda *a: None)["unavailable"] == 1


def test_fills_round_trip_and_duplicate_protection(pg):
    at = datetime(2026, 12, 29, 10, 0)
    assert pa.record_fill("p", "x", "BUY", 75, 100.0, at, "A", "t1", 99.0)
    assert pa.record_fill("p", "x", "BUY", 75, 100.0, at, "A", "t1", 99.0) is False
    with pytest.raises(ValueError):
        pa.record_fill("p", "x", "SELL", 100, 100.0, at, "B")
    fills = pa.load_fills()
    assert len(fills) == 1 and pa.account(fills)["open_qty"] == 75
    assert ov.slippage(fills)["mean_pct"] == pytest.approx(1.01, abs=0.001)


# ── V3.2: premium forecast capture and reconciliation ─────────────
def _minted():
    td, now, res, rows = _setup()
    store = ps.DbStore()
    _sync(store, res, _series(td), rows, now)
    return td, now, res, rows, store


def _by_level():
    return {r["payload"]["level"]: r for r in ov.records("scalp_premium")}


def test_premium_forecasts_are_captured_at_entry_then_settled(pg):
    td, now, res, rows, store = _minted()
    assert set(_by_level()) == {"T1", "SL", "T2"} and not any(r["completed_at"] for r in _by_level().values())
    lv = res["levels"]["index"]                                                   # a PE
    idle = {"status": "NO_SIGNAL"}
    _sync(store, idle, _bar(pd.Timestamp(now), lv["t1"] - 1, lv["ref"]), rows, now + BAR)
    got = _by_level()
    assert got["T1"]["outcome"]["observed"] > 0 and got["SL"]["completed_at"] is None
    bars = pd.concat([_bar(pd.Timestamp(now), lv["t1"] - 1, lv["ref"]), _bar(pd.Timestamp(now) + BAR, lv["ref"], lv["stop"] + 1)])
    _sync(store, idle, bars, rows, now + 2 * BAR)
    got = _by_level()
    assert got["SL"]["outcome"]["observed"] > 0 and got["T2"]["outcome"]["not_reached"]
    assert got["T1"]["outcome"] == _by_level()["T1"]["outcome"]                   # completed records never change
    report = ov.premium_forecast(ov.records("scalp_premium"))
    assert report["pending"] == 0 and report["by_level"]["SL"]["n"] == 1
    assert report["by_level"]["SL"]["status"].startswith("insufficient")


def test_late_touch_is_unavailable_and_sweep_recovers_lost_writes(pg):
    td, now, res, rows, store = _minted()
    db.execute("DELETE FROM option_validation_log")                               # as if the writes had failed
    stop = res["levels"]["index"]["stop"]
    plan = store.load_open()[0]
    store.update(plan["plan_id"], ps.advance(plan, _bar(pd.Timestamp(now), stop - 5, stop + 1), now + BAR))
    ov.sweep_scalp(store, now + timedelta(hours=1))
    ov.sweep_scalp(store, now + timedelta(hours=2))
    got = _by_level()
    assert len(ov.records("scalp_premium")) == 3 and got["SL"]["outcome"]["unavailable"]
    assert got["T1"]["outcome"]["not_reached"] and ov.records("scalp_prediction")[0]["outcome"]["reason"] == "SL"


# ── V3.2: fills under concurrency ─────────────────────────────────
def _race(calls):
    gate, out = threading.Barrier(len(calls)), []

    def run(kwargs):
        gate.wait()
        try:
            out.append(pa.record_fill(**kwargs))
        except ValueError:
            out.append("rejected")
    threads = [threading.Thread(target=run, args=(c,)) for c in calls]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out


def _call(side, qty, order, fill="", price=100.0, pos="p"):
    return dict(position_id=pos, label="x", side=side, qty=qty, price=price, at=datetime(2026, 12, 29, 10),
                order_id=order, fill_id=fill)


def test_concurrent_resubmission_stores_one_fill(pg):
    out = _race([_call("BUY", 75, "A", "t1")] * 6)
    assert sorted(out, key=str) == [False] * 5 + [True] and len(pa.load_fills()) == 1


def test_concurrent_sells_cannot_oversell(pg):
    pa.record_fill(**_call("BUY", 75, "A"))
    out = _race([_call("SELL", 75, f"S{i}") for i in range(5)])
    assert out.count(True) == 1 and out.count("rejected") == 4
    assert pa.account(pa.load_fills())["open_qty"] == 0


def test_same_trade_id_for_two_positions_is_rejected_not_dropped(pg):
    out = _race([_call("BUY", 75, "A", "t1", pos="p"), _call("BUY", 75, "B", "t1", pos="q")])
    assert sorted(out, key=str) == [True, "rejected"]
