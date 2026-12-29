"""Forward validation and fills against a real PostgreSQL (pgserver, requirements-dev.txt)."""
import tempfile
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
    assert status == {"pending": 0, "completed": 1, "unavailable": 0}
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
