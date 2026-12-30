"""DORE_AUTO_ENABLED switch and the manual runner."""
import importlib
import sys
import threading

import pytest

import scheduler.scan_worker as worker
from utils import db
from utils.dore_settings import dore_auto_enabled


@pytest.fixture
def reload_worker(monkeypatch):
    def _load(value):
        if value is None:
            monkeypatch.delenv("DORE_AUTO_ENABLED", raising=False)
        else:
            monkeypatch.setenv("DORE_AUTO_ENABLED", value)
        return importlib.reload(worker)
    yield _load
    monkeypatch.delenv("DORE_AUTO_ENABLED", raising=False)
    importlib.reload(worker)


def test_default_is_off(reload_worker):
    w = reload_worker(None)
    assert not dore_auto_enabled()
    names = [j[0] for j in w.JOBS]
    assert "dore_live_state" not in names and "fo_scan" not in names and "index_dore" not in names
    assert {"market_intelligence", "index_scalp", "stock_scalp", "stock_scalp_monitor"} <= set(names)
    intervals = {j[0]: j[2] for j in w.JOBS}
    assert intervals["stock_scalp"] == 300 and intervals["stock_scalp_monitor"] == 60
    assert intervals["market_intelligence"] == 180 and intervals["index_scalp"] == 60


def test_override_restores_stage2(reload_worker):
    assert "dore_live_state" in [j[0] for j in reload_worker("true").JOBS]


@pytest.mark.parametrize("enabled,expected", [(None, 0), ("true", 1)])
def test_retention_dore_pruning_follows_switch(reload_worker, monkeypatch, enabled, expected):
    w = reload_worker(enabled)
    import utils.scan_state as ss
    import utils.supabase_client as sc
    import utils.system_state as sys_state
    calls = {"dore": 0, "other": 0}
    stop = threading.Event()

    def other(*a, **k):
        calls["other"] += 1
        stop.set()
        return {}

    def dore(*a, **k):
        calls["dore"] += 1
        return {}

    monkeypatch.setattr(ss, "prune_all_snapshots", lambda: {})
    monkeypatch.setattr(sc, "prune_scan_snapshot_tables", other)
    for name in ("prune_oi_and_premium_history", "prune_iv_history", "prune_closed_dore_options_plans"):
        monkeypatch.setattr(sc, name, dore)
    monkeypatch.setattr(sys_state, "should_scheduler_run", lambda: True)
    monkeypatch.setattr(w.time, "sleep", lambda s: None)
    w._run_retention_loop(interval_secs=0, owner_event=stop)
    assert calls["other"] == 1
    assert calls["dore"] == expected * 3


@pytest.fixture
def runner(monkeypatch):
    sys.path.insert(0, "scripts")
    import run_dore
    for name in ("execute", "execute_returning", "executemany_values", "call_function", "connection", "get_pool"):
        monkeypatch.setattr(db, name, getattr(db, name))        # restored after the test
    run_dore.BLOCKED.clear()
    return run_dore


def test_dry_run_blocks_every_write_path(runner, monkeypatch):
    import utils.dore_live_state as dls

    def fake():
        db.execute("UPDATE dore_options_plans SET status='CLOSED'")
        db.upsert_rows("dore_options_plans", [{"a": 1}], ["a"])
        db.insert_rows("x", [{"a": 1}])
        return {"live_state": []}

    monkeypatch.setattr(dls, "refresh_dore_live_state", fake)
    assert runner.main(["--stage", "2"]) == 0
    assert runner.BLOCKED == ["execute", "executemany_values", "executemany_values"]
    with pytest.raises(RuntimeError):
        with db.connection():
            pass


def test_live_write_needs_confirmation(runner, monkeypatch):
    import utils.dore_live_state as dls
    ran = []
    monkeypatch.setattr(dls, "refresh_dore_live_state", lambda: ran.append(1))
    assert runner.main(["--stage", "2", "--live-write"], ask=lambda _: "yes") == 2
    assert not ran


def test_stage_is_required(runner):
    with pytest.raises(SystemExit):
        runner.main([])


def test_database_label_hides_credentials(runner, monkeypatch):
    monkeypatch.setattr(db, "_connection_string", lambda: "postgresql://user:secret@host.neon.tech/app")
    assert runner.database_label() == "host.neon.tech/app"
