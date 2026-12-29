"""The futures-key lookup copies the instrument master, so it must not run on every scalp refresh."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest

from utils import time_utils
from utils import upstox_client as uc


@pytest.fixture
def env(monkeypatch):
    e = {"seen": [], "keys": {"NIFTY": "F1"}, "secs": 0.0, "now": datetime(2026, 12, 29, 10, 0)}

    def resolve(symbol):
        e["seen"].append(symbol)
        value = e["keys"].get(symbol)
        if isinstance(value, Exception):
            raise value
        return value
    uc._FUT_KEY_CACHE.clear()
    monkeypatch.setattr(uc, "_resolve_futures_key", resolve)
    monkeypatch.setattr(uc, "_clock", lambda: e["secs"])
    monkeypatch.setattr(time_utils, "now_ist", lambda: e["now"])
    yield e
    uc._FUT_KEY_CACHE.clear()


def _get(symbol="NIFTY"):
    return uc.resolve_futures_instrument_key(symbol)


def test_hit_is_reused_until_its_ttl(env):
    assert [_get(), _get()] == ["F1", "F1"] and len(env["seen"]) == 1
    env["keys"]["NIFTY"], env["secs"] = "F2", 3600.0
    assert _get() == "F2" and len(env["seen"]) == 2


@pytest.mark.parametrize("value", [None, RuntimeError("download failed")])
def test_miss_and_failure_are_cached_briefly(env, value):
    env["keys"]["SENSEX"] = value
    assert [_get("SENSEX") for _ in range(3)] == [None] * 3 and len(env["seen"]) == 1
    env["keys"]["SENSEX"], env["secs"] = "S1", 299.0
    assert _get("SENSEX") is None
    env["secs"] = 300.0
    assert _get("SENSEX") == "S1" and len(env["seen"]) == 2


def test_new_master_or_new_day_invalidates(env):
    _get()
    env["keys"]["NIFTY"] = "F2"
    uc._note_master_download()
    assert _get() == "F2"
    env["keys"]["NIFTY"], env["now"] = "F3", datetime(2026, 12, 30, 9, 15)
    assert _get() == "F3" and len(env["seen"]) == 3


def test_concurrent_misses_resolve_once(env, monkeypatch):
    gate = threading.Barrier(8)

    def slow(symbol):
        env["seen"].append(symbol)
        time.sleep(0.05)
        return "F1"
    monkeypatch.setattr(uc, "_resolve_futures_key", slow)

    def call(_):
        gate.wait()
        return _get()
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(call, range(8))) == ["F1"] * 8
    assert env["seen"] == ["NIFTY"]
