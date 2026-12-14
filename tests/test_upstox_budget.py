"""[2026-12-14] Shared Upstox request budget, futures-candle cache, live-refresh quote filter."""
from __future__ import annotations

import time

import pandas as pd
import pytest

from utils import upstox_budget as ub
from utils.upstox_budget import UpstoxBudget


def _budget(**caps):
    b = UpstoxBudget()
    b.caps = {1: caps.get("sec", 1000), 60: caps.get("min", 1000), 1800: caps.get("half", 1000)}
    b.bulk_fraction = caps.get("bulk", 0.5)
    return b


def test_grants_until_the_minute_cap_then_refuses_without_waiting():
    b = _budget(min=10, bulk=1.0)
    assert all(b.acquire("t", priority="critical", max_wait=0) for _ in range(10))
    t0 = time.monotonic()
    assert b.acquire("t", priority="critical", max_wait=0.2) is False       # 11th does not fit
    assert time.monotonic() - t0 < 1.0


def test_bulk_gets_a_fraction_and_critical_keeps_the_rest():
    b = _budget(min=10, bulk=0.5)
    assert sum(b.acquire("bulk", priority="bulk", max_wait=0) for _ in range(10)) == 5
    assert all(b.acquire("pos", priority="critical", max_wait=0) for _ in range(5))   # not starved


def test_a_refused_bulk_call_fails_the_rest_of_the_burst_fast():
    b = _budget(min=4, bulk=0.5)
    assert b.acquire("c", priority="bulk", max_wait=0) and b.acquire("c", priority="bulk", max_wait=0)
    t0 = time.monotonic()
    results = [b.acquire("c", priority="bulk", max_wait=5.0) for _ in range(50)]
    assert not any(results) and time.monotonic() - t0 < 1.0     # 50 more calls refused in well under a second


def test_429_pauses_every_caller_with_doubling_length():
    b = _budget()
    b.note_429("candle")
    first = b._cooldown_until - time.monotonic()
    assert 4.0 < first <= 5.1
    assert b.acquire("x", priority="critical", max_wait=0) is False      # paused
    b.note_429("candle")
    assert b._cooldown_s == 10.0


def test_window_slides_old_calls_age_out():
    b = _budget(sec=3, bulk=1.0)
    assert all(b.acquire("t", priority="critical", max_wait=0) for _ in range(3))
    assert b.acquire("t", priority="critical", max_wait=0) is False
    time.sleep(1.05)
    assert b.acquire("t", priority="critical", max_wait=0) is True


def test_critical_context_manager_sets_priority():
    assert ub.current_priority() == "bulk"
    with ub.critical():
        assert ub.current_priority() == "critical"
    assert ub.current_priority() == "bulk"


def test_default_caps_sit_under_upstoxs_documented_limits():
    b = UpstoxBudget()
    assert b.caps[60] < 500 and b.caps[1800] < 2000 and b.caps[1] <= 50


# ── futures candles: bigger cache, failures not cached ────────────────────────
def test_empty_futures_result_is_not_cached_and_a_good_one_is(monkeypatch):
    import utils.upstox_client as uc
    calls = {"n": 0}
    answers = [pd.DataFrame(), pd.DataFrame({"close": [1.0, 2.0]})]

    def fake(symbol, interval="1d"):
        calls["n"] += 1
        return answers[min(calls["n"] - 1, 1)]

    monkeypatch.setattr(uc, "_fetch_futures_ohlcv_uncached", fake)
    uc._fetch_futures_ohlcv_cached.clear()
    assert uc.fetch_futures_ohlcv_upstox("ZZTEST").empty            # failure: returned, not stored
    assert not uc.fetch_futures_ohlcv_upstox("ZZTEST").empty        # next call retries and succeeds
    assert not uc.fetch_futures_ohlcv_upstox("ZZTEST").empty        # now cached
    assert calls["n"] == 2


def test_futures_cache_holds_the_whole_fo_universe():
    import utils.upstox_client as uc
    assert uc._fetch_futures_ohlcv_cached.__wrapped__ is not None
    # 157 symbols today; the old limit of 40 evicted ~117 of them every 5-minute scan
    import inspect
    assert "max_entries=400" in inspect.getsource(uc).split("def _fetch_futures_ohlcv_cached")[0][-200:]


# ── live refresh: only plans that are tracked or could be ─────────────────────
def test_live_quotes_skip_plans_that_can_never_enter():
    from utils.dore_live_state import _needs_live_quote

    def key(sym, d, strike, exp):
        return (sym, d, round(float(strike or 0.0), 1), exp)

    base = {"direction": "CE", "primary": {"strike": 100.0}, "expiry": "2026-12-29"}
    hc = dict(base, symbol="TCS", confidence_score=82.0)
    low = dict(base, symbol="INFY", confidence_score=60.0)
    idx = dict(base, symbol="NIFTY", confidence_score=95.0)
    spread = dict(base, symbol="WIPRO", confidence_score=90.0, structure="DEBIT_SPREAD")
    carried = dict(base, symbol="ITC", confidence_score=10.0, _carried_forward=True)
    tracked_low = dict(base, symbol="LT", confidence_score=50.0)
    tracked = {key("LT", "CE", 100.0, "2026-12-29")}

    assert _needs_live_quote(hc, set(), key) is True
    assert _needs_live_quote(low, set(), key) is False
    assert _needs_live_quote(idx, set(), key) is False
    assert _needs_live_quote(spread, set(), key) is False
    assert _needs_live_quote(carried, set(), key) is True
    assert _needs_live_quote(tracked_low, tracked, key) is True      # already tracked: keep quoting it


def test_live_refresh_runs_at_critical_priority(monkeypatch):
    import utils.dore_live_state as dls
    seen = {}

    def fake(cfg=None):
        seen["p"] = ub.current_priority()
        return {"ok": True}

    monkeypatch.setattr(dls, "_refresh_dore_live_state", fake)
    assert dls.refresh_dore_live_state() == {"ok": True} and seen["p"] == "critical"
    assert ub.current_priority() == "bulk"
