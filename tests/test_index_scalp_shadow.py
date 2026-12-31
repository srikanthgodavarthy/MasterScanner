"""The reversal detector in shadow mode: it records, and changes nothing."""
import copy
import importlib.util
import os
from dataclasses import replace
from datetime import datetime

import pandas as pd
import pytest

from test_index_scalp_reversal import _bars
from utils import index_scalp as sc
from utils import index_scalp_reversal as rev
from utils import index_scalp_shadow as shadow

S = sc.DEFAULT_SETTINGS
LIVE = {"status": "SIGNAL", "direction": "PE", "reason": "", "direction_read": {"atr": 20.0}}


def _run(sign=1, write=None):
    """Feed one reversal minute by minute; returns (rows, live results seen)."""
    rev.reset_caches()
    shadow._seen.clear()
    df, rows, live = _bars(sign), [], copy.deepcopy(LIVE)
    live["direction"] = "PE" if sign > 0 else "CE"
    before = copy.deepcopy(live)
    for i in range(30, len(df) + 1):
        now = (df.index[i - 1] + rev.MINUTE).to_pydatetime()
        load = lambda futures, i=i: df.iloc[:i]
        load.key = f"T{sign}"
        shadow.observe("NIFTY", live, load, now, S, write or rows.append)
    assert live == before                                    # read, never written
    return rows


@pytest.mark.parametrize("sign,new", [(1, "CE"), (-1, "PE")])
def test_watch_and_signal_are_logged_once(sign, new):
    rows = _run(sign)
    kinds = [r["kind"] for r in rows]
    assert "watch" in kinds and "signal" in kinds and len({r["event_id"] for r in rows}) == len(rows)
    assert all(r["direction"] == new for r in rows)
    assert next(r for r in rows if r["kind"] == "watch")["data"]["would_suppress"] is True
    sig = next(r for r in rows if r["kind"] == "signal")["data"]
    assert sig["extreme"] and sig["stops_to_extreme"] > 0 and sig["live_direction"] != new


def test_a_missing_table_is_quiet():
    def broken(row):
        raise RuntimeError('relation "index_scalp_reversal_shadow" does not exist')
    _run(write=broken)
    assert not shadow._seen                                  # retried later


def test_live_results_are_identical_with_the_shadow_on_or_off(monkeypatch):
    started = []
    monkeypatch.setattr(shadow, "start", lambda results, now, S_: started.append(results))
    monkeypatch.setattr(sc, "_fetch_bars", lambda index, futures: pd.DataFrame())
    monkeypatch.setattr(sc, "_lot_sizes", lambda indices, day: {})

    class Store:
        def load_open(self): return []
        def load_closed(self, n=30): return []
    run = lambda on: sc.compute_index_scalps(datetime(2026, 12, 22, 11, 0), replace(S, reversal_shadow=on),
                                             store=Store())
    off = run(False)
    assert not started
    assert run(True) == off and len(started) == 1


def _report():
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "reversal_shadow_report.py")
    spec = importlib.util.spec_from_file_location("shadow_report", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_scores_from_after_the_sighting_with_both_stops():
    t = datetime(2026, 12, 22, 10, 0)
    bars = pd.DataFrame({"open": [90.0, 100.0, 100.0], "high": [200.0, 101.0, 135.0], "low": [0.0, 88.0, 99.0],
                         "close": [90.0, 100.0, 130.0]},
                        index=[t, t + rev.MINUTE, t + 2 * rev.MINUTE])
    row = {"index_name": "NIFTY", "direction": "CE", "logged_at": t + rev.MINUTE / 2,
           "data": {"atr_5m": 10.0, "extreme": 85.0, "in_entry_window": True, "stretched": False}}
    by_stop = {x["stop"]: x for x in _report().score(row, bars)}
    assert by_stop["atr"]["r_t1"] == -1.0                    # the 88 low takes out a 10-point stop
    assert by_stop["extreme"]["t1_hit"] and by_stop["extreme"]["r_t1"] == pytest.approx(15 / 16)
