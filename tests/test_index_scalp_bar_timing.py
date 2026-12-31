"""A newly closed 5-minute bar must not wait out the previous result's cache."""
from datetime import datetime

from utils import index_scalp as sc


def test_slot_changes_just_after_each_close():
    at = lambda m, s: datetime(2026, 12, 31, 10, m, s)
    assert sc.bar_slot(at(4, 59)) == sc.bar_slot(at(5, 4)) == at(0, 0)
    assert sc.bar_slot(at(5, 5)) == at(5, 0)
    assert sc.seconds_to_next_bar(at(4, 30)) == 35
    assert sc.seconds_to_next_bar(at(5, 5)) == 300


def test_cache_recomputes_on_a_new_bar_only(monkeypatch):
    from utils import time_utils
    calls, clock = [], [datetime(2026, 12, 31, 10, 4, 40)]
    monkeypatch.setattr(sc, "compute_index_scalps", lambda: calls.append(1) or {})
    monkeypatch.setattr(time_utils, "now_ist", lambda: clock[0])
    sc._cached_for_slot.clear()
    sc.cached_index_scalps(), sc.cached_index_scalps()
    clock[0] = datetime(2026, 12, 31, 10, 5, 6)
    sc.cached_index_scalps()
    assert len(calls) == 2
    sc._cached_for_slot.clear()
