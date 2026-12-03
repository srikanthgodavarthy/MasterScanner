"""
tests/test_cv4_activation_gate.py
[2026-12-03, SG request] A plan may only activate (WAITING -> ACTIVE) when its CV4 composite
((Leadership + Conviction + Entry Quality) / 3, unrounded, frozen at mint) is >= 60.

  * composite < 60 -> an entry cross leaves the plan WAITING; >= 60 (incl. exactly 60) activates;
  * a blocked plan can still be stopped out before entry and can still expire;
  * plans with no CV4 scores (all three pillars 0: MOM / legacy rows) are exempt;
  * MIN_CV4_COMPOSITE_TO_ACTIVATE = 0 disables the gate;
  * already ACTIVE / T1_HIT plans are never affected.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

import utils.setup_persistence as sp
from utils.setup_persistence import (
    SetupPlan, SetupPlanStatus as S, activation_allowed, advance_lifecycle, cv4_composite_locked,
)

TODAY = date(2026, 12, 3)
TS = TODAY.isoformat()


def _plan(ls, cv, eq, status=S.WAITING, age_days=1, source="LS"):
    d = (TODAY - timedelta(days=age_days)).isoformat()
    return SetupPlan(
        setup_id="g1", symbol="TEST", source=source, status=status,
        first_seen_date=d, first_actionable_date=d,
        entry_locked=100.0, sl_locked=95.0, t1_locked=110.0, t2_locked=120.0, t3_locked=130.0,
        locked_leadership=ls, locked_conviction=cv, locked_entry_quality=eq,
    )


def _cross_entry(p):
    return advance_lifecycle(p, 101.0, TS, bar_low=99.0, bar_high=101.5)


def test_floor_default_is_60():
    assert sp.MIN_CV4_COMPOSITE_TO_ACTIVATE == 60.0


def test_composite_is_unrounded_mean_of_locked_pillars():
    assert cv4_composite_locked(_plan(70, 74, 53)) == pytest.approx(65.6667, abs=1e-3)
    assert cv4_composite_locked(_plan(0, 0, 0)) is None


@pytest.mark.parametrize("ls,cv,eq,ok", [
    (60, 60, 60, True),     # exactly 60.0 -> allowed
    (60, 60, 61, True),
    (60, 60, 59, False),    # 59.67 -> blocked (unrounded)
    (70, 74, 53, True),     # 65.67
    (55, 58, 50, False),    # 54.33
])
def test_boundary(ls, cv, eq, ok):
    assert activation_allowed(_plan(ls, cv, eq)) is ok


def test_below_floor_entry_cross_stays_waiting():
    p = _plan(55, 58, 50)
    changed, _ = _cross_entry(p)
    assert changed is False
    assert p.status == S.WAITING and not p.activated_at


def test_at_or_above_floor_entry_cross_activates():
    p = _plan(60, 60, 60)
    changed, reason = _cross_entry(p)
    assert changed and p.status == S.ACTIVE and p.activated_at
    assert reason.startswith("Entry triggered at")


def test_blocked_plan_can_still_stop_out_before_entry():
    p = _plan(55, 58, 50)
    advance_lifecycle(p, 94.0, TS, bar_low=93.0, bar_high=94.5)
    assert p.status == S.CLOSED and "before entry triggered" in p.status_reason


def test_blocked_plan_can_still_expire():
    p = _plan(55, 58, 50, age_days=60)
    advance_lifecycle(p, 101.0, TS, bar_low=99.0, bar_high=101.5)
    assert p.status == S.EXPIRED


def test_blocked_plan_activates_later_never_if_score_is_frozen():
    p = _plan(55, 58, 50)
    for _ in range(3):
        _cross_entry(p)
    assert p.status == S.WAITING


def test_no_cv4_scores_is_exempt():
    for source in ("MOM", "LS", "FP"):
        p = _plan(0, 0, 0, source=source)
        _cross_entry(p)
        assert p.status == S.ACTIVE, source


def test_setting_zero_disables_gate(monkeypatch):
    monkeypatch.setattr(sp, "MIN_CV4_COMPOSITE_TO_ACTIVATE", 0)
    p = _plan(10, 10, 10)
    _cross_entry(p)
    assert p.status == S.ACTIVE


def test_floor_is_configurable(monkeypatch):
    monkeypatch.setattr(sp, "MIN_CV4_COMPOSITE_TO_ACTIVATE", 70.0)
    p = _plan(70, 74, 53)            # 65.67 < 70
    _cross_entry(p)
    assert p.status == S.WAITING


def test_already_active_plan_is_never_affected():
    p = _plan(55, 58, 50, status=S.ACTIVE)
    advance_lifecycle(p, 109.0, TS, bar_low=108.0, bar_high=110.5)
    assert p.status == S.T1_HIT
    q = _plan(55, 58, 50, status=S.T1_HIT)
    advance_lifecycle(q, 119.0, TS, bar_low=118.0, bar_high=121.0)
    assert q.status == S.CLOSED
