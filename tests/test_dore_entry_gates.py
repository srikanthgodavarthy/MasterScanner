"""Entry-quality gates (2026-12-02): min entry premium + max pre-entry wait."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from utils.dore_options_engine import DORE_OPTIONS_DEFAULTS as D
from utils.dore_options_persistence import entry_gate_violations, _minutes_since

NOW = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)


def _ago(minutes):
    return (NOW - timedelta(minutes=minutes)).isoformat()


def S(**kw):
    return replace(D, **kw)


def test_defaults_are_shadow_mode():
    assert D.min_entry_premium == 25.0 and D.min_entry_premium_enforce is False
    assert D.max_pre_entry_wait_minutes == 60.0 and D.max_pre_entry_wait_enforce is False


def test_clean_plan_has_no_violations():
    assert entry_gate_violations(_ago(10), 40.0, NOW, D) == []


def test_low_premium_flagged_shadow_then_enforced():
    v = entry_gate_violations(_ago(10), 12.0, NOW, D)
    assert [(c, e) for c, _, e in v] == [("MIN_PREMIUM", False)]
    v = entry_gate_violations(_ago(10), 12.0, NOW, S(min_entry_premium_enforce=True))
    assert [(c, e) for c, _, e in v] == [("MIN_PREMIUM", True)]


def test_premium_boundary_is_inclusive():
    assert entry_gate_violations(_ago(1), 25.0, NOW, D) == []
    assert entry_gate_violations(_ago(1), 24.99, NOW, D)[0][0] == "MIN_PREMIUM"


def test_long_wait_flagged_and_boundary():
    assert entry_gate_violations(_ago(60), 40.0, NOW, D) == []          # exactly the cap: allowed
    v = entry_gate_violations(_ago(61), 40.0, NOW, S(max_pre_entry_wait_enforce=True))
    assert [(c, e) for c, _, e in v] == [("MAX_WAIT", True)]


def test_both_rules_can_fire_independently():
    v = entry_gate_violations(_ago(300), 5.0, NOW, S(min_entry_premium_enforce=True))
    assert {c: e for c, _, e in v} == {"MIN_PREMIUM": True, "MAX_WAIT": False}


def test_zero_disables_each_rule():
    assert entry_gate_violations(_ago(999), 1.0, NOW, S(min_entry_premium=0, max_pre_entry_wait_minutes=0)) == []


def test_missing_or_bad_inputs_fail_open():
    assert entry_gate_violations("", None, NOW, D) == []
    assert entry_gate_violations("not-a-date", None, NOW, D) == []
    assert entry_gate_violations(_ago(5), "x", NOW, D) == []             # bad premium -> []
    assert _minutes_since(None) is None


def test_naive_timestamp_treated_as_utc():
    naive = (NOW - timedelta(minutes=90)).replace(tzinfo=None).isoformat()
    assert entry_gate_violations(naive, 40.0, NOW, D)[0][0] == "MAX_WAIT"


def test_wait_check_without_premium_only_checks_wait():
    assert entry_gate_violations(_ago(5), None, NOW, S(max_pre_entry_wait_enforce=True)) == []
    assert entry_gate_violations(_ago(90), None, NOW, S(max_pre_entry_wait_enforce=True))[0][0] == "MAX_WAIT"
