"""The before/after harness (scripts/compare_dore_greeks_regression.py): its classification and comparison logic,
and the determinism of its fixtures. The end-to-end baseline-vs-HEAD run is a developer tool, not a CI assertion
(a later, legitimate production change would fail it forever); set RUN_DORE_REGRESSION=1 to run it here."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("compare_dore_greeks_regression", ROOT / "scripts" / "compare_dore_greeks_regression.py")
H = importlib.util.module_from_spec(SPEC)
sys.modules["compare_dore_greeks_regression"] = H
SPEC.loader.exec_module(H)


def _doc(**over):
    base = {"settings_defaults": {"a": 1}, "plans": {"default": {"c00": {"type": "plan", "plan": {
        "stop_loss": 10.0, "confidence_score": 80.0, "greeks": {"ok": True, "delta": 0.4}, "reasons": ["Trend up", "Gamma blast: high"]}}}},
        "ranking": {"default": ["A|CE|100"]}, "meta": {}}
    base.update(over)
    return base


def _cls(b, c):
    return {d["path"]: d["class"] for d in H.compare(b, c)["diffs"]}


def test_identical_documents_have_no_differences():
    assert H.compare(_doc(), _doc())["diffs"] == []


def test_greeks_payload_changes_are_expected_and_decision_changes_are_not():
    cur = _doc()
    cur["plans"]["default"]["c00"]["plan"]["greeks"] = {"ok": True, "delta": 0.41, "attrib": {"x": 1}}
    cur["plans"]["default"]["c00"]["plan"]["stop_loss"] = 10.5
    got = _cls(_doc(), cur)
    assert got["plans/default/c00/plan/greeks/delta"] == "EXPECTED"
    assert got["plans/default/c00/plan/greeks/attrib/x"] == "EXPECTED"
    assert got["plans/default/c00/plan/stop_loss"] == "UNEXPECTED"


def test_a_new_unknown_field_is_unexpected_not_ignored():
    cur = _doc()
    cur["plans"]["default"]["c00"]["plan"]["brand_new_score"] = 3
    assert _cls(_doc(), cur)["plans/default/c00/plan/brand_new_score"] == "UNEXPECTED"


def test_reason_lines_split_into_production_and_diagnostic():
    cur = _doc()
    cur["plans"]["default"]["c00"]["plan"]["reasons"] = ["Trend up", "Gamma blast: high", "Gamma blast: extra"]
    assert _cls(_doc(), cur) == {"plans/default/c00/plan/reasons[diagnostic]": "EXPECTED"}
    cur["plans"]["default"]["c00"]["plan"]["reasons"] = ["Trend up CHANGED", "Gamma blast: high"]
    assert _cls(_doc(), cur) == {"plans/default/c00/plan/reasons[production]": "UNEXPECTED"}


def test_plan_becoming_a_rejection_is_unexpected():
    cur = _doc()
    cur["plans"]["default"]["c00"] = {"type": "rejection", "rejection": {"reason": "x"}}
    assert any(c == "UNEXPECTED" for c in _cls(_doc(), cur).values())


def test_opt_in_variant_decision_changes_are_opt_in_but_greeks_payload_stays_expected():
    b, c = _doc(), _doc()
    for d in (b, c):
        d["plans"]["greeks_gate_strict"] = json.loads(json.dumps(d["plans"]["default"]))
    c["plans"]["greeks_gate_strict"]["c00"] = {"type": "rejection", "rejection": {"reason": "gate"}}
    got = _cls(b, c)
    assert got["plans/greeks_gate_strict/c00/type"] == "OPT-IN"
    assert got["plans/greeks_gate_strict/c00/plan/confidence_score"] == "OPT-IN"
    assert "UNEXPECTED" not in got.values()
    c2 = json.loads(json.dumps(b))
    c2["plans"]["greeks_gate_strict"]["c00"]["plan"]["greeks"]["delta"] = 0.5
    assert set(_cls(b, c2).values()) == {"EXPECTED"}


def test_changed_default_and_new_settings_are_judged():
    b, c = _doc(), _doc()
    c["settings_defaults"] = {"a": 2, "enable_greeks_new_thing": True, "stop_pct_new": 5}
    got = _cls(b, c)
    assert got["settings_defaults/a"] == "UNEXPECTED"
    assert got["settings_defaults/enable_greeks_new_thing"] == "EXPECTED"
    assert got["settings_defaults/stop_pct_new"] == "UNEXPECTED"
    c["settings_defaults"] = {}
    assert _cls(b, c)["settings_defaults/a"] == "UNEXPECTED"


def test_ranking_change_is_unexpected():
    c = _doc()
    c["ranking"]["default"] = ["B|CE|100", "A|CE|100"]
    assert any(v == "UNEXPECTED" for k, v in _cls(_doc(), c).items() if k.startswith("ranking/"))


def test_render_fails_on_unexpected_and_only_on_unexpected():
    res = {"compared": 5, "diffs": [{"path": "p", "baseline": 1, "current": 2, "class": "UNEXPECTED", "why": "w"}]}
    meta = {"baseline": ("a" * 40, "base"), "current": ("b" * 40, "cur")}
    summ = {"input_cases": 1, "variants": ["default"], "default_outcomes_current": {}, "default_outcomes_baseline": {}}
    text, code = H.render(meta, summ, res, False, False)
    assert code == 1 and "FAIL" in text and "p" in text
    res["diffs"][0]["class"] = "OPT-IN"
    assert H.render(meta, summ, res, False, False)[1] == 0 and H.render(meta, summ, res, False, True)[1] == 1
    res["diffs"][0]["class"] = "EXPECTED"
    assert H.render(meta, summ, res, False, True)[1] == 0


def test_coverage_gap_detection():
    ex = {k: 1 for k in H.REQUIRED_COVERAGE}
    assert H.coverage_gaps(ex) == []
    ex["plans closed by the stop"] = 0
    assert H.coverage_gaps(ex) == ["plans closed by the stop"]


def test_jsonable_never_emits_invalid_json_numbers():
    out = H.jsonable({"a": float("nan"), "b": float("inf"), "c": [1.5, -float("inf")]})
    assert out == {"a": "NaN", "b": "Infinity", "c": [1.5, "-Infinity"]}
    json.dumps(out, allow_nan=False)


def test_fixtures_are_seeded_and_valid_chains_are_priced_consistently():
    a, b = H.build_cases(), H.build_cases()
    assert a == b and len(a) == 54
    import datetime as dt
    case = next(c for c in a if c["greeks_mode"] == "valid")
    x1, x2 = H.build_inputs(case, dt.date(2026, 12, 21)), H.build_inputs(case, dt.date(2026, 12, 21))
    assert x1 == x2
    row = next(iter(x1[2]["strike_premiums"].values()))
    assert 0 < row["ce_delta"] < 1 and row["pe_delta"] < 0 and row["ce_theta"] < 0


def _driver(tree):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UPSTOX", "NEON", "SUPABASE", "DATABASE"))}
    env.update(PYTHONHASHSEED="0", TZ="UTC", PYTHONPATH=str(tree), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_dore_greeks_regression.py"), "--driver"],
                       cwd=tree, env=env, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-1500:]
    return json.loads(r.stdout[r.stdout.index("\n@@JSON@@") + 9:])


def test_driver_is_deterministic_and_reaches_the_required_paths():
    a, b = _driver(ROOT), _driver(ROOT)
    assert a == b                                          # same inputs, frozen clock, no network
    assert H.coverage_gaps(a["exercised"]) == [], a["exercised"]


@pytest.mark.skipif(os.environ.get("RUN_DORE_REGRESSION") != "1", reason="developer tool; set RUN_DORE_REGRESSION=1")
def test_end_to_end_baseline_vs_worktree():
    assert H.main(["--current", "WORKTREE"]) == 0
