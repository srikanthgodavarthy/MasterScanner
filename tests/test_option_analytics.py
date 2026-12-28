"""Shared option maths, DORE ranking and the on-demand panel data."""
from datetime import datetime, timedelta

import pytest

from test_dore_gamma_blast import _chain, _plan
from utils import option_analytics as oa
from utils import option_analytics_live as live
from utils.dore_options_engine import DoreOptionsSettings, _greek_primary


def test_implied_vol_round_trip_and_bad_price():
    p = oa.bs_price(25000, 25100, 5 / 365, 0.13, True)
    assert oa.implied_vol(p, 25000, 25100, 5 / 365, True) == pytest.approx(0.13)
    assert oa.implied_vol(26000, 25000, 25100, 5 / 365, True) is None


def test_projection_includes_gamma_and_theta():
    T, iv = 2 / 365, 0.13
    p = oa.bs_price(25000, 25000, T, iv, True)
    delta = oa.bs_greeks(25000, 25000, T, iv, True)["delta"]
    assert oa.project_premium(p, 25000, 25200, 25000, T, iv, True, 0) > p + 200 * delta    # gamma
    assert oa.project_premium(p, 25000, 25000, 25000, T, iv, True, 240) < p                # theta


def test_barrier_probabilities():
    even = oa.barrier_probabilities(10, 10, 1000)
    assert even["target"] == pytest.approx(0.5) and even["neither"] == pytest.approx(0.0, abs=1e-9)
    far = oa.barrier_probabilities(30, 30, 2)
    assert far["neither"] == pytest.approx(1.0)
    near = oa.barrier_probabilities(10, 20, 15)
    assert near["target"] > near["stop"] and sum(near.values()) == pytest.approx(1.0)
    assert oa.barrier_probabilities(0, 10, 5) is None


def test_execution_grades():
    assert oa.execution_quality(100, 100.2, 500, 500, 10, 10)["grade"] == "A"
    assert oa.execution_quality(100, 105)["grade"] == "D"
    assert oa.execution_quality(100, 100.2, 500, 10, 10, 10, order_qty=75)["grade"] == "B"
    assert oa.execution_quality(None, 100)["grade"] == "D"


def test_ranking_never_moves_to_grade_d_and_needs_an_edge():
    rep = lambda ev, g="A": {"ev_pct": ev, "exec_grade": g}
    ok = {"a": True, "b": True}
    assert _greek_primary({"a": rep(1), "b": rep(10)}, ok, "a", 2) == "b"
    assert _greek_primary({"a": rep(1), "b": rep(2)}, ok, "a", 2) == "a"
    assert _greek_primary({"a": rep(1), "b": rep(50, "D")}, ok, "a", 2) == "a"
    assert _greek_primary({"a": rep(1), "b": rep(9)}, {"a": True, "b": False}, "a", 2) == "a"


def test_dore_plan_carries_analytics_and_ranking_can_be_switched_off():
    on, off = _plan(DoreOptionsSettings()), _plan(DoreOptionsSettings(enable_greek_strike_ranking=False))
    assert off.analytics["ranked_from"] is None
    assert 0 <= on.analytics["p_target"] <= 1 and on.analytics["exec_grade"] in "ABCD"
    assert any("Model (uncalibrated)" in r for r in on.reasons)


def test_on_demand_row_and_portfolio():
    now = datetime.now()
    near, far = _chain(days=2), _chain(days=9)
    sp = near["strike_premiums"]
    plan = {"symbol": "NIFTY", "direction": "CE", "strike": 25000, "expiry": near["expiry"], "status": "ACTIVE",
            "live_delta": 0.5, "live_theta": -10.0, "live_vega": 8.0}
    row = live.analyse_plan(plan, sp, 25000.0, far["strike_premiums"], far["expiry"], now, 75)
    assert row["Exec"] in "ABCD" and row["Term"] and "Best spread" in row
    book = live.portfolio([plan], [], {"NIFTY": 25000.0}, {"NIFTY": 75})
    assert book["delta_rs_per_1pct_nifty"] == 0.5 * 75 * 25000 * 0.01 and book["theta_rs_per_day"] == -750
