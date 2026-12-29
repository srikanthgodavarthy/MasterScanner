"""Shared option maths, DORE ranking and the on-demand panel data."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from test_dore_gamma_blast import _chain, _plan
from utils import option_analytics as oa
from utils import option_analytics_live as live
from utils import option_validation as ov
from utils import position_accounting as pa
from utils.dore_options_engine import DoreOptionsSettings, _greek_primary


@pytest.fixture(autouse=True)
def _isolated_skew_state():
    """compute_dore_trade_plan records intraday skew in process-wide state (utils.iv_intraday_store). Without this reset the
    plans built here leak a skew history into later test modules (test_dore_gamma_blast failed only when run after this one)."""
    from utils import iv_intraday_store
    iv_intraday_store.reset()
    yield
    iv_intraday_store.reset()


def test_implied_vol_round_trip_and_bad_price():
    p = oa.bs_price(25000, 25100, 5 / 252, 0.13, True)
    assert oa.implied_vol(p, 25000, 25100, 5 / 252, True) == pytest.approx(0.13)
    assert oa.implied_vol(26000, 25000, 25100, 5 / 252, True) is None


def test_greek_units_match_finite_differences():
    f, k, t, v = 25000.0, 25100.0, 4 / 252, 0.14
    px = lambda f_=f, t_=t, v_=v: oa.bs_price(f_, k, t_, v_, True)
    g = oa.bs_greeks(f, k, t, v, True)
    assert g["delta"] == pytest.approx((px(f + 1) - px(f - 1)) / 2, rel=1e-4)
    assert g["gamma"] == pytest.approx(px(f + 1) - 2 * px() + px(f - 1), rel=1e-3)
    assert g["vega"] == pytest.approx((px(v_=v + .01) - px(v_=v - .01)) / 2, rel=1e-3)          # per IV point
    assert g["theta"] == pytest.approx((px(t_=t - .01 / 252) - px()) / .01, rel=1e-2)           # per trading day


def test_trading_clock_and_parity_forward():
    fri, mon = datetime(2026, 12, 18, 15, 0), datetime(2026, 12, 21, 9, 45)
    assert oa.trading_minutes(fri, mon) == 60
    assert oa.implied_forward([(25000, 180.0, 150.0), (25050, 152.0, 172.0)], 25000) == 25030


def test_first_touch_is_martingale_consistent():
    f, s, t = 25000.0, 0.13, 2 / 252
    even = oa.first_touch(f, 100, 100, s, t, lambda x, e: x)
    assert even["ev"] == pytest.approx(f, abs=0.01) and sum(even[k] for k in ("up", "down", "neither")) == pytest.approx(1)
    option = lambda x, e: oa.bs_price_vec(x, 25100, 10 / 252 - e, s, True)        # forecast vol = implied vol
    assert oa.first_touch(f, 150, 100, s, t, option)["ev"] == pytest.approx(oa.bs_price(f, 25100, 10 / 252, s, True), abs=0.05)
    near = oa.first_touch(f, 150, 100, s, t)
    assert near["up"] == pytest.approx(0.402, abs=0.01) and near["down"] == pytest.approx(0.595, abs=0.01)
    assert oa.first_touch(f, 3000, 3000, s, t)["neither"] == pytest.approx(1.0)


def test_realised_vol_recovers_a_known_level():
    rng = np.random.default_rng(3)
    daily = 0.01
    c = 100 * np.exp(np.cumsum(rng.normal(0, daily, 400)))
    assert oa.realised_vol_daily(None, None, None, c, window=300) == pytest.approx(daily * 252 ** .5, rel=0.12)


def test_depth_is_required_when_asked():
    q = dict(volume=10, oi=10, order_qty=75, require_depth=True)
    assert oa.execution_quality(100, 100.2, 500, 500, **q)["grade"] == "A"
    assert oa.execution_quality(100, 100.2, 500, 50, **q)["grade"] == "D"
    assert oa.execution_quality(100, 100.2, **q)["grade"] == "D"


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
    off, on = _plan(DoreOptionsSettings()), _plan(DoreOptionsSettings(enable_greek_strike_ranking=True))
    assert off.analytics["ranked_from"] is None and off.analytics["baseline_strike"]
    assert not any("P(target first)" in r for r in off.reasons)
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
    book = live.portfolio([dict(plan, contract_key="k")], [], {"NIFTY": 25000.0}, {"NIFTY": 75}, {"k": 75})
    assert book["delta_rs_per_1pct_nifty"] == 0.5 * 75 * 25000 * 0.01 and book["theta_rs_per_day"] == -750


def test_fill_accounting_is_fifo_net_of_charges():
    t = datetime(2026, 12, 21, 10)
    f = lambda side, qty, price, m: {"side": side, "qty": qty, "price": price, "order_id": f"o{m}",
                                   "filled_at": t + timedelta(minutes=m)}
    acc = pa.account([f("BUY", 75, 100, 0), f("BUY", 75, 110, 1), f("SELL", 100, 120, 2)], bid=115)
    assert acc["open_qty"] == 50 and acc["avg_price"] == 110 and acc["realised_gross"] == 75 * 20 + 25 * 10
    assert acc["realised_net"] < acc["realised_gross"] and acc["unrealised_net"] < 250
    with pytest.raises(ValueError):
        pa.account([f("BUY", 75, 100, 0), f("SELL", 150, 120, 1)])


def test_filled_size_drives_portfolio_greeks():
    plan = {"symbol": "NIFTY", "status": "ACTIVE", "contract_key": "k", "live_delta": 0.5, "live_theta": -10.0}
    assert live.portfolio([plan], [], {"NIFTY": 25000.0}, {"NIFTY": 75}, {"k": 150})["theta_rs_per_day"] == -1500
    assert live.portfolio([plan], [], {"NIFTY": 25000.0}, {"NIFTY": 75}, {"k": 0})["n_plans"] == 0


def test_validation_metrics():
    assert ov.forecast_error([{"predicted": 110, "delta_only": 80, "observed": 100}])["predicted"]["bias_pct"] == 10
    out = ov.calibration([{"payload": {"p_t1": 0.6}, "outcome": {"t1_hit": False}},
                          {"payload": {"p_t1": 0.6}, "outcome": None}])
    assert out["n"] == 1 and out["brier"] == 0.36 and out["status"].startswith("insufficient")
    assert ov.compare([(1, 2), (3, 0)])["alternative_won_pct"] == 50
