"""V3 mathematical validation of utils/option_analytics.py against independent references (tests/option_reference.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from utils import option_analytics as oa
import option_reference as ref

F, S, T = 25000.0, 0.13, 2 / 252


# ── Black-76, Greeks, parity, IV inversion, boundaries ───────────────────────────
@pytest.mark.parametrize("f,k,t,v", [(25000, 25100, 5 / 252, .13), (25000, 24000, 20 / 252, .22), (25000, 26500, 3 / 252, .09),
                                     (180.0, 190.0, 12 / 252, .35), (25000, 25000, .5 / 252, .15)])
@pytest.mark.parametrize("call", [True, False])
def test_price_and_greeks_match_an_independent_black76(f, k, t, v, call):
    r = ref.black76(f, k, t, v, call)
    assert oa.bs_price(f, k, t, v, call) == pytest.approx(r["price"], rel=1e-9, abs=1e-9)
    g = oa.bs_greeks(f, k, t, v, call)
    assert g["delta"] == pytest.approx(r["delta"], abs=1e-9)
    assert g["gamma"] == pytest.approx(r["gamma"], rel=1e-9)
    assert g["vega"] == pytest.approx(r["vega_per_pt"], rel=1e-9)                      # per IV point
    assert g["theta"] == pytest.approx(r["theta_per_year"] / oa.TD_YEAR, rel=1e-9)     # per TRADING day


def test_greek_units_by_finite_differences_on_the_trading_clock():
    f, k, t, v = 25000.0, 25100.0, 4 / 252, 0.14
    px = lambda f_=f, t_=t, v_=v: oa.bs_price(f_, k, t_, v_, True)
    g = oa.bs_greeks(f, k, t, v, True)
    h = 1e-3
    assert g["delta"] == pytest.approx((px(f + h) - px(f - h)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((px(f + 1) - 2 * px() + px(f - 1)), rel=1e-3)           # per index point
    assert g["vega"] == pytest.approx((px(v_=v + 1e-4) - px(v_=v - 1e-4)) / 2e-4 / 100, rel=1e-5)   # per IV point
    one_day = 1 / oa.TD_YEAR
    assert g["theta"] == pytest.approx((px(t_=t - 1e-6) - px()) / 1e-6 * one_day, rel=1e-4)        # per trading day


def test_put_call_parity_and_the_parity_forward_round_trip():
    for k in (24500, 25000, 25500):
        c, p = oa.bs_price(F, k, 5 / 252, .15, True), oa.bs_price(F, k, 5 / 252, .15, False)
        assert c - p == pytest.approx(F - k, abs=1e-8)
    quotes = [(k, oa.bs_price(25030, k, 5 / 252, .15, True), oa.bs_price(25030, k, 5 / 252, .15, False)) for k in (24950, 25000, 25050)]
    assert oa.implied_forward(quotes, 25000.0) == pytest.approx(25030, abs=1e-6)


@pytest.mark.parametrize("k", [23500, 24800, 25000, 25200, 26500])
@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("vol", [.06, .13, .40])
def test_iv_inversion_round_trips(k, call, vol):
    t = 6 / 252
    p = oa.bs_price(F, k, t, vol, call)
    iv = oa.implied_vol(p, F, k, t, call)
    if p - oa.bs_price(F, k, t, 0.0, call) < 0.05:          # too little time value to pin IV: refuses, by design
        assert iv is None
    else:
        assert iv == pytest.approx(vol, abs=1e-6)


def test_iv_refuses_prices_outside_the_no_arbitrage_range():
    t = 5 / 252
    assert oa.implied_vol(oa.bs_price(F, 25100, t, 0.0, True) - 1e-3, F, 25100, t, True) is None     # below intrinsic
    assert oa.implied_vol(F, F, 25100, t, True) is None                                              # above the forward
    for bad in (0, -1, None, float("nan")):
        assert oa.implied_vol(bad, F, 25100, t, True) is None


def test_expiry_boundaries_and_deep_options():
    assert oa.bs_price(F, 25100, 0.0, .13, True) == 0.0 and oa.bs_price(F, 24900, 0.0, .13, True) == 100.0
    assert oa.bs_price(F, 25100, 5 / 252, 0.0, False) == 100.0
    deep_itm, deep_otm = oa.bs_greeks(F, 20000, 5 / 252, .13, True), oa.bs_greeks(F, 31000, 5 / 252, .13, True)
    assert deep_itm["delta"] == pytest.approx(1.0, abs=1e-9) and deep_otm["delta"] == pytest.approx(0.0, abs=1e-9)
    assert deep_itm["gamma"] < 1e-12 and deep_otm["vega"] < 1e-12
    vec = oa.bs_price_vec(np.array([24000., 25000., 26000.]), 25000, 5 / 252, .13, True)
    assert [float(x) for x in vec] == pytest.approx([oa.bs_price(x, 25000, 5 / 252, .13, True) for x in (24000, 25000, 26000)], abs=1e-9)


def test_holding_periods_convert_trading_sessions_over_252():
    for n in (1, 2, 3, 5):
        assert oa.sessions_to_years(n) == pytest.approx(n / 252)
    assert oa.sessions_to_years(2) != pytest.approx(2 / 365)                     # the V2 conversion (calendar denominator)
    for bad in (-1, float("nan"), None, "x"):
        with pytest.raises(ValueError):
            oa.sessions_to_years(bad)


@pytest.mark.parametrize("sessions", [1, 2, 3, 5])
def test_theta_over_the_actual_holding_horizon(sessions):
    """The premium lost to time over the hold equals the per-session theta integrated along the horizon (midpoint rule over
    whole sessions), and the V2 conversion (calendar /365) would have under-counted it."""
    k, t, v = 25000.0, 10 / 252, 0.14
    h = oa.sessions_to_years(sessions)
    decay = oa.bs_price(F, k, t - h, v, True) - oa.bs_price(F, k, t, v, True)          # negative: time value lost
    integrated = sum(oa.bs_greeks(F, k, t - (i + 0.5) / 252, v, True)["theta"] for i in range(sessions))
    assert decay == pytest.approx(integrated, rel=0.01)
    wrong = oa.bs_price(F, k, t - sessions / 365, v, True) - oa.bs_price(F, k, t, v, True)
    assert abs(wrong) < abs(decay)                                                      # V2's /365 under-counts the decay


# ── first touch: probabilities converge to the exact series ─────────────────────────
CASES = {"base": (F, 150, 100, .13, 2 / 252), "target near forward": (F, 10, 100, .13, 2 / 252),
         "stop near forward": (F, 150, 10, .13, 2 / 252), "high vol": (F, 150, 100, .45, 2 / 252),
         "low vol": (F, 150, 100, .06, 2 / 252), "very short expiry": (F, 40, 30, .13, .5 / 252),
         "unequal distances": (F, 300, 60, .15, 3 / 252), "barriers outside the grid": (F, 3000, 3000, .13, 2 / 252)}


@pytest.mark.parametrize("name", list(CASES))
def test_first_touch_converges_to_the_exact_series_and_conserves_probability(name):
    f, u, d, s, t = CASES[name]
    ru, rd = ref.exit_probs(f, u, d, s, t)
    errs = []
    for nodes in (160, 320, 640):
        r = oa.first_touch(f, u, d, s, t, None, nodes=nodes, steps=nodes)
        assert r["up"] + r["down"] + r["neither"] == pytest.approx(1.0, abs=1e-12)           # conservation
        assert r["conservation_error"] < 1e-9
        errs.append(max(abs(r["up"] - ru), abs(r["down"] - rd), abs(r["neither"] - (1 - ru - rd))))
    assert errs[2] <= errs[0] + 1e-12 and errs[2] < 5e-5                                     # converging, and accurate
    if errs[0] > 1e-6:                                                                        # second order: ~4x per doubling
        assert errs[1] < errs[0] * 0.6 and errs[2] < errs[1] * 0.6


def test_barriers_outside_the_grid_are_reported_not_hidden():
    r = oa.first_touch(F, 3000, 3000, S, T, lambda x, e: x)
    assert r["up_in_grid"] is False and r["down_in_grid"] is False
    assert r["up"] == 0.0 and r["down"] == 0.0 and r["neither"] == pytest.approx(1.0)
    assert r["edge_mass"] < 1e-6 and r["ev"] == pytest.approx(F, abs=0.05)                  # martingale: E[F_T] = F_0
    near = oa.first_touch(F, 150, 100, S, T)
    assert near["up_in_grid"] and near["down_in_grid"] and near["edge_mass"] == 0.0


def test_terminal_distribution_is_conditioned_on_surviving_both_barriers():
    r = oa.first_touch(F, 150, 100, .06, T, lambda x, e: x, detail=True)                       # low vol: real survival mass
    tp = r["terminal"]
    assert tp["pmf"].sum() == pytest.approx(1.0) and tp["survival"] == pytest.approx(r["neither"], rel=1e-9)
    assert tp["prices"].min() > F - 100 and tp["prices"].max() < F + 150                    # nobody survives outside the barriers
    assert float(np.sum(tp["pmf"] * tp["prices"])) == pytest.approx(r["ev_neither"], rel=1e-9)  # conditional mean = ev_neither
    ev_total = r["up"] * r["ev_up"] + r["down"] * r["ev_down"] + r["neither"] * r["ev_neither"]
    assert ev_total == pytest.approx(r["ev"], rel=1e-9)


def test_ev_converges_with_the_grid():
    opt = lambda x, e: oa.bs_price_vec(x, 25100, 10 / 252 - e, .13, True)
    evs = [oa.first_touch(F, 150, 100, S, T, opt, nodes=n, steps=n)["ev"] for n in (160, 320, 640)]
    assert abs(evs[2] - evs[1]) < abs(evs[1] - evs[0]) + 1e-9 and abs(evs[2] - evs[1]) < 0.01
    assert evs[2] == pytest.approx(oa.bs_price(F, 25100, 10 / 252, .13, True), abs=0.02)      # forecast vol = IV, no cost: fair


# ── independent Monte Carlo (a reference with sampling error, not ground truth) ────────────
@pytest.mark.parametrize("name", ["base", "stop near forward", "low vol", "unequal distances"])
def test_probabilities_and_ev_agree_with_an_independent_monte_carlo(name):
    f, u, d, s, t = CASES[name]
    opt = lambda x, e: oa.bs_price_vec(x, 25100, 10 / 252 - e, s, True)                       # module under test
    opt_ref = lambda x, e: ref.black76_price_array(x, 25100, 10 / 252 - e, s, True)           # independent pricer, array times
    pde = oa.first_touch(f, u, d, s, t, opt)
    mc = ref.monte_carlo(f, u, d, s, t, opt_ref)
    assert pde["up"] == pytest.approx(mc["up"], abs=4 * mc["se_up"] + 2e-3)
    assert pde["down"] == pytest.approx(mc["down"], abs=4 * mc["se_down"] + 2e-3)
    assert pde["ev"] == pytest.approx(mc["ev"], abs=4 * mc["se_ev"] + 0.05)


def test_survivor_terminal_mean_matches_the_monte_carlo_conditional_mean():
    f, u, d, s, t = CASES["low vol"]
    mc = ref.monte_carlo(f, u, d, s, t, lambda x, e: x, paths=80_000)
    r = oa.first_touch(f, u, d, s, t, lambda x, e: x, detail=True)
    assert r["ev_neither"] == pytest.approx(f * float(np.mean(np.exp(mc["terminal_log"]))), rel=2e-4)


# ── EV is not an automatic ranking until it passes these ──────────────────────────────
def test_zero_edge_when_forecast_equals_implied_and_costs_reduce_ev():
    legs = [(1, 25100, 0.13, oa.bs_price(F, 25100, 10 / 252, .13, True), oa.bs_price(F, 25100, 10 / 252, .13, True))]
    base = oa.evaluate_structure(legs, F, "CE", 150, 100, 10 / 252, T, 0.13)
    assert abs(base["ev"]) < 0.05
    costly = oa.evaluate_structure(legs, F, "CE", 150, 100, 10 / 252, T, 0.13, friction=2.0)
    assert costly["ev"] == pytest.approx(base["ev"] - 2.0, abs=1e-6) and costly["friction"] == 2.0
    assert base["p_target"] + base["p_stop"] + base["p_neither"] == pytest.approx(1.0, abs=2e-3)


def test_iv_change_scenarios_move_ev_in_the_right_direction():
    legs = [(1, 25100, 0.13, oa.bs_price(F, 25100, 10 / 252, .13, True), oa.bs_price(F, 25100, 10 / 252, .13, True))]
    up = oa.evaluate_structure(legs, F, "CE", 150, 100, 10 / 252, T, 0.13, iv_shift_pts=+2.0)["ev"]
    flat = oa.evaluate_structure(legs, F, "CE", 150, 100, 10 / 252, T, 0.13)["ev"]
    down = oa.evaluate_structure(legs, F, "CE", 150, 100, 10 / 252, T, 0.13, iv_shift_pts=-2.0)["ev"]
    assert up > flat > down


# ── forecast volatility ────────────────────────────────────────────────────────────
def test_forecast_vol_is_a_configurable_variance_blend_not_realised_alone():
    cfg = oa.VolForecastConfig(w_realised=0.4, w_implied=0.6)
    r = oa.forecast_vol(0.10, 0.20, 10 / 252, cfg)
    assert r["sigma"] == pytest.approx(math.sqrt(0.4 * 0.01 + 0.6 * 0.04)) and r["source"] == "blend"
    assert r["sigma"] != 0.10 and 0.10 < r["sigma"] < 0.20
    assert oa.forecast_vol(0.10, 0.20, 10 / 252, oa.VolForecastConfig(w_realised=1.0, w_implied=0.0))["sigma"] == pytest.approx(0.10)
    assert oa.forecast_vol(0.10, 0.20, 10 / 252, oa.VolForecastConfig(w_realised=0.0, w_implied=1.0))["sigma"] == pytest.approx(0.20)


def test_forecast_vol_near_expiry_and_missing_inputs():
    far, near = oa.forecast_vol(0.10, 0.20, 10 / 252), oa.forecast_vol(0.10, 0.20, 0.5 / 252)
    assert near["w_implied"] > far["w_implied"] and near["near_expiry"] and any("near_expiry" in f for f in near["flags"])
    assert oa.forecast_vol(0.10, None, 10 / 252)["source"] == "realised_only"
    assert oa.forecast_vol(None, 0.2, 10 / 252)["source"] == "implied_only"
    assert oa.forecast_vol(None, None, 10 / 252) is None and oa.forecast_vol(float("nan"), -1, 1) is None
    assert oa.forecast_vol(0.001, 0.001, 1.0)["sigma"] == 0.05 and "clamped" in oa.forecast_vol(0.001, 0.001, 1.0)["flags"][-1]


def test_walk_forward_blend_uses_only_information_available_at_the_time():
    rng = np.random.default_rng(5)
    rows = []
    for t in range(120):
        iv = 0.15 + 0.03 * math.sin(t / 7)
        rows.append({"rv": 0.12 + rng.normal(0, .01), "iv": iv, "future_rv": iv * 0.95 + rng.normal(0, .005)})
    base = oa.walk_forward_blend(rows, min_train=30)
    assert base["n"] > 50 and base["rmse"]["implied_only"] < base["rmse"]["realised_only"]
    assert base["rmse"]["walk_forward"] <= base["rmse"]["realised_only"]
    # no look-ahead: scrambling every row AFTER t cannot change the forecast made at t
    cut = 70
    altered = rows[:cut + 1] + [{"rv": 9.9, "iv": 9.9, "future_rv": 9.9}] * (len(rows) - cut - 1)
    a = {p["t"]: p["forecast"] for p in oa.walk_forward_blend(rows, min_train=30)["predictions"] if p["t"] <= cut}
    b = {p["t"]: p["forecast"] for p in oa.walk_forward_blend(altered, min_train=30)["predictions"] if p["t"] <= cut}
    assert a == b
    assert oa.walk_forward_blend(rows[:10], min_train=30)["status"].startswith("insufficient")


# ── execution ────────────────────────────────────────────────────────────────────────
def test_level1_is_labelled_level1_and_never_a_simulation():
    ex = oa.execution_quality(100, 100.2, 500, 500, 10, 10, 75)
    assert ex["basis"] == "level1_top_of_book" and "not a full execution simulation" not in ex["depth_note"] or "Level-1" in ex["depth_note"]
    assert "Level-1" in ex["depth_note"] and "order book" in ex["depth_note"]
    est = oa.execution_estimate(100, 100.2, 75, ask_qty=500, bid_qty=500)
    assert est["depth_basis"] == "level1_top_of_book" and est["fill_confidence"] == "top_of_book_only" and "not a full execution simulation" in est["label"]


def test_quantity_weighted_price_against_a_multi_level_book_and_a_liquidity_penalty():
    est = oa.execution_estimate(100, 100.2, 300, ask_levels=[(100.2, 100), (100.4, 100), (100.6, 50)], bid_levels=[(100, 400)])
    assert est["depth_basis"] == "multi_level" and est["entry_price"] == pytest.approx(30130 / 300)
    assert est["unfilled_entry"] == 50 and est["liquidity_penalty_applied"] and est["slippage_entry"] == pytest.approx(30130 / 300 - 100.2)
    full = oa.execution_estimate(100, 100.2, 150, ask_levels=[(100.2, 100), (100.4, 100)], bid_levels=[(100, 400)])
    assert full["entry_price"] == pytest.approx((100 * 100.2 + 50 * 100.4) / 150) and not full["liquidity_penalty_applied"]
    l1 = oa.execution_estimate(100, 100.2, 300, ask_qty=100, bid_qty=500, round_trip_cost_per_unit=0.5)
    assert l1["entry_price"] > 100.2 and l1["friction_per_unit"] == pytest.approx(l1["slippage_entry"] + 0.5)
    assert oa.execution_estimate(100, 100.2, 0)["ok"] is False and oa.execution_estimate(100.2, 100, 75)["ok"] is False


def test_strike_report_carries_depth_basis_and_charges_friction():
    from test_dore_gamma_blast import _chain
    sp = _chain(25000.0)["strike_premiums"]
    k = sorted(sp)[len(sp) // 2]
    r0 = oa.strike_report(sp, k, 25000.0, "CE", 150, 100, 10 / 252, T, S, order_qty=0.0)
    r1 = oa.strike_report(sp, k, 25000.0, "CE", 150, 100, 10 / 252, T, S, order_qty=75.0, cost_per_unit=1.0)
    if r0 is None:
        pytest.skip("fixture chain has no two-sided quote at the middle strike")
    assert r0["exec_basis"] == "level1_top_of_book" and r0["exec_estimate"] is None
    assert r1["exec_estimate"] and r1["exec_estimate"]["depth_basis"] == "level1_top_of_book"
    assert r1["ev"] <= r0["ev"] and r1["friction"] >= 1.0
