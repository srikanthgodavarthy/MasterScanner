"""[2026-12-11] Cost model on outcomes, IV percentile before IV rank, high-IV setups routed to debit spreads."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from utils.dore_options_engine import (
    CE, DoreOptionsSettings, DoreRejection, IVContext, OptionTradePlan, compute_dore_trade_plan, iv_level,
)
from utils.option_costs import COST_DEFAULTS, cost_drag_pct, net_pnl_pct, round_trip
from tests.test_dore_structural_wiring import _base_row, _option_data_for


# ── cost model ────────────────────────────────────────────────────────────────
def test_flat_round_trip_loses_slippage_plus_charges():
    rt = round_trip(100.0, 100.0, quantity=150)          # ₹15,000 order
    assert rt["gross_pnl_pct"] == 0.0
    b = rt["breakdown"]
    assert b["brokerage"] == 40.0                          # two orders
    assert b["stt"] == pytest.approx(0.0015 * 99.0 * 150)  # sell side, on the slipped fill
    assert b["stamp"] == pytest.approx(0.00003 * 101.0 * 150)
    assert b["gst"] == pytest.approx(0.18 * (b["brokerage"] + b["exchange"] + b["sebi"]))
    assert -2.7 < rt["net_pnl_pct"] < -2.3                 # ~2% slippage + ~0.5% charges


def test_costs_lower_every_outcome_and_never_flip_sign_of_a_big_loss():
    for e, x in ((100, 150), (100, 65), (20, 30), (5, 4)):
        assert net_pnl_pct(e, x) < (x - e) / e * 100


def test_expired_worthless_has_no_sell_order_and_loses_exactly_everything():
    rt = round_trip(50.0, 0.0)
    assert rt["breakdown"]["stt"] == 0.0 and rt["breakdown"]["brokerage"] == 20.0
    assert rt["net_pnl_pct"] == pytest.approx(-100.0)


def test_brokerage_weighs_more_on_small_orders():
    small = cost_drag_pct(20.0, quantity=50)       # ₹1,000 order
    large = cost_drag_pct(20.0, quantity=5000)     # ₹100,000 order
    assert small > large + 3


def test_bad_prices_return_none():
    assert round_trip(None, 10) is None and round_trip(0, 10) is None and net_pnl_pct(10, float("nan")) is None


def test_zero_slippage_setting_leaves_only_charges():
    from dataclasses import replace
    s = replace(COST_DEFAULTS, slippage_pct_per_side=0.0)
    assert round_trip(100, 100, quantity=150, settings=s)["slippage"] == 0.0


# ── IV percentile first ───────────────────────────────────────────────────────
def test_iv_level_prefers_percentile_and_falls_back_to_rank():
    assert iv_level(IVContext(iv_rank=40.0, iv_percentile=93.0)) == 93.0
    assert iv_level(IVContext(iv_rank=40.0, iv_percentile=None)) == 40.0
    assert iv_level(IVContext()) is None and iv_level(None) is None


def _plan(iv, settings=None, target_mult=1.08):
    close = list(100 * (1.01 ** np.arange(60)))
    row = _base_row(close[-1], bullish=True)
    row["T2"] = close[-1] * target_mult
    return compute_dore_trade_plan(row, close, _option_data_for(close[-1]), dte=14, symbol="TESTCO",
                                   market_regime="bullish", iv=iv, settings=settings)


def test_crush_gate_reads_percentile_not_rank():
    off = DoreOptionsSettings(route_high_iv_to_spread=False)
    out = _plan(IVContext(iv_rank=40.0, iv_percentile=95.0), off)       # rank says fine, percentile says crush
    assert isinstance(out, DoreRejection) and out.stage == "IVCrushRisk"
    ok = _plan(IVContext(iv_rank=95.0, iv_percentile=60.0), off)        # one outlier day: rank high, pct normal
    assert isinstance(ok, OptionTradePlan) and ok.structure == "SINGLE"


# ── high IV -> debit spread ───────────────────────────────────────────────────
def test_high_iv_becomes_a_debit_spread_with_consistent_numbers():
    plan = _plan(IVContext(iv_rank=95.0, iv_percentile=95.0))
    assert isinstance(plan, OptionTradePlan), plan
    assert plan.structure == "DEBIT_SPREAD"
    sp = plan.debit_spread
    assert sp["type"] == "BULL_CALL_SPREAD" and sp["long_strike"] == plan.primary.strike
    assert sp["short_strike"] > sp["long_strike"]
    assert sp["net_debit"] == pytest.approx(sp["long_premium"] - sp["short_premium"], abs=0.01)
    assert sp["max_profit"] == pytest.approx(sp["short_strike"] - sp["long_strike"] - sp["net_debit"], abs=0.01)
    assert sp["breakeven"] == pytest.approx(sp["long_strike"] + sp["net_debit"], abs=0.01)
    assert "SPREAD" in plan.technical_recommendation
    assert plan.to_dict()["structure"] == "DEBIT_SPREAD"


def test_high_iv_without_a_target_beyond_the_long_strike_is_still_rejected():
    out = _plan(IVContext(iv_rank=95.0, iv_percentile=95.0), target_mult=0.999)
    assert isinstance(out, DoreRejection) and out.stage == "IVCrushRisk"


def test_normal_iv_plans_are_unchanged():
    plan = _plan(IVContext(iv_rank=50.0, iv_percentile=50.0))
    assert isinstance(plan, OptionTradePlan) and plan.structure == "SINGLE" and plan.debit_spread is None


def test_spreads_are_never_minted_or_entered():
    from utils.dore_options_persistence import activation_eligibility
    ok, why = activation_eligibility("TESTCO", 99.0, structure="DEBIT_SPREAD")
    assert ok is False and "manually" in why
    assert activation_eligibility("TESTCO", 99.0, structure="SINGLE")[0] is True
