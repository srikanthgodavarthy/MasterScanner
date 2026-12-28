from types import SimpleNamespace

import numpy as np
import pytest

from test_dore_strike_oi import _option_data, _scan_row
from utils import dore_options_engine as engine
from utils.dore_options_engine import (CE, DORE_OPTIONS_DEFAULTS as S, PE, DoreOptionsSettings,
                                       MasterScannerSignal, compute_dore_trade_plan, pcr_flow_context,
                                       validate_oi_liquidity)
from utils.pct_change import fresh_pct_chg


def _chain(ce=500_000, pe=500_000, pcr=None):
    row = {"ce_oi": ce, "pe_oi": pe, "ce_prev_oi": 500_000, "pe_prev_oi": 500_000}
    return SimpleNamespace(strike_interval=5.0, strike_premiums={k: dict(row) for k in (90, 95, 100, 105, 110)},
                           pcr=pcr, total_ce_oi=5e7, total_pe_oi=5e7, ce_wall_strike=None, pe_wall_strike=None)


def test_put_writing_on_rising_price_confirms_ce_and_opposes_pe():
    ch = _chain(pe=600_000)
    assert pcr_flow_context(100, CE, ch, 1.0, S)["adj"] == 15
    assert pcr_flow_context(100, PE, ch, 1.0, S)["adj"] == -15


def test_call_writing_on_falling_price_confirms_pe():
    assert pcr_flow_context(100, PE, _chain(ce=600_000), -1.0, S)["adj"] == 15


def test_needs_both_price_and_oi_flow():
    assert pcr_flow_context(100, CE, _chain(pe=600_000), None, S)["adj"] == 0
    assert pcr_flow_context(100, CE, _chain(pe=600_000), 0.1, S)["adj"] == 0
    assert pcr_flow_context(100, CE, _chain(), 1.0, S)["adj"] == 0


def test_flow_outweighs_absolute_pcr_level():
    _, against_level, _ = validate_oi_liquidity(100, CE, _chain(pe=600_000, pcr=0.7), S, underlying_chg_pct=1.0)
    _, level_only, _ = validate_oi_liquidity(100, CE, _chain(pcr=1.4), S, underlying_chg_pct=1.0)
    assert against_level > level_only


# ── OI interpretation ────────────────────────────────────────────────────
@pytest.mark.parametrize("ce,pe,price", [
    (700_000, 550_000, 1.0),     # price up, puts added but calls added far more
    (400_000, 350_000, 1.0),     # price up, calls cut but puts cut far more
    (550_000, 700_000, -1.0),    # price down, calls added but puts added far more
    (350_000, 400_000, -1.0),    # price down, puts cut but calls cut far more
])
def test_two_sided_move_dominated_by_the_other_leg_is_mixed(ce, pe, price):
    for d in (CE, PE):
        c = pcr_flow_context(100, d, _chain(ce=ce, pe=pe), price, S)
        assert c["adj"] == 0 and c["reasons"][0].startswith("Positioning mixed")


def test_unwinding_reads():
    assert pcr_flow_context(100, CE, _chain(ce=400_000), 1.0, S)["adj"] == 15      # call unwinding
    assert pcr_flow_context(100, PE, _chain(pe=400_000), -1.0, S)["adj"] == 15     # put unwinding


def test_flow_without_pcr_confirmation_gets_oi_weight_only():
    c = pcr_flow_context(100, CE, _chain(ce=540_000, pe=550_000), 1.0, S)
    assert c["adj"] == 10 and "not confirming" in c["reasons"][0]


def test_missing_previous_oi_scores_nothing():
    ch = _chain(pe=600_000)
    for r in ch.strike_premiums.values():
        del r["ce_prev_oi"]
    assert pcr_flow_context(100, CE, ch, 1.0, S)["adj"] == 0


def test_flow_reasons_never_use_the_conflict_marker():
    reasons = pcr_flow_context(100, PE, _chain(pe=600_000), 1.0, S)["reasons"]
    assert reasons and not any("CONFLICTS" in r for r in reasons)


# ── settings and wiring ──────────────────────────────────────────────────
def test_flag_off_restores_the_old_level_weights_and_no_flow():
    off = DoreOptionsSettings(enable_pcr_flow_context=False)
    scores = [validate_oi_liquidity(100, CE, _chain(pe=600_000, pcr=p), off, underlying_chg_pct=1.0)[1]
              for p in (1.4, 1.0, 0.7)]
    assert scores == [80, 50, 40]      # 60 base +20 / -10 / -20


def test_scan_row_supplies_the_underlying_day_change():
    row = _scan_row(100.0)
    row["%Chg"] = 1.7
    assert MasterScannerSignal.from_scan_row(row).underlying_chg_pct == fresh_pct_chg(row)


# ── PCR is never a gate ──────────────────────────────────────────────────
@pytest.mark.parametrize("flow_on", [True, False])
def test_conflicting_pcr_never_caps_an_index_below_the_tracking_floor(flow_on, monkeypatch):
    settings = DoreOptionsSettings(enable_pcr_flow_context=flow_on)
    # A high base score, so any cap below the floor would be visible.
    monkeypatch.setattr(engine, "final_score", lambda *a, **k: 95.0)
    close = list(100 * (1.01 ** np.arange(60)))
    data = _option_data(close[-1], False)
    data["pcr"] = 0.5                                  # conflicts with CE
    p = compute_dore_trade_plan(_scan_row(close[-1]), close, data, dte=14, symbol="NIFTY",
                                market_regime="bullish", settings=settings)
    assert p.direction == CE and any("CONFLICTS" in str(r) for r in p.reasons)
    assert p.confidence_score >= settings.min_confidence_to_track_index
