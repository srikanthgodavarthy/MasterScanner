"""[2026-12-07] DORE reads Entry Quality on a 0-100 *achievable* scale.

With CV4 SMC off and no rescale (live default since 2026-12-02) Entry Quality tops out at 75, which
silently cut DORE's 25%-weight EQ term by a quarter (~5 confidence points) against a 75 bar tuned on a
0-100 scale. The scanner now publishes CV1_EntryQuality_Norm and DORE prefers it.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

from utils import conviction_score_v1 as cv
from utils.dore_options_engine import MasterScannerSignal, OptionTradePlan, compute_dore_trade_plan
from utils.dore_options_scan import _shortlist_score, SHORTLIST_DEFAULTS


UNRESCALED = {"cv4_smc_scoring_enabled": False, "cv4_smc_rescale_when_disabled": False}


def test_scale_is_100_over_75_only_when_smc_off_and_unrescaled():
    assert cv.entry_quality_norm_scale(UNRESCALED) == pytest.approx(100 / 75)
    assert cv.entry_quality_norm_scale({}) == 1.0           # default is rescaled -> already normalised
    assert cv.entry_quality_norm_scale(None) == 1.0
    assert cv.entry_quality_norm_scale({"cv4_smc_rescale_when_disabled": True}) == 1.0
    assert cv.entry_quality_norm_scale({"cv4_smc_scoring_enabled": True}) == 1.0


def test_scale_matches_the_scorers_own_rescale_constant():
    assert cv.EQ_NON_SMC_MAX == 75
    assert cv.entry_quality_norm_scale(UNRESCALED) * cv.EQ_NON_SMC_MAX == pytest.approx(100.0)


def _row(price, **extra):
    row = {
        "Stock": "TESTCO", "CV1_Conviction": 70,
        "EntryRef": price, "T2": price * 1.08, "ATR": price * 0.02, "TrendPhase": "ESTABLISHED",
        "_rsi": 68, "_vol_ratio": 2.2, "_trend_up": True, "_trend_down": False,
        "_ema_alignment": True, "_above_cloud": True, "_trend_structure": True,
        "PivotDist": 1.0, "EMA20Dist": 3.0, "MoveSince": 2.0, "BarsSince": 2, "TrendAge": 25,
        "EMA Slope": 0.8, "RScomp": 12.0, "ADX": 35,
    }
    row.update(extra)
    return row


def test_from_scan_row_prefers_the_normalised_value_and_falls_back_to_raw():
    price = 100.0
    s_norm = MasterScannerSignal.from_scan_row(_row(price, CV1_EntryQuality=66, CV1_EntryQuality_Norm=88), symbol="TESTCO")
    assert s_norm.entry_quality == 88.0
    s_raw = MasterScannerSignal.from_scan_row(_row(price, CV1_EntryQuality=66), symbol="TESTCO")
    assert s_raw.entry_quality == 66.0                       # old rows / snapshots unchanged


def _option_data(price):
    base = round(price / 5) * 5
    strikes = {float(base + i * 5): {"ce_premium": 4.0, "pe_premium": 4.0, "ce_oi": 500_000, "pe_oi": 500_000,
                                      "ce_close": 3.9, "pe_close": 3.9} for i in range(-10, 11)}
    from datetime import date, timedelta
    return {"expiry": (date.today() + timedelta(days=14)).isoformat(), "strike_interval": 5,
            "strike_premiums": strikes, "total_ce_oi": 5_000_000, "total_pe_oi": 5_000_000, "pcr": 1.3,
            "ce_wall_strike": base + 20, "pe_wall_strike": base - 20}


def _conf(row):
    close = list(100 * (1.012 ** np.arange(60)))
    price = close[-1]
    row = {**row, "EntryRef": price, "T2": price * 1.08, "ATR": price * 0.02}
    plan = compute_dore_trade_plan(row, close, _option_data(price), dte=14, symbol="TESTCO", market_regime="bullish")
    assert isinstance(plan, OptionTradePlan), plan
    return plan.confidence_score


def test_unrescaled_scanner_with_norm_gives_same_confidence_as_the_rescaled_scanner():
    eq_raw = 66
    eq_norm = int(round(eq_raw * cv.entry_quality_norm_scale(UNRESCALED)))    # 88
    rescaled_era = _conf(_row(100, CV1_EntryQuality=eq_norm))                 # what DORE saw before the revert
    now_with_fix = _conf(_row(100, CV1_EntryQuality=eq_raw, CV1_EntryQuality_Norm=eq_norm))
    now_without = _conf(_row(100, CV1_EntryQuality=eq_raw))                   # the regression
    assert now_with_fix == rescaled_era
    assert 4.5 <= rescaled_era - now_without <= 6.0                           # ~0.25 x (88-66) = 5.5


def test_shortlist_score_uses_the_normalised_entry_quality():
    base = {"CV1_Conviction": 60, "CV1_EntryQuality": 60}
    hi = dict(base, CV1_EntryQuality_Norm=80)
    assert _shortlist_score(hi, SHORTLIST_DEFAULTS) > _shortlist_score(base, SHORTLIST_DEFAULTS)


def test_scanner_emits_the_normalised_column_next_to_the_raw_one():
    """Real score_stock() row (index bypass path, same fixture as the prescreen tests)."""
    from tests.test_index_scan_rows_prescreen import _market
    import utils.scanner_engine as se
    nifty, _, bank = _market()
    row = se.score_stock(bank, nifty["close"], symbol="BANKNIFTY", bypass_prescreen=True)
    assert row and "CV1_EntryQuality_Norm" in row
    assert float(row["CV1_EntryQuality_Norm"]) == float(row["CV1_EntryQuality"])      # default: already rescaled
    un = se.score_stock(bank, nifty["close"], symbol="BANKNIFTY", bypass_prescreen=True, settings=dict(UNRESCALED))
    raw, norm = float(un["CV1_EntryQuality"]), float(un["CV1_EntryQuality_Norm"])
    assert norm == min(100, round(raw * 100 / 75)) and norm >= raw
