"""[2026-12-08] Sector strength in DORE: Sectors-page RotationStrength -> bounded, direction-aware tilt."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

from utils.sector_strength import attach_sector_strength, compute_sector_strength_map, sector_tilt
from tests.test_dore_entry_quality_norm import _conf, _row
from utils.dore_options_engine import DoreOptionsSettings


# ── tilt maths ───────────────────────────────────────────────────────────────
def test_tilt_is_zero_at_neutral_and_when_unavailable():
    assert sector_tilt(50, True, 5.0) == 0.0 and sector_tilt(50, False, 5.0) == 0.0
    assert sector_tilt(None, True, 5.0) == 0.0
    assert sector_tilt(90, True, 0.0) == 0.0                                  # feature weight 0 = off
    assert sector_tilt(90, True, 5.0, stocks=2, min_stocks=3) == 0.0          # too few names to trust


def test_tilt_is_direction_aware_and_capped():
    assert sector_tilt(100, True, 5.0) == 5.0 and sector_tilt(0, True, 5.0) == -5.0
    assert sector_tilt(100, False, 5.0) == -5.0 and sector_tilt(0, False, 5.0) == 5.0   # weak sector helps a PE
    assert sector_tilt(90, True, 5.0) == pytest.approx(4.0)
    assert sector_tilt(25, True, 5.0) == pytest.approx(-2.5)
    assert sector_tilt(500, True, 5.0) == 5.0 and sector_tilt(-50, True, 5.0) == -5.0


def test_balanced_book_keeps_average_confidence():
    strengths = np.linspace(0, 100, 101)
    assert abs(np.mean([sector_tilt(s, True, 5.0) for s in strengths])) < 0.05


# ── sector map / annotation ──────────────────────────────────────────────────
def _pool():
    it = ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM", "PERSISTENT"]
    ph = ["SUNPHARMA", "CIPLA", "DRREDDY", "LUPIN", "GLENMARK", "TORNTPHARM"]
    pool = {}
    for s in it:
        pool[s] = {"%Chg": 2.5, "Recommendation": "Actionable", "CV1_Leadership": 78, "CV1_Conviction": 70,
                   "CV1_EntryQuality": 66, "CV1_Composite": 72, "_rsi": 66, "_trend_up": True}
    for s in ph:
        pool[s] = {"%Chg": -2.2, "Recommendation": "Skip", "CV1_Leadership": 35, "CV1_Conviction": 30,
                   "CV1_EntryQuality": 30, "CV1_Composite": 32, "_rsi": 38, "_trend_up": False}
    return pool


def test_strength_map_ranks_the_strong_sector_above_the_weak_one():
    df = pd.DataFrame([{**r, "Stock": s} for s, r in _pool().items()])
    m = compute_sector_strength_map(df)
    assert m and m["IT"]["strength"] > m["Pharma"]["strength"]
    assert m["IT"]["rank"] < m["Pharma"]["rank"] and m["IT"]["stocks"] == 6


def test_attach_annotates_rows_and_is_fail_soft():
    pool = _pool()
    assert attach_sector_strength(pool) == len(pool)
    assert pool["TCS"]["SectorStrength"] > pool["CIPLA"]["SectorStrength"]
    assert pool["TCS"]["Sector"] == "IT" and pool["TCS"]["SectorStocks"] == 6
    assert attach_sector_strength({}) == 0 and attach_sector_strength(None) == 0
    bad = {"X": {"Foo": 1}}
    assert attach_sector_strength(bad) in (0, 1)                               # never raises


# ── end to end through the DORE plan ─────────────────────────────────────────
# [2026-12-08] enable_sector_strength is OFF by default (memory). The tilt tests switch it on.
_ON = DoreOptionsSettings(enable_sector_strength=True, enable_sector_rotation=False)


def test_sector_strength_is_off_by_default():
    assert DoreOptionsSettings().enable_sector_strength is False


def test_sector_strength_moves_plan_confidence_by_the_tilt_and_only_that():
    def _c(row):
        return _conf_with(row, _ON).confidence_score
    base = _c(_row(100, CV1_EntryQuality=66))
    hi = _c(_row(100, CV1_EntryQuality=66, Sector="IT", SectorStrength=90, SectorStocks=10))
    lo = _c(_row(100, CV1_EntryQuality=66, Sector="IT", SectorStrength=10, SectorStocks=10))
    neutral = _c(_row(100, CV1_EntryQuality=66, Sector="IT", SectorStrength=50, SectorStocks=10))
    assert neutral == base                                                     # neutral sector changes nothing
    assert hi - base == pytest.approx(4.0, abs=0.11) and base - lo == pytest.approx(4.0, abs=0.11)


def _conf_with(row, settings):
    from tests.test_dore_entry_quality_norm import _option_data
    from utils.dore_options_engine import OptionTradePlan, compute_dore_trade_plan
    close = list(100 * (1.012 ** np.arange(60)))
    price = close[-1]
    row = {**row, "EntryRef": price, "T2": price * 1.08, "ATR": price * 0.02}
    plan = compute_dore_trade_plan(row, close, _option_data(price), dte=14, symbol="TESTCO",
                                   market_regime="bullish", settings=settings)
    assert isinstance(plan, OptionTradePlan), plan
    return plan


def test_sector_strength_can_be_switched_off_and_is_recorded_on_the_plan():
    row = _row(100, CV1_EntryQuality=66, Sector="IT", SectorStrength=95, SectorStocks=10, SectorDirection="Rotating In")
    on = _conf_with(row, _ON)
    off = _conf_with(row, DoreOptionsSettings(enable_sector_strength=False))
    plain = _conf_with(_row(100, CV1_EntryQuality=66), _ON)
    assert on.confidence_score - off.confidence_score == pytest.approx(4.5, abs=0.11)
    assert off.confidence_score == plain.confidence_score and off.sector_adj == 0.0
    assert (on.sector, on.sector_strength, on.sector_direction, on.sector_adj) == ("IT", 95.0, "Rotating In", 4.5)
    assert on.to_dict()["sector_adj"] == 4.5


def test_max_adj_is_tunable_and_indices_are_never_tilted():
    row = _row(100, CV1_EntryQuality=66, Sector="IT", SectorStrength=100, SectorStocks=10)
    big = _conf_with(row, DoreOptionsSettings(enable_sector_strength=True, enable_sector_rotation=False, sector_strength_max_adj=10.0))
    small = _conf_with(row, DoreOptionsSettings(enable_sector_strength=True, enable_sector_rotation=False, sector_strength_max_adj=2.0))
    assert big.confidence_score - small.confidence_score == pytest.approx(8.0, abs=0.11)


def test_dore_table_shows_sector_strength_and_the_tilt():
    import pages.scanner as pg
    row = _row(100, CV1_EntryQuality=66, Sector="IT", SectorStrength=95, SectorStocks=10, SectorDirection="Rotating In")
    d = _conf_with(row, _ON).to_dict()
    html = pg._dore_options_plan_table_html(pd.DataFrame([d]))
    assert ">Sector<" in html and "IT" in html and "95" in html and "+4.5" in html
    none = pg._dore_options_plan_table_html(pd.DataFrame([_conf_with(_row(100, CV1_EntryQuality=66), DoreOptionsSettings()).to_dict()]))
    assert ">Sector<" in none and "--" in none                                # unavailable -> dashes, no crash
