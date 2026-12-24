"""Sectors page funnel: completed bars, sector-wide stages, eligibility gates."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from utils import sector_leaders as sl

IDX = pd.bdate_range("2026-01-05", "2026-12-23")


@pytest.mark.parametrize("now,daily,weekly", [
    # Wednesday midday: today's bar and this week are both partial.
    ("2026-12-16 12:00", "2026-12-15", "2026-12-11"),
    # Thursday evening before the 25 Dec holiday: the week is complete.
    ("2026-12-24 18:00", "2026-12-24", "2026-12-24"),
    ("2026-12-24 11:00", "2026-12-23", "2026-12-18"),
    ("2026-12-26 10:00", "2026-12-24", "2026-12-24"),
])
def test_only_completed_bars(now, daily, weekly):
    now = datetime.fromisoformat(now)
    assert sl.completed_cutoff("Daily", now) == pd.Timestamp(daily)
    assert sl.completed_cutoff("Weekly", now) == pd.Timestamp(weekly)


def _line(daily_pct):
    return pd.DataFrame({"close": 100 * (1 + daily_pct) ** np.arange(len(IDX)),
                         "volume": 2e6}, IDX)


@pytest.fixture
def market(monkeypatch):
    sectors = {"UP": "IT", "SLOW": "IT", "DOWN": "IT", "STALE": "IT",
               "FADE": "Auto", "OTHER": "Diversified"}
    monkeypatch.setattr(sl, "MIN_MEMBERS", 1)
    monkeypatch.setattr(sl, "MIN_COVERAGE", 0.7)
    history = {"UP": _line(0.004), "SLOW": _line(0.0002), "DOWN": _line(-0.003),
               "STALE": _line(0.004).iloc[:-10], "FADE": _line(0.004), "OTHER": _line(0.004)}
    rrg = pd.DataFrame([
        {"Sector": "IT", "RsRatio": 99.0, "RsMomentum": 101.0, "Quadrant": "Improving"},
        {"Sector": "Auto", "RsRatio": 102.0, "RsMomentum": 99.5, "Quadrant": "Weakening"},
    ])
    monkeypatch.setattr(sl, "get_sector", lambda s: sectors.get(s, "Diversified"))
    monkeypatch.setattr(sl, "compute_sector_rrg", lambda *a, **k: rrg)
    nifty = _line(0.001)["close"]
    return list(history), history, nifty


def test_rising_stage_is_sector_wide_and_cut_off(market):
    symbols, history, nifty = market
    history["UP"].iloc[-1, 0] *= 0.5          # partial bar after the cutoff
    out, _ = sl.build_rising_stocks(symbols, history, nifty, "Daily", IDX[-2])
    assert sorted(out["Stock"]) == ["FADE", "UP"]
    up = out.set_index("Stock").loc["UP"]
    assert np.isclose(up["LastChg"], 0.4)
    # The average includes SLOW and DOWN; STALE is reported as uncovered.
    mean = np.mean([(1 + r) ** 5 - 1 for r in (0.004, 0.0002, -0.003)]) * 100
    assert np.isclose(up["VsSector"], up["TrendChg"] - mean)
    assert up["SectorCoverage"] == "3/4"


def _scan(**over):
    row = {"Stock": "UP", "Recommendation": "Actionable", "CV1_Leadership": 80,
           "CV1_Conviction": 70, "CV1_EntryQuality": 65, "LTP": 101.0, "Entry": 100.0,
           "SL": 95.0, "T1": 115.0, "PlanStatus": "ACTIVE"}
    return pd.DataFrame([{**row, **over}])


def _funnel(market, scan, **kw):
    symbols, history, nifty = market
    rising, sectors = sl.build_rising_stocks(symbols, history, nifty, "Daily", IDX[-1])
    return sl.apply_funnel(rising, sectors, scan, **kw)


def test_funnel_passes_a_valid_candidate(market):
    res = _funnel(market, _scan())
    assert list(res["final"]["Stock"]) == ["UP"]
    assert res["counts"] == {"sectors": 1, "rising": 1, "cv": 1, "final": 1}
    assert res["final"].loc[0, ["RRPlanned", "RRRemaining"]].tolist() == [3.0, 2.33]


def test_phase_decides_eligibility_not_strength(market):
    # Auto is Weakening with strength above 50: excluded unless asked for.
    res = _funnel(market, _scan(Stock="FADE"))
    assert res["final"].empty and "FADE" not in set(res["dropped"]["Stock"])
    res = _funnel(market, _scan(Stock="FADE"), phases=("Weakening",))
    assert res["final"].loc[0, "SectorStrength"] > 50


@pytest.mark.parametrize("over,stage,reason", [
    (dict(CV1_EntryQuality=40), "3. CV4", "floors"),
    (dict(PlanStatus="WAITING"), "4. Trade plan", "Waiting"),
    (dict(PlanStatus="CLOSED"), "4. Trade plan", "CLOSED"),
    (dict(PlanStatus="NO_PLAN"), "4. Trade plan", "trigger"),
    (dict(LTP=94.0), "4. Trade plan", "stop"),
    (dict(LTP=116.0), "4. Trade plan", "target"),
    (dict(SL=0), "4. Trade plan", "Missing"),
    (dict(T1=105.0), "4. Trade plan", "Planned R:R"),
    (dict(LTP=108.0), "4. Trade plan", "Remaining R:R"),
    (dict(LTP=99.0), "4. Trade plan", "below entry"),
    (dict(LTP=99.0, PlanStatus="NO_PLAN", FreshBase=True), "4. Trade plan", "below entry"),
])
def test_funnel_reports_the_failed_gate(market, over, stage, reason):
    res = _funnel(market, _scan(**over))
    row = res["dropped"].set_index("Stock").loc["UP"]
    assert res["final"].empty and row["Stage"] == stage and reason in row["Reason"]


def test_triggered_without_a_plan_and_illiquid(market):
    assert not _funnel(market, _scan(PlanStatus="NO_PLAN", FreshBase=True))["final"].empty
    market[1]["UP"]["volume"] = 1000
    assert "traded value" in _funnel(market, _scan())["dropped"].set_index("Stock").loc["UP", "Reason"]


def test_thin_sector_is_left_out_and_reported(market, monkeypatch):
    monkeypatch.setattr(sl, "MIN_COVERAGE", 0.8)       # IT has 3 of 4
    symbols, history, nifty = market
    rising, sectors = sl.build_rising_stocks(symbols, history, nifty, "Daily", IDX[-1])
    it = sectors.set_index("Sector").loc["IT"]
    assert (it["Used"], it["Members"], bool(it["Covered"])) == (3, 4, False)
    assert "UP" not in set(rising["Stock"])


def test_missing_data(market):
    assert sl.build_rising_stocks(market[0], {}, market[2], "Daily", IDX[-1])[0].empty
    assert _funnel(market, pd.DataFrame())["final"].empty


@pytest.mark.parametrize("view", ["Daily", "Weekly"])
def test_with_the_real_rrg(view):
    rng = np.random.default_rng(1)
    symbols = ["TCS", "INFY", "WIPRO", "MARUTI", "EICHERMOT", "M&M"]
    history = {s: pd.DataFrame(
        {"close": 100 * np.cumprod(1 + 0.002 + rng.normal(0, 0.004, len(IDX))), "volume": 5e6}, IDX)
        for s in symbols}
    nifty = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.003, len(IDX))), IDX)
    rising, sectors = sl.build_rising_stocks(symbols, history, nifty, view, IDX[-1])
    assert set(sectors["Sector"]) == {"IT", "Auto"}
    assert set(sectors["Phase"]) <= {"Leading", "Weakening", "Lagging", "Improving"}
    assert set(rising["Stock"]) <= set(symbols)
