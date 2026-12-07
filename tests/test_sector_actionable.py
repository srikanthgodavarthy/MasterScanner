"""Sector board: L/C/EQ averages, executable/actionable chips, tier labels."""
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
from utils import sector_actionable as sa


def _df():
    return pd.DataFrame({
        "Stock": ["TCS", "INFY", "WIPRO", "SUNPHARMA"],
        "%Chg": [1.0, 2.0, -1.0, 0.5],
        "CV1_Leadership": [80, 70, 40, 60],
        "CV1_Conviction": [60, 50, 30, 55],
        "CV1_EntryQuality": [70, 60, 20, 50],
        "Recommendation": ["Execute", "Actionable", "Skip", "Watch"],
        "LTP": [3500.0, 1500.0, 250.0, 1700.0],
    })


def test_board_has_scores_and_ordered_chips(monkeypatch):
    monkeypatch.setattr(sa, "get_sector", lambda s: "Pharma" if s == "SUNPHARMA" else "IT")
    b = sa.build_sector_actionable(_df()).set_index("Sector")
    it = b.loc["IT"]
    assert (it["L"], it["C"], it["EQ"]) == (63.0, 47.0, 50.0)
    assert it["AdvancingPct"] == 67.0
    assert (it["ExecutableCount"], it["ActionableCount"]) == (1, 1)
    assert [c["symbol"] for c in it["Stocks"]] == ["TCS", "INFY"]   # executable first
    assert b.loc["Pharma"]["Stocks"] == []                          # Watch is not actionable


def test_html_uses_new_labels(monkeypatch):
    monkeypatch.setattr(sa, "get_sector", lambda s: "IT")
    h = sa.sector_actionable_html(sa.build_sector_actionable(_df()))
    for needle in ("<th", ">L<", ">C<", ">EQ<", "EXECUTABLE", "ACTIONABLE"):
        assert needle in h
    for gone in (">READY<", ">PCA<", ">EM<"):
        assert gone not in h


def test_empty_and_missing_columns():
    assert sa.sector_actionable_html(sa.build_sector_actionable(pd.DataFrame())) == ""
    b = sa.build_sector_actionable(pd.DataFrame({"Stock": ["TCS"]}))
    assert b.iloc[0]["L"] is None and b.iloc[0]["Stocks"] == []
