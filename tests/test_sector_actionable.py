"""Sector board: strength/breadth/momentum scores, executable/actionable chips."""
import warnings
import pandas as pd
warnings.filterwarnings("ignore")
from utils import sector_actionable as sa


def _df():
    return pd.DataFrame({
        "Stock": ["TCS", "INFY", "WIPRO", "SUNPHARMA"],
        "%Chg": [1.0, 2.0, -1.0, 0.5],
        "CV1_Leadership": [80, 70, 40, 60],
        "Recommendation": ["Execute", "Actionable", "Skip", "Watch"],
        "LTP": [3500.0, 1500.0, 250.0, 1700.0],
    })


def _frames():
    rot = pd.DataFrame({"Sector": ["IT", "Pharma"], "RotationStrength": [72.4, 55.0]})
    seb = pd.DataFrame({"Sector": ["IT", "Pharma"], "BreadthScore": [68.0, 40.0]})
    sem = pd.DataFrame({"Sector": ["IT", "Pharma"], "Momentum3M": [64.0, 47.0]})
    return rot, seb, sem


def test_scores_come_from_existing_sector_frames(monkeypatch):
    monkeypatch.setattr(sa, "get_sector", lambda s: "Pharma" if s == "SUNPHARMA" else "IT")
    b = sa.build_sector_actionable(_df(), *_frames()).set_index("Sector")
    it = b.loc["IT"]
    assert (it["Strength"], it["Breadth"], it["Momentum"]) == (72.0, 68.0, 64.0)
    assert it["AdvancingPct"] == 67.0
    assert (it["ExecutableCount"], it["ActionableCount"]) == (1, 1)
    assert [c["symbol"] for c in it["Stocks"]] == ["TCS", "INFY"]   # executable first
    assert b.loc["Pharma"]["Stocks"] == []                          # Watch is not actionable
    assert list(sa.build_sector_actionable(_df(), *_frames())["Sector"]) == ["IT", "Pharma"]  # strongest first


def test_html_labels(monkeypatch):
    monkeypatch.setattr(sa, "get_sector", lambda s: "IT")
    h = sa.sector_actionable_html(sa.build_sector_actionable(_df(), *_frames()))
    for needle in ("STRENGTH", "BREADTH", "MOMENTUM", "EXECUTABLE", "ACTIONABLE"):
        assert needle in h
    for gone in (">READY<", ">PCA<", ">EM<", ">EQ<"):
        assert gone not in h


def test_empty_and_missing_frames():
    assert sa.sector_actionable_html(sa.build_sector_actionable(pd.DataFrame())) == ""
    b = sa.build_sector_actionable(pd.DataFrame({"Stock": ["TCS"]}))
    assert b.iloc[0]["Strength"] is None and b.iloc[0]["Stocks"] == []
