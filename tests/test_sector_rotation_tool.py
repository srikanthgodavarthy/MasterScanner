"""Sector Rotation Command Center: master table, picks, labels, html."""
import pandas as pd
from utils import sector_rotation_tool as t


def _df():
    return pd.DataFrame({
        "Stock": ["TCS", "INFY", "WIPRO", "SUNPHARMA", "CIPLA"],
        "%Chg": [1.0, 2.0, -1.0, 0.5, -0.5],
        "Recommendation": ["Elite", "Actionable", "Skip", "Execute", "Actionable"],
        "CV1_Leadership": [80, 70, 40, 60, 55], "CV1_Composite": [85, 70, 30, 75, 60],
        "Entry": [3500.0, 1500.0, 250.0, 1700.0, 1400.0], "SL": [3400.0, 1450.0, 0, 1650.0, 1350.0],
        "T1": [3700.0, 1600.0, 0, 1800.0, 1500.0], "T2": [3900.0, 1700.0, 0, 1900.0, 1600.0],
        "EntryLocked": [3510.0, 0, 0, 1700.0, 1400.0], "PlanStatus": ["ACTIVE", "WAITING", "", "T1_HIT", "WAITING"],
    })


def _frames():
    rot = pd.DataFrame({"Sector": ["IT", "Pharma"], "RotationStrength": [72.0, 40.0],
                        "Direction": ["Rotating In", "Rotating Out"], "SuggestedAction": ["BUY", "REDUCE"],
                        "Mom5D": [2.0, -1.0], "Mom20D": [5.0, -4.0], "NetInflow5D": [10.0, -8.0],
                        "BreadthScore": [68.0, 35.0]})
    seb = pd.DataFrame({"Sector": ["IT", "Pharma"], "BreadthScore": [68.0, 35.0], "PctRs55Positive": [70.0, 30.0],
                        "PctRsiAbove50": [60.0, 40.0], "PctAboveSma20": [70.0, 30.0],
                        "PctAboveSma50": [65.0, 35.0], "PctAboveSma100": [60.0, 40.0]})
    sem = pd.DataFrame({"Sector": ["IT", "Pharma"], "Momentum1M": [70.0, 40.0],
                        "Momentum3M": [62.0, 44.0], "Momentum6M": [58.0, 46.0]})
    stats = pd.DataFrame({"Sector": ["IT", "Pharma"], "AvgChg": [0.7, 0.0], "NetInflowCr": [12.0, -5.0],
                          "StockCount": [3, 2], "Advancing": [2, 1], "AvgLeadership": [63.0, 58.0], "OppScore": [60.0, 50.0]})
    return stats, rot, seb, sem


def _master(monkeypatch=None):
    stats, rot, seb, sem = _frames()
    return t.build_sector_master(_df(), stats, pd.DataFrame(), rot, seb, sem)


def test_master_carries_every_page_metric():
    m = _master().set_index("Sector")
    assert list(_master().columns) == t.MASTER_COLUMNS
    it = m.loc["IT"]
    assert (it["Strength"], it["Breadth"], it["Mom3M"], it["Mom20D"], it["Sma50"]) == (72.0, 68.0, 62.0, 5.0, 65.0)
    assert (it["Executable"], it["Actionable"]) == (1, 1)
    assert it["AdvancingPct"] == 67.0 and it["FlowToday"] == 12.0 and it["Flow5D"] == 10.0
    assert list(_master()["Sector"])[0] == "IT"                      # strongest first


def test_phase_signal_alignment():
    assert t._phase(62, 70) == "Leading" and t._phase(62, 50) == "Weakening"
    assert t._phase(44, 50) == "Improving" and t._phase(44, 40) == "Lagging"
    assert t._phase(None, 50) == "n/a"
    m = _master().set_index("Sector")
    assert m.loc["IT", "Phase"] == "Leading" and m.loc["IT", "Signal"] == "Confirmed ↑"
    assert m.loc["Pharma", "Phase"] == "Lagging" and m.loc["Pharma", "Signal"] == "Confirmed ↓"
    assert t._alignment("Leading", "Rotating In") == "Tailwind"
    assert t._alignment("Lagging", "Rotating Out") == "Headwind"
    assert t._alignment("Weakening", "Stable") == "Neutral"


def test_picks_levels_status_and_filters():
    m = _master()
    p = t.build_sector_picks(_df(), m).set_index("Stock")
    assert set(p.index) == {"TCS", "INFY", "CIPLA"}                  # SUNPHARMA plan is T1_HIT -> hidden
    assert p.loc["TCS", "Entry"] == 3510.0                           # frozen plan level wins
    assert p.loc["INFY", "Entry"] == 1500.0                          # falls back to live (locked = 0)
    assert round(p.loc["TCS", "RR"], 2) == round((3700 - 3510) / (3510 - 3400), 2)
    assert p.loc["TCS", "Status"] == "EXECUTABLE" and p.loc["INFY", "Status"] == "ACTIONABLE"
    assert p.loc["TCS", "Alignment"] == "Tailwind" and p.loc["CIPLA", "Alignment"] == "Headwind"
    assert list(t.build_sector_picks(_df(), m)["Stock"])[0] == "TCS"  # Elite first
    assert "SUNPHARMA" in set(t.build_sector_picks(_df(), m, hide_dead_plans=False)["Stock"])


def test_kpis_and_html():
    m = _master()
    p = t.build_sector_picks(_df(), m)
    k = t.build_kpis(m, p)
    assert (k["rotating_in"], k["rotating_out"], k["executable"], k["actionable"]) == (1, 1, 2, 2)
    assert k["top_sector"] == "IT"
    for needle in ("ROTATING IN", "EXECUTABLE", "NET FLOW"):
        assert needle in t.kpi_cards_html(k)
    assert "LEADING" in t.phase_board_html(m)


def test_empty_inputs_are_safe():
    assert t.build_sector_master(pd.DataFrame()).empty
    assert t.build_sector_picks(pd.DataFrame(), pd.DataFrame()).empty
    assert t.kpi_cards_html({}) == "" and t.phase_board_html(pd.DataFrame()) == ""


def test_rotation_map_axes_fit_outlier_pinned_and_labels_placed():
    import numpy as np
    import pytest
    pytest.importorskip("plotly")
    rng = np.random.default_rng(3)
    names = [f"Sector{i:02d}" for i in range(22)]
    m = pd.DataFrame({"Sector": names, "Mom3M": rng.normal(45, 6, 22), "Mom1M": rng.normal(50, 7, 22),
                      "Direction": ["Rotating In"] * 22, "Action": ["BUY"] * 22, "Phase": ["Leading"] * 22,
                      "Executable": rng.integers(0, 4, 22), "Actionable": rng.integers(0, 4, 22)})
    m.loc[0, ["Mom3M", "Mom1M"]] = [98.0, 5.0]                       # far outlier (like Media)
    fig = t.rotation_map_figure(m)
    x = fig.data[0]
    assert fig.layout.xaxis.range[1] < 100 and fig.data[0].marker.symbol[0] == "diamond"   # outlier pinned
    assert max(x.x) <= fig.layout.xaxis.range[1]
    pts = [{"name": n, "px": rng.random(), "py": rng.random(), "r": 6, "prio": i} for i, n in enumerate(names)]
    pos = t._place_labels(pts)
    assert 0 < len(pos) <= len(names)
    assert t.rotation_map_figure(pd.DataFrame()) is None
