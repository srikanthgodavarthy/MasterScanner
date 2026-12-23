"""Trade Priority Score: weights, floors as hard gates, and the table cell."""
import pytest

from pages import scanner as sc
from utils.trade_priority import trade_priority


def _row(ls=80, cv=70, eq=60, rec="Actionable"):
    return {"CV1_Leadership": ls, "CV1_Conviction": cv, "CV1_EntryQuality": eq,
            "Recommendation": rec}


def test_weighted_score():
    # 0.40*70 + 0.35*60 + 0.25*80
    assert trade_priority(_row()) == (69.0, "")


@pytest.mark.parametrize("pillars", [
    dict(ls=69, cv=100, eq=100),
    dict(ls=100, cv=59, eq=100),
    dict(ls=100, cv=100, eq=59),
])
def test_one_failed_floor_is_never_outweighed(pillars):
    score, why = trade_priority(_row(rec="Elite", **pillars))
    assert score is None and "floors" in why


def test_composite_minimum_still_applies():
    # Every pillar clears its floor (70/60/60) but the mean is below 66.
    assert trade_priority(_row(ls=70, cv=60, eq=60))[0] is None


def test_downgraded_recommendation_is_not_ranked():
    assert trade_priority(_row(ls=90, cv=90, eq=90, rec="Watch"))[0] is None


def test_floors_follow_settings():
    assert trade_priority(_row(), {"v4_actionable_entry_quality_min": 65})[0] is None


def test_missing_data_is_not_ranked():
    assert trade_priority(None)[0] is None
    assert trade_priority({"Recommendation": "Elite"})[0] is None
    assert trade_priority(_row(eq=float("nan")))[0] is None


def test_cell():
    assert ">69.0<" in sc._ap_priority_cell(69.0)
    cell = sc._ap_priority_cell(float("nan"), 'a"<b>')
    assert ">—<" in cell and "<b>" not in cell
