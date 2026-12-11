"""
tests/test_dore_primary_table_conviction.py
─────────────────────────────────────────────────────────────────────────────
[2026-12-01, SG request: "high conviction strikes in the recommendations primary table"]

The primary DORE table (Today's / Previous Days' Setups) lists ACTIVE plans plus CLEAN, HIGH-CONVICTION
ENTRY recommendations. Everything else stays in the collapsed Pre-entry panel -- nothing is dropped.

  * threshold: stocks >= 75 (the 🟢 band), indices >= 60 (their tracking floor is 50 vs 65), both inclusive;
  * only ENTRY_READY / IN_ENTRY_ZONE count; anything blocking entry, inactive, missing confidence -> no;
  * ENTRY rows sit above ACTIVE rows, highest conviction first; ACTIVE stay newest-entry first;
  * the 10-row cap applies to ACTIVE plans only (an entered position is never pushed out by a recommendation);
  * the switch restores the old ACTIVE-only table; the blocked reason reaches the row dicts.
"""
from __future__ import annotations

import warnings

import pandas as pd
import pytest

warnings.filterwarnings("ignore")
pytest.importorskip("streamlit")

import pages.scanner as sc
from utils.dore_options_engine import DORE_OPTIONS_DEFAULTS
from utils.dore_options_persistence import (
    DoreOptionsPlan, DoreOptionsPlanStatus as S, active_plan_rows, high_conviction_threshold,
    is_high_conviction_entry, _today_str,
)


@pytest.fixture(autouse=True)
def _restore():
    keys = ("primary_table_show_entry_recommendations", "primary_table_min_confidence", "primary_table_min_confidence_index")
    old = {k: getattr(DORE_OPTIONS_DEFAULTS, k) for k in keys}
    # [2026-12-01] The switch is OFF by default (ACTIVE-only table). These tests exercise the
    # opt-in ENTRY-recommendation rows, so they switch it on; the default is pinned separately.
    DORE_OPTIONS_DEFAULTS.primary_table_show_entry_recommendations = True
    yield
    for k, v in old.items():
        setattr(DORE_OPTIONS_DEFAULTS, k, v)


def _row(symbol="TCS", status="IN_ENTRY_ZONE", conf=80.0, blocked="", inactive=False, entered="", **kw):
    return {"symbol": symbol, "direction": "CE", "status": status, "confidence_at_entry": conf,
            "activation_blocked_reason": blocked, "is_inactive": inactive, "entry_triggered_at": entered,
            "plan_age_days": 0, "strike": 100.0, "expiry": "2026-12-29", **kw}


# ── thresholds ──────────────────────────────────────────────────────────────
def test_entry_recommendations_are_off_by_default():
    from utils.dore_options_engine import DoreOptionsSettings
    assert DoreOptionsSettings().primary_table_show_entry_recommendations is False


def test_defaults_and_index_vs_stock_threshold():
    assert (DORE_OPTIONS_DEFAULTS.primary_table_min_confidence, DORE_OPTIONS_DEFAULTS.primary_table_min_confidence_index) == (75.0, 60.0)
    assert high_conviction_threshold("TCS") == 75.0
    for idx in ("NIFTY", "BANKNIFTY", "SENSEX"):
        assert high_conviction_threshold(idx) == 60.0


@pytest.mark.parametrize("symbol,conf,expected", [
    ("TCS", 75.0, True), ("TCS", 74.9, False), ("TCS", 91, True),
    ("NIFTY", 60.0, True), ("NIFTY", 59.9, False), ("BANKNIFTY", 66.2, True), ("SENSEX", 58.3, False),
])
def test_threshold_is_inclusive_and_symbol_aware(symbol, conf, expected):
    assert is_high_conviction_entry(_row(symbol, conf=conf)) is expected


@pytest.mark.parametrize("status,expected", [
    ("ENTRY_READY", True), ("IN_ENTRY_ZONE", True),
    ("ACTIVE", False), ("OPEN", False), ("WAITING_FOR_ENTRY", False), ("TRACKED", False), ("CLOSED", False),
])
def test_only_entry_statuses_qualify(status, expected):
    assert is_high_conviction_entry(_row(status=status)) is expected


@pytest.mark.parametrize("kw", [
    {"blocked": "Underlying not above EMA9"},                 # underlying not confirming
    {"blocked": "Late-entry cutoff"},
    {"blocked": "Stock option expires within the broker's no-buy window"},
    {"inactive": True},
    {"conf": None}, {"conf": float("nan")}, {"conf": True}, {"conf": "n/a"},
])
def test_blocked_inactive_or_unscored_never_qualify(kw):
    assert is_high_conviction_entry(_row(**kw)) is False


def test_blank_blocked_reason_variants_are_clean():
    for blank in ("", None, "   "):
        assert is_high_conviction_entry(_row(blocked=blank)) is True


def test_settings_change_the_bar_and_the_switch_turns_it_off():
    DORE_OPTIONS_DEFAULTS.primary_table_min_confidence = 85.0
    assert is_high_conviction_entry(_row(conf=80)) is False and is_high_conviction_entry(_row(conf=85)) is True
    DORE_OPTIONS_DEFAULTS.primary_table_show_entry_recommendations = False
    assert is_high_conviction_entry(_row(conf=99)) is False


# ── listing / split ─────────────────────────────────────────────────────────
def test_row_listed_rules():
    assert sc._dore_row_listed(_row(status="ACTIVE", conf=10)) is True                    # entered plans always listed
    assert sc._dore_row_listed(_row(status="IN_ENTRY_ZONE", conf=80)) is True
    assert sc._dore_row_listed(_row(status="IN_ENTRY_ZONE", conf=70)) is False
    assert sc._dore_row_listed(_row(status="WAITING_FOR_ENTRY", conf=95)) is False
    assert sc._dore_row_listed(_row(status="TRACKED", conf=95)) is False


def test_split_rows_moves_only_high_conviction_entry_up_and_loses_nothing():
    rows = [_row("A", "ACTIVE", 60), _row("B", "ENTRY_READY", 82), _row("C", "ENTRY_READY", 70),
            _row("D", "IN_ENTRY_ZONE", 90, blocked="Late-entry cutoff"), _row("E", "WAITING_FOR_ENTRY", 90),
            _row("F", "TRACKED", 90), _row("NIFTY", "IN_ENTRY_ZONE", 61)]
    listed, pre = sc._dore_split_rows(rows)
    assert sorted(r["symbol"] for r in listed) == ["A", "B", "NIFTY"]
    assert [r["symbol"] for r in pre] == ["C", "D", "E", "F"]                             # ENTRY, WAITING, TRACKED order
    assert {r["symbol"] for r in listed} | {r["symbol"] for r in pre} == {r["symbol"] for r in rows}


def test_switch_off_restores_active_only():
    DORE_OPTIONS_DEFAULTS.primary_table_show_entry_recommendations = False
    listed, pre = sc._dore_split_rows([_row("A", "ACTIVE"), _row("B", "ENTRY_READY", 95)])
    assert [r["symbol"] for r in listed] == ["A"] and [r["symbol"] for r in pre] == ["B"]


# ── ordering and the 10-row cap ─────────────────────────────────────────────
def _active(i):
    return _row(f"ACT{i:02d}", "ACTIVE", 70, entered=f"2026-12-01T{4 + i // 6:02d}:{(i * 7) % 60:02d}:00+00:00")


def test_entry_first_by_conviction_then_active_newest_entry_first():
    rows = [_active(1), _row("LOW", "ENTRY_READY", 76), _active(5), _row("TOP", "IN_ENTRY_ZONE", 91), _row("MID", "ENTRY_READY", 80)]
    entry, shown, overflow = sc._dore_primary_rows(rows)
    assert [r["symbol"] for r in entry] == ["TOP", "MID", "LOW"]                           # highest conviction first
    assert [r["symbol"] for r in shown] == ["ACT05", "ACT01"] and overflow == []           # newest entry first


def test_cap_applies_to_active_only_so_recommendations_never_push_positions_out():
    rows = [_active(i) for i in range(12)] + [_row(f"REC{i}", "ENTRY_READY", 80 + i) for i in range(4)]
    entry, shown, overflow = sc._dore_primary_rows(rows)
    assert len(entry) == 4 and len(shown) == sc.DORE_ACTIVE_TABLE_MAX_ROWS and len(overflow) == 2
    assert {r["symbol"] for r in shown} | {r["symbol"] for r in overflow} == {f"ACT{i:02d}" for i in range(12)}
    assert entry[0]["symbol"] == "REC3"                                                    # 83 is the highest


def test_missing_confidence_sorts_last_without_error():
    rows = [_row("A", "ENTRY_READY", 80), _row("B", "ENTRY_READY", 90)]
    rows[0]["confidence_at_entry"] = None
    entry, _, _ = sc._dore_primary_rows(rows)
    assert [r["symbol"] for r in entry] == ["B", "A"]


# ── the table HTML and the persisted row ────────────────────────────────────
def test_table_renders_recommendation_above_active_with_the_conviction_dot():
    rows = [_row("RECSTK", "IN_ENTRY_ZONE", 82, strike=250.0), _row("HELDSTK", "ACTIVE", 70, entered="2026-12-01T04:00:00+00:00",
                                                                     entry_locked=10.0, last_premium=11.0)]
    html = sc._dore_options_active_plans_table_html(pd.DataFrame(rows))
    assert html.index("RECSTK") < html.index("HELDSTK")
    assert "ENTRY" in html and "ACTIVE" in html and "🟢" in html


def test_active_plan_rows_carry_the_blocked_reason():
    plan = DoreOptionsPlan(symbol="TCS", direction="CE", strike=100.0, expiry="2026-12-29", status=S.IN_ENTRY_ZONE,
                           confidence_at_entry=80.0, activation_blocked_reason="Underlying not above EMA9",
                           created_date=_today_str())   # a fixed date goes stale -> inactive
    (row,) = active_plan_rows({plan.contract_key: plan})
    assert row["activation_blocked_reason"] == "Underlying not above EMA9"
    assert is_high_conviction_entry(row) is False                                         # and so it stays in the panel
    plan.activation_blocked_reason = ""
    (row,) = active_plan_rows({plan.contract_key: plan})
    assert is_high_conviction_entry(row) is True
