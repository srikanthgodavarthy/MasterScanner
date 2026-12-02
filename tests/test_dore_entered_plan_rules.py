"""
[2026-12-01, SG request] DORE outputs:

  * Total 10, high-conviction STOCKS only, active  -> activation_eligibility(), cap of 10, no retirement
  * pre-entry not required                          -> primary table lists ACTIVE plans only (see
                                                       test_dore_primary_table_conviction / tab_panels tests)
  * recently closed = T1, T2, SL or the 2-day timeout -> "Closed · Timeout" status + exits_only loader
  * once locked into entry, do not close on thesis invalidation, let it move to SL
                                                    -> EMA thesis exit, structural exit and replacement
                                                       of the weakest plan are all OFF by default

The mechanisms are kept behind flags, so each has an "on" test as well as an "off" one.
"""
from __future__ import annotations

import warnings
from datetime import date, timedelta

import pandas as pd
import pytest

warnings.filterwarnings("ignore")
pytest.importorskip("streamlit")

import pages.scanner as sc
import utils.dore_options_engine as eng
import utils.dore_options_persistence as per
import utils.supabase_client as sb
from utils.dore_live_state import _TechPlanView
from utils.dore_options_persistence import (
    DISPLAY_STATUS_CLOSED_SL, DISPLAY_STATUS_CLOSED_T1, DISPLAY_STATUS_CLOSED_T2,
    DISPLAY_STATUS_CLOSED_TIMEOUT, DISPLAY_STATUS_INACTIVE, DoreOptionsPlan, DoreOptionsPlanStatus as S,
    activation_eligibility, closed_plan_display_status, enrich_trade_plans_with_persistence,
)
from tests import test_dore_active_plans_greeks_columns as tc
from tests.test_dore_review_fixes import clock_open  # noqa: F401  (fixture: late-entry gate open)

D = eng.DORE_OPTIONS_DEFAULTS


# ── helpers ──────────────────────────────────────────────────────────────────
def _view(conf, symbol="TESTCO", premium=None, underlying=None):
    d = tc._plan_dict()
    d["confidence_score"], d["symbol"] = conf, symbol
    live = {"current_premium": d["primary"]["premium"] if premium is None else premium,
            "live_underlying_price": d["current_price"] if underlying is None else underlying,
            "premium_change_pct": None}
    return _TechPlanView(plan=d, live=live), d


def _cycle(view, book=None):
    _, upd = enrich_trade_plans_with_persistence([view], existing_plans=book or {})
    return upd


def _only(upd, symbol="TESTCO"):
    got = [p for p in upd if p.symbol == symbol]
    return got[0] if got else None


def _enter(conf=80.0):
    """One cycle that mints AND enters a TESTCO CE plan. Returns (plan, plan_dict, book)."""
    v, d = _view(conf)
    plan = _only(_cycle(v))
    assert plan.status == S.ACTIVE
    return plan, d, {plan.contract_key: plan}


# ── eligibility ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("symbol,conf,ok", [
    ("TCS", 75.0, True), ("TCS", 74.9, False), ("TCS", 91, True), ("TCS", 0, False),
    ("TCS", None, False), ("TCS", float("nan"), False), ("TCS", True, False),
    ("NIFTY", 99, False), ("BANKNIFTY", 99, False), ("SENSEX", 99, False),
])
def test_eligibility_is_stocks_only_and_inclusive_at_the_conviction_bar(symbol, conf, ok):
    assert activation_eligibility(symbol, conf)[0] is ok


def test_eligibility_reasons_are_readable():
    assert "stocks only" in activation_eligibility("NIFTY", 99)[1]
    why = activation_eligibility("TCS", 70)[1]
    assert "high-conviction bar" in why and "70" in why and "75" in why
    assert "n/a" in activation_eligibility("TCS", None)[1]
    assert activation_eligibility("TCS", 80) == (True, "")


def test_each_gate_can_be_switched_off_independently(monkeypatch):
    # stocks-only off: an index is judged by its OWN conviction bar (60), so 70 clears it and 55 does not
    monkeypatch.setattr(D, "activation_stocks_only", False)
    assert activation_eligibility("NIFTY", 70) == (True, "")
    assert activation_eligibility("NIFTY", 55)[0] is False
    monkeypatch.setattr(D, "activation_stocks_only", True)
    # conviction off: any stock clears, an index still does not (stocks-only is a separate gate)
    monkeypatch.setattr(D, "activation_high_conviction_only", False)
    assert activation_eligibility("TCS", 10) == (True, "")
    assert activation_eligibility("NIFTY", 99)[0] is False


def test_both_flags_off_make_everything_eligible(monkeypatch):
    monkeypatch.setattr(D, "activation_stocks_only", False)
    monkeypatch.setattr(D, "activation_high_conviction_only", False)
    assert activation_eligibility("NIFTY", 10) == (True, "")
    assert activation_eligibility("TCS", None) == (True, "")


def test_a_broken_settings_object_fails_open():
    class _Boom:
        def __getattr__(self, name):
            raise RuntimeError("boom")
    assert activation_eligibility("TCS", 10, _Boom()) == (True, "")


# ── mint and entry ───────────────────────────────────────────────────────────
def test_an_index_is_never_minted_even_at_very_high_confidence(clock_open):
    v, _ = _view(97.0, symbol="NIFTY")
    assert _only(_cycle(v), "NIFTY") is None


def test_a_stock_below_the_bar_is_not_minted_and_at_the_bar_it_enters(clock_open):
    below, _ = _view(70.0)                       # above the 65 tracking floor, below the 75 bar
    assert _only(_cycle(below)) is None
    at_bar, _ = _view(75.0)
    plan = _only(_cycle(at_bar))
    assert plan is not None and plan.status == S.ACTIVE


def test_confidence_falling_below_the_bar_blocks_entry_of_an_already_tracked_plan(clock_open):
    v1, _ = _view(80.0, premium=tc._plan_dict()["primary"]["premium"] * 1.25)   # above the zone: tracked, not entered
    plan = _only(_cycle(v1))
    assert plan is not None and plan.status != S.ACTIVE and plan.is_open()
    book = {plan.contract_key: plan}

    v2, _ = _view(70.0)                                                          # in the zone, but below the bar
    plan = _only(_cycle(v2, book))
    assert plan.status != S.ACTIVE
    assert "high-conviction bar" in (plan.activation_blocked_reason or "")

    v3, _ = _view(82.0)                                                          # back above the bar
    plan = _only(_cycle(v3, {plan.contract_key: plan}))
    assert plan.status == S.ACTIVE


def test_with_both_gates_off_an_index_can_still_enter(clock_open, monkeypatch):
    monkeypatch.setattr(D, "activation_stocks_only", False)
    monkeypatch.setattr(D, "activation_high_conviction_only", False)
    v, _ = _view(60.0, symbol="NIFTY")
    plan = _only(_cycle(v), "NIFTY")
    assert plan is not None and plan.status == S.ACTIVE


# ── index plans that can never enter are swept ───────────────────────────────
def _bare(symbol, status, **kw):
    today = per._today_str()
    exp = (date.fromisoformat(today) + timedelta(days=20)).isoformat()
    at = f"{today}T04:30:00+00:00"
    base = dict(plan_id=f"{symbol}-{status.value}", symbol=symbol, direction="CE", strike=100.0, expiry=exp,
                created_date=today, created_at=at, status=status, confidence_at_entry=60.0)
    base.update(kw)
    return DoreOptionsPlan(**base)


def test_sweep_closes_pre_entry_index_plans_and_never_touches_entered_ones(monkeypatch):
    outcomes = []
    monkeypatch.setattr(per, "_record_dore_final_outcome", lambda p: outcomes.append(p.symbol))
    pre = _bare("NIFTY", S.TRACKED, strike=24000.0)
    wait = _bare("BANKNIFTY", S.WAITING_FOR_ENTRY, strike=55000.0)
    held = _bare("SENSEX", S.ACTIVE, strike=76000.0, entry_locked=10.0, sl_locked=6.0, target1_locked=14.0,
                 target2_locked=18.0, entry_triggered_at=f"{per._today_str()}T04:40:00+00:00")
    stock = _bare("TESTCO", S.TRACKED, strike=100.0)
    book = {p.contract_key: p for p in (pre, wait, held, stock)}
    enrich_trade_plans_with_persistence([], existing_plans=book)
    for p in (pre, wait):
        assert p.status == S.CLOSED and p.closed_reason_code == "STALE_NO_ENTRY" and "stocks only" in p.closed_reason
    assert held.status == S.ACTIVE                       # an entered index plan runs to its own exit
    assert stock.status == S.TRACKED                     # a stock plan is not this sweep's business
    assert outcomes == []                                # never traded -> no outcome record


def test_sweep_is_off_when_stocks_only_is_off(monkeypatch):
    monkeypatch.setattr(D, "activation_stocks_only", False)
    pre = _bare("NIFTY", S.TRACKED, strike=24000.0)
    enrich_trade_plans_with_persistence([], existing_plans={pre.contract_key: pre})
    assert pre.status == S.TRACKED


# ── once entered: only SL / T2 / timeout / expiry ────────────────────────────
def test_thesis_invalidation_does_not_close_an_entered_plan_by_default(clock_open):
    assert D.enable_ema_thesis_exit is False
    plan, d, book = _enter()
    below_ema = d["activation_ema9"] * 0.97                      # a CE whose underlying has lost EMA9
    v, _ = _view(80.0, underlying=below_ema)
    plan = _only(_cycle(v, book))
    assert plan.status == S.ACTIVE and not (plan.closed_reason_code or "")


def test_thesis_exit_still_works_when_switched_back_on(clock_open, monkeypatch):
    plan, d, book = _enter()
    monkeypatch.setattr(D, "enable_ema_thesis_exit", True)
    v, _ = _view(80.0, underlying=d["activation_ema9"] * 0.97)
    plan = _only(_cycle(v, book))
    assert plan.status == S.CLOSED and plan.closed_reason_code == "THESIS_INVALIDATION"


def test_the_premium_stop_still_closes_an_entered_plan_even_with_the_underlying_below_ema(clock_open):
    plan, d, book = _enter()
    v, _ = _view(80.0, premium=plan.sl_locked * 0.99, underlying=d["activation_ema9"] * 0.97)
    plan = _only(_cycle(v, book))
    assert plan.status == S.CLOSED and plan.closed_reason_code == "STOP_LOSS"


def test_structural_invalidation_does_not_close_an_entered_plan_by_default(clock_open):
    assert D.enable_structural_invalidation_exit is False
    plan, d, book = _enter()
    plan.structural_invalidation_level = d["current_price"] * 1.10      # CE: breached (underlying below it)
    v, _ = _view(80.0)
    plan = _only(_cycle(v, book))
    assert plan.status == S.ACTIVE and not (plan.closed_reason_code or "")


def test_structural_exit_still_works_when_switched_back_on(clock_open, monkeypatch):
    plan, d, book = _enter()
    plan.structural_invalidation_level = d["current_price"] * 1.10
    monkeypatch.setattr(D, "enable_structural_invalidation_exit", True)
    v, _ = _view(80.0)
    plan = _only(_cycle(v, book))
    assert plan.status == S.CLOSED and plan.closed_reason_code == "STRUCTURAL_INVALIDATION"


def test_target_2_still_closes_and_t1_still_only_moves_the_stop(clock_open):
    plan, d, book = _enter()
    v, _ = _view(80.0, premium=plan.target1_locked * 1.001)
    plan = _only(_cycle(v, book))
    assert plan.status == S.ACTIVE and plan.t1_hit_at and plan.sl_locked == plan.entry_locked   # T1: breakeven stop
    v, _ = _view(80.0, premium=plan.target2_locked * 1.001)
    plan = _only(_cycle(v, {plan.contract_key: plan}))
    assert plan.status == S.CLOSED and plan.closed_reason_code == "TARGET_2"


# ── recently closed = T1 / T2 / SL / timeout ─────────────────────────────────
@pytest.mark.parametrize("code,reason,t1,expected", [
    ("TARGET_2", "Target 2 hit", "", DISPLAY_STATUS_CLOSED_T2),
    ("STOP_LOSS", "Stop-loss hit", "", DISPLAY_STATUS_CLOSED_SL),
    ("TIMEOUT", "Max holding period (2 sessions)", "", DISPLAY_STATUS_CLOSED_TIMEOUT),
    ("EXPIRY", "Contract expired", "", DISPLAY_STATUS_CLOSED_TIMEOUT),
    ("TIMEOUT", "Max holding period (2 sessions)", "2026-12-01T05:00:00+00:00", DISPLAY_STATUS_CLOSED_T1),
    ("STOP_LOSS", "Stop-loss hit", "2026-12-01T05:00:00+00:00", DISPLAY_STATUS_CLOSED_SL),   # SL wins over T1
    ("THESIS_INVALIDATION", "EMA thesis broke", "", DISPLAY_STATUS_INACTIVE),                 # legacy rows
    ("STRUCTURAL_INVALIDATION", "Structural invalidation", "", DISPLAY_STATUS_INACTIVE),
    ("INVALIDATED", "Retired — portfolio full", "", DISPLAY_STATUS_INACTIVE),
    ("STALE_NO_ENTRY", "Expired before entry", "", DISPLAY_STATUS_INACTIVE),                   # never entered
    ("THESIS_INVALIDATION", "EMA thesis broke", "2026-12-01T05:00:00+00:00", DISPLAY_STATUS_CLOSED_T1),
    ("", "Max holding period (2 days)", "", DISPLAY_STATUS_CLOSED_TIMEOUT),                   # legacy, no code
])
def test_closed_display_status(code, reason, t1, expected):
    assert closed_plan_display_status(code, reason, t1) == expected


class _FakeDb:
    def __init__(self):
        self.calls = []

    def is_available(self):
        return True

    def fetch_all(self, sql, params):
        self.calls.append((sql, params))
        return [{"symbol": "X"}]


def test_exits_only_loader_narrows_to_entered_exits_and_default_is_unchanged(monkeypatch):
    fake = _FakeDb()
    monkeypatch.setattr(sb, "db", fake)
    sb.load_recently_closed_dore_options_plans(limit=30, exits_only=True)
    sql, params = fake.calls[-1]
    assert "entry_locked IS NOT NULL" in sql
    assert "closed_reason_code IN ('STOP_LOSS', 'TARGET_2', 'TIMEOUT', 'EXPIRY')" in sql
    assert "COALESCE(t1_hit_at::text, '') <> ''" in sql
    assert "'THESIS_INVALIDATION'" not in sql and "'STRUCTURAL_INVALIDATION'" not in sql and "'INVALIDATED'" not in sql
    assert "STALE_NO_ENTRY" in sql and params == ("CLOSED", 30)

    sb.load_recently_closed_dore_options_plans(limit=30)                  # other callers: unchanged
    assert "TIMEOUT" not in fake.calls[-1][0] and "t1_hit_at" not in fake.calls[-1][0]


def test_the_active_tab_asks_for_exits_only_and_never_loads_the_never_entered_list():
    import inspect
    src = inspect.getsource(sc._render_dore_options_active_plans_tab)
    assert "exits_only=True" in src
    assert "load_recently_closed_never_entered_dore_options_plans" not in src
    assert "Pre-entry plans not shown above" not in src


def test_timeout_badge_is_amber_not_green_and_not_red():
    df = pd.DataFrame([{"symbol": "TCS", "direction": "CE", "strike": 3000.0, "expiry": "2026-12-29",
                        "entry_locked": 50.0, "last_premium": 47.0, "closed_reason_code": "TIMEOUT",
                        "closed_reason": "Max holding period (2 sessions)", "t1_hit_at": "",
                        "closed_at": "2026-12-01T09:00:00+00:00"}])
    html = sc._dore_options_closed_plans_table_html(df)
    assert "Closed · Timeout" in html and "#d29922" in html
