"""
tests/test_setup_closed_price.py
[2026-12-03, SG request] setup_plans.closed_price: the price an entered plan was closed at.

  * stop / T2 / remainder-stop closes record the bar price that tripped the level (same number as
    status_reason); max-holding auto-closes record the scan price;
  * never recorded for pre-entry stop, expiry, the price-less age sweep, or T1 (not a close);
  * manual close records a price only when one is supplied;
  * round-trips through to_db_dict() / _setup_plan_from_row(); unset -> NULL;
  * an upsert still succeeds when the closed_price column has not been migrated yet;
  * the backfill regex reads the price out of legacy status_reason text.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import utils.setup_persistence as sp
import utils.supabase_client as sb
from utils.setup_persistence import SetupPlan, SetupPlanStatus as S, advance_lifecycle

TODAY = date(2026, 12, 3)
TS = TODAY.isoformat()


def _plan(status=S.WAITING, age_days=1, source="LS"):
    return SetupPlan(
        setup_id="t1", symbol="TEST", source=source, status=status,
        first_seen_date=(TODAY - timedelta(days=age_days)).isoformat(),
        first_actionable_date=(TODAY - timedelta(days=age_days)).isoformat(),
        entry_locked=100.0, sl_locked=95.0, t1_locked=110.0, t2_locked=120.0, t3_locked=130.0,
    )


def test_active_stop_records_bar_low():
    p = _plan(S.ACTIVE)
    advance_lifecycle(p, 96.0, TS, bar_low=93.5, bar_high=99.0)
    assert p.status == S.CLOSED and p.closed_price == 93.5
    assert "93.50" in p.status_reason


def test_remainder_stop_and_t2_record_trigger_price():
    p = _plan(S.T1_HIT)
    advance_lifecycle(p, 100.0, TS, bar_low=94.0, bar_high=101.0)
    assert p.status == S.CLOSED and p.closed_price == 94.0
    q = _plan(S.T1_HIT)
    advance_lifecycle(q, 119.0, TS, bar_low=118.0, bar_high=121.0)
    assert q.status == S.CLOSED and q.closed_price == 121.0


def test_timeout_records_scan_price():
    p = _plan(S.ACTIVE, age_days=60)
    advance_lifecycle(p, 104.25, TS, bar_low=103.0, bar_high=105.0)
    assert p.status == S.CLOSED and "Auto-closed" in p.status_reason and p.closed_price == 104.25


def test_t1_is_not_a_close():
    p = _plan(S.ACTIVE)
    advance_lifecycle(p, 109.0, TS, bar_low=108.0, bar_high=110.5)
    assert p.status == S.T1_HIT and p.closed_price == 0.0


def test_pre_entry_stop_and_expiry_record_no_price():
    p = _plan(S.WAITING)
    advance_lifecycle(p, 94.0, TS, bar_low=93.0, bar_high=94.5)
    assert p.status == S.CLOSED and p.closed_price == 0.0
    q = _plan(S.WAITING, age_days=60)
    advance_lifecycle(q, 98.0, TS, bar_low=97.0, bar_high=99.0)
    assert q.status == S.EXPIRED and q.closed_price == 0.0


def test_age_sweep_records_no_price():
    p = _plan(S.ACTIVE, age_days=60)
    assert sp.age_out_stale_plan(p, TS)[0] and p.closed_price == 0.0


def test_manual_close_price_only_when_supplied():
    a = _plan(S.ACTIVE)
    assert sp.close_plan_manually(a) and a.closed_price == 0.0
    b = _plan(S.ACTIVE)
    assert sp.close_plan_manually(b, price=101.5) and b.closed_price == 101.5
    c = _plan(S.ACTIVE)
    assert sp.close_plan_manually(c, price="n/a") and c.closed_price == 0.0


def test_db_roundtrip_and_null_when_unset():
    assert _plan().to_db_dict()["closed_price"] is None
    p = _plan(S.ACTIVE)
    advance_lifecycle(p, 96.0, TS, bar_low=93.5, bar_high=99.0)
    row = p.to_db_dict()
    assert row["closed_price"] == 93.5
    assert sb._setup_plan_from_row(row).closed_price == 93.5
    assert sb._setup_plan_from_row({**row, "closed_price": None}).closed_price == 0.0


def test_upsert_survives_unmigrated_column(monkeypatch):
    calls = []

    def fake_upsert(table, rows, conflict_cols=None):
        calls.append([dict(r) for r in rows])
        if any("closed_price" in r for r in rows):
            raise Exception('column "closed_price" of relation "setup_plans" does not exist')

    monkeypatch.setattr(sb.db, "is_available", lambda: True)
    monkeypatch.setattr(sb.db, "upsert_rows", fake_upsert)
    row = _plan(S.CLOSED).to_db_dict(); row["closed_price"] = 93.5
    assert sb.upsert_setup_plan(row) is True
    assert "closed_price" not in calls[-1][0] and len(calls) == 2
    calls.clear()
    assert sb.upsert_setup_plans_batch([row]) is True
    assert "closed_price" not in calls[-1][0]


def test_upsert_real_error_still_fails(monkeypatch):
    monkeypatch.setattr(sb.db, "is_available", lambda: True)
    monkeypatch.setattr(sb.db, "upsert_rows", lambda *a, **k: (_ for _ in ()).throw(Exception("boom")))
    assert sb.upsert_setup_plan(_plan().to_db_dict()) is False


def test_backfill_regex_parses_legacy_reasons():
    sql = sb.CLOSED_PRICE_MIGRATION_SQL
    rx = re.search(r"substring\(status_reason from '(.*?)'\)", sql).group(1)
    for text, want in [("Stop hit at 900.00", "900.00"), ("Stop hit at 613.4", "613.4"),
                       ("Stopped out on remainder at 52.1", "52.1"),
                       ("Final target T2 hit at 1968", "1968")]:
        assert re.search(rx, text).group(1) == want
    guard = re.search(r"status_reason ~ '(.*?)'", sql).group(1)
    assert not re.search(guard, "Stop hit (93.00 < SL 95.00) before entry triggered")
    assert not re.search(guard, "Auto-closed after 21d — max holding period reached (SL/T1 not hit)")
