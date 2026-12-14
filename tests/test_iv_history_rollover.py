"""IV history date-rollover fix (2026-12-14).

Readings carry the IST trading date they were observed on; flush never files
yesterday's reading under today, and nothing is recorded outside the session.
"""
from datetime import date, datetime

import pytest

from utils import iv_history_store as ivh
from utils.time_utils import IST

MON_OPEN = datetime(2026, 12, 14, 10, 0, tzinfo=IST)     # Monday, in session


@pytest.fixture(autouse=True)
def _clean():
    ivh.reset()
    yield
    ivh.reset()


def _at(monkeypatch, dt):
    monkeypatch.setattr(ivh, "_ist_now", lambda: dt)


def _capture(monkeypatch):
    sent = []
    import utils.supabase_client as sb
    monkeypatch.setattr(sb, "save_iv_history_snapshot", lambda rows: sent.extend(rows) or True)
    # run the background flush inline
    monkeypatch.setattr(ivh._flush_executor, "submit", lambda fn: fn())
    return sent


def test_in_session_reading_is_recorded_with_its_own_date(monkeypatch):
    _at(monkeypatch, MON_OPEN)
    ivh.record_iv("TCS", 20.0, 22.0)
    assert ivh._today_iv["TCS"]["trade_date"] == date(2026, 12, 14)


@pytest.mark.parametrize("dt", [
    datetime(2026, 12, 14, 9, 0, tzinfo=IST),     # pre-open
    datetime(2026, 12, 14, 15, 45, tzinfo=IST),   # post-close
    datetime(2026, 12, 13, 11, 0, tzinfo=IST),    # Sunday
])
def test_out_of_session_reading_is_not_recorded(monkeypatch, dt):
    _at(monkeypatch, dt)
    ivh.record_iv("TCS", 20.0, 22.0)
    assert "TCS" not in ivh._today_iv


def test_yesterdays_reading_is_never_filed_under_today(monkeypatch):
    sent = _capture(monkeypatch)
    _at(monkeypatch, datetime(2026, 12, 11, 14, 0, tzinfo=IST))   # Friday
    ivh.record_iv("TCS", 20.0, 22.0)
    # Monday pre-market flush (the old bug: re-stamped as Monday)
    _at(monkeypatch, datetime(2026, 12, 14, 6, 0, tzinfo=IST))
    ivh.flush_to_supabase()
    assert sent == []
    assert "TCS" not in ivh._today_iv


def test_flush_uses_reading_date_and_averages_legs(monkeypatch):
    sent = _capture(monkeypatch)
    _at(monkeypatch, MON_OPEN)
    ivh.record_iv("INFY", 20.0, 24.0)
    ivh.record_iv("TCS", None, 18.0)
    ivh.flush_to_supabase()
    by = {r["symbol"]: r for r in sent}
    assert by["INFY"]["trade_date"] == "2026-12-14" and by["INFY"]["atm_iv"] == 22.0
    assert by["TCS"]["atm_iv"] == 18.0
