from datetime import date, datetime, time
from utils import market_session as ms


def _dt(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm)


def test_pre_cas_unchanged():
    assert ms.schedule_for(date(2026, 7, 31)).name == "pre-CAS"
    assert ms.phase(_dt(2026, 7, 31, 15, 20)) == "CTS"


def test_cas_v1_cas_stock_freezes_at_315():
    assert ms.phase(_dt(2026, 12, 2, 15, 10)) == "CTS"
    assert ms.phase(_dt(2026, 12, 2, 15, 15)) == "CAS"
    assert ms.price_is_frozen(_dt(2026, 12, 2, 15, 25))
    assert not ms.official_close_final(_dt(2026, 12, 2, 15, 34))
    assert ms.official_close_final(_dt(2026, 12, 2, 15, 35))


def test_cas_v1_non_cas_trades_to_330():
    assert ms.phase(_dt(2026, 12, 2, 15, 20), is_cas_stock=False) == "CTS"
    assert ms.phase(_dt(2026, 12, 2, 15, 30), is_cas_stock=False) == "CLOSE_FINAL"


def test_cas_v2_from_dec7():
    assert ms.schedule_for(date(2026, 12, 4)).name == "CAS-v1"
    assert ms.schedule_for(date(2026, 12, 7)).name == "CAS-v2"
    assert ms.phase(_dt(2026, 12, 7, 15, 20)) == "CTS"
    assert ms.phase(_dt(2026, 12, 7, 15, 30)) == "CAS"
    assert ms.official_close_final(_dt(2026, 12, 7, 15, 40))


def test_weekend_closed():
    assert ms.phase(_dt(2026, 12, 5, 11, 0)) == "CLOSED"


def test_market_hours_gate_follows_fo_close():
    from utils.time_utils import is_market_hours_ist
    assert is_market_hours_ist(_dt(2026, 12, 2, 15, 50))        # 15:40 + 15 buf
    assert not is_market_hours_ist(_dt(2026, 12, 2, 16, 0))
    assert is_market_hours_ist(_dt(2026, 12, 7, 15, 59))        # 15:45 + 15 buf
