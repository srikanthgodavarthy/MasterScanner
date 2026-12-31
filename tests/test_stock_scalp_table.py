"""Stock Scalp tables rendered in the Index Scalp layout."""
from datetime import datetime

from pages.scanner import _stock_scalp_plans_html as render

PLAN = {"symbol": "ULTRACEMCO", "direction": "PE", "strike": 11600.0, "expiry": "2027-01-25", "qty": 50,
        "seen_at": datetime(2026, 12, 31, 10, 12), "time_stop": datetime(2026, 12, 31, 11, 12),
        "entry_premium": 345.3, "stop_premium": 300.5, "t1_premium": 404.0, "t2_premium": 450.0,
        "last_premium": 321.3, "last_quote_at": datetime(2026, 12, 31, 10, 48),
        "underlying": {"stop": 11570.0, "t1": 11390.0, "t2": 11320.0}, "meta": {}}


def test_open_row_shows_premiums_stock_levels_and_pnl():
    out = render([PLAN], closed=False)
    for text in ("11600 PE", "STOCK 11,570", "≈ ₹404.00", "-24.00 (-6.95%)", "11:12"):
        assert text in out
    assert "rgba(63,185,80" not in out


def test_t1_hit_and_warning_are_visible():
    out = render([dict(PLAN, t1_hit_at=datetime(2026, 12, 31, 10, 30),
                       meta={"unmonitored_since": "31 Dec 10:40", "unmonitored_missing": ["option"]})], False)
    assert "rgba(63,185,80" in out and "stop now at entry" in out and "NOT fully monitored" in out


def test_closed_stop_is_red_and_empty_table_says_none():
    closed = dict(PLAN, closed_reason="UNDERLYING_STOP", exit_premium=300.0, net_pnl=-2400.0,
                  closed_at=datetime(2026, 12, 31, 11, 0))
    out = render([closed], closed=True)
    assert "rgba(248,81,73" in out and "₹-2,400" in out
    assert "None" in render([], closed=True)
