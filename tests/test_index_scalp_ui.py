"""Index Scalp panel rendering."""
from datetime import timedelta

import pandas as pd

import pages.scanner as scanner
from test_index_scalp import _after, _chain, _chain_for, _day, _series
from utils import index_scalp as sc


def _signal():
    td = _day(-4.0, 36)
    s = _series(td)
    r = sc.evaluate_index("NIFTY", s, s, lambda: (_chain_for(td), "2026-12-24", 0), _after(td))
    assert r["status"] == "SIGNAL", r["reason"]
    return r, _after(td)


def test_signal_row_separates_exact_index_levels_from_estimated_premiums():
    r, now = _signal()
    h = scanner._index_scalp_table_html({"NIFTY": r}, now)
    assert "BUY PE" in h and "Index stop / T1 / T2" in h and "Entry (ask)" in h
    assert h.count("≈ ₹") == 3 and "≈ Stop" in h and "Delta-only estimate" in h      # three estimated premium levels
    assert "R:R gross / net" in h and "expiry day" in h and "Exit by" in h
    assert "flat brokerage not in net R:R" in h                                     # costs caveat is visible
    assert "completed 5-minute bars only" in h and "replay_index_scalp.py" in h


def test_rearmed_window_shows_trend_start():
    r, now = _signal()
    h = scanner._index_scalp_table_html({"NIFTY": r}, now)
    assert (r["since"] > r["trend_since"]) == ("trend since" in h)


def test_exit_by_matches_the_anchored_deadline():
    r, now = _signal()
    h = scanner._index_scalp_table_html({"NIFTY": r}, now)
    assert f"{r['time_stop']:%H:%M}" in h
    later = scanner._index_scalp_table_html({"NIFTY": r}, now + timedelta(minutes=2))
    assert f"{r['time_stop']:%H:%M}" in later


def test_no_signal_row_shows_reason_votes_and_feed_notes():
    td = _day(0.0, 30, noise=10.0)
    s = _series(td)
    q = sc.evaluate_index("BANKNIFTY", s, None, lambda: (_chain(), "2026-12-24", 2), _after(td))
    h = scanner._index_scalp_table_html({"BANKNIFTY": q}, _after(td))
    assert "NO SIGNAL" in h and "No agreement" in h and "futures feed unavailable" in h
    assert "SENSEX" in h and "No read this refresh" in h and "NIFTY" in h


def test_reason_text_is_html_escaped():
    h = scanner._index_scalp_table_html({"NIFTY": {"index": "NIFTY", "status": "NO_SIGNAL",
                                                   "reason": "<script>x</script>", "direction_read": {}}}, None)
    assert "<script>" not in h and "&lt;script&gt;" in h


def test_panel_is_inert_when_market_closed(monkeypatch):
    import utils.time_utils as tu

    monkeypatch.setattr(tu, "is_market_hours_ist", lambda *a, **k: False)

    def boom():
        raise AssertionError("must not fetch while the market is closed")
    monkeypatch.setattr(sc, "cached_index_scalps", boom)
    scanner._index_scalp_panel()
