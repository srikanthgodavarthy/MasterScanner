"""Index Scalp panel rendering (DORE-style layout, 2026-12-28)."""
import copy
import re
from datetime import timedelta

import pages.scanner as scanner
from test_index_scalp import _after, _chain, _chain_for, _day, _series
from utils import index_scalp as sc


def _signal(dte=0):
    td = _day(-4.0, 36)
    s = _series(td)
    r = sc.evaluate_index("NIFTY", s, s, lambda: (_chain_for(td), "2026-12-24", dte), _after(td))
    assert r["status"] == "SIGNAL", r["reason"]
    return r, _after(td)


def _cells(html_):
    return re.findall(r"<td[^>]*>(.*?)</td>", html_, flags=re.S)


def _heads(html_):
    return re.findall(r"<th(?:\s[^>]*)?>(.*?)</th>", html_)


def test_columns_follow_the_dore_layout():
    r, now = _signal()
    h = scanner._index_scalp_table_html({"NIFTY": r}, now)
    assert _heads(h) == ["Index", "CMP / Day %", "Signal / Strike", "To Strike", "Agreement",
                         "Current Premium, Entry Ask", "≈ SL", "≈ T1", "≈ T2", "P&L, Net R:R", "Exit By"]


def test_strike_and_direction_share_one_cell_with_expiry_and_notes():
    r, now = _signal(dte=0)
    c = _cells(scanner._index_scalp_table_html({"NIFTY": r}, now))
    sig = c[2]
    assert f"{r['contract']['strike']:g}" in sig and ">PE</span>" in sig and "#f85149" in sig
    assert "BUY · exp 24 Dec (0d)" in sig and "expiry day" in sig


def test_cmp_shows_price_and_signed_day_change():
    r, now = _signal()
    r["direction_read"]["day_chg_pct"] = -0.85
    c = _cells(scanner._index_scalp_table_html({"NIFTY": r}, now))
    assert f"{r['spot']:,.0f}" in c[1] and "-0.85%" in c[1] and "#f85149" in c[1]
    r["direction_read"]["day_chg_pct"] = 0.4
    assert "+0.40%" in _cells(scanner._index_scalp_table_html({"NIFTY": r}, now))[1]


def test_to_strike_distance_and_otm_itm_in_the_trades_direction():
    base, now = _signal()
    for direction, strike_off, label in (("CE", +100, "OTM"), ("CE", -100, "ITM"), ("PE", -100, "OTM"), ("PE", +100, "ITM")):
        r = copy.deepcopy(base)
        r["direction"] = direction
        r["contract"]["strike"] = round(r["spot"]) + strike_off
        cell = _cells(scanner._index_scalp_table_html({"NIFTY": r}, now))[3]
        assert label in cell and ("OTM" in cell) != ("ITM" in cell)
        assert re.search(r"\b10[0-1] pts", cell)


def test_agreement_cell_shows_agreement_out_of_four_with_the_four_votes():
    r, now = _signal()
    cell = _cells(scanner._index_scalp_table_html({"NIFTY": r}, now))[4]
    assert re.search(r"[34]/4", cell) and all(k in cell for k in ("EMA", "VWAP", "ORB", "OPEN"))


def test_premium_levels_headline_with_exact_index_level_underneath_and_gross_under_net():
    r, now = _signal()
    h = scanner._index_scalp_table_html({"NIFTY": r}, now)
    c = _cells(h)
    pr, il = r["levels"]["premium"], r["levels"]["index"]
    assert f"₹{pr['entry']:,.2f}" in c[5] and "Δ" in c[5] and "sprd" in c[5]          # observed ask first
    for cell, key in ((c[6], "stop"), (c[7], "t1"), (c[8], "t2")):
        assert f"INDEX {il[key]:,.0f}" in cell and "≈ ₹" in cell                           # exact index level under it
    assert f"{r['levels']['rr_net']:.2f}" in c[9] and "gross" in c[9]
    assert h.count("INDEX ") == 3 and "≈" in "".join(_heads(h))                          # estimates marked in the header


def test_costs_caveat_appears_once_in_the_footer_not_on_every_row():
    r, now = _signal()
    h = scanner._index_scalp_table_html({"NIFTY": r, "SENSEX": copy.deepcopy(r)}, now)
    assert h.count("flat brokerage") == 1
    assert "completed 5-minute bars only" in h and "replay_index_scalp.py" in h and "Black-Scholes estimates" in h


def test_exit_by_shows_anchored_deadline_and_window_start_and_trend_when_rearmed():
    r, now = _signal()
    h = scanner._index_scalp_table_html({"NIFTY": r}, now)
    cell = _cells(h)[10]
    assert f"{r['time_stop']:%H:%M}" in cell and f"from {r['since']:%H:%M}" in cell
    assert (r["since"] > r["trend_since"]) == ("trend " in cell)
    later = scanner._index_scalp_table_html({"NIFTY": r}, now + timedelta(minutes=2))
    assert f"{r['time_stop']:%H:%M}" in _cells(later)[10]


def test_no_signal_row_shows_price_reason_votes_and_feed_notes():
    td = _day(0.0, 30, noise=10.0)
    s = _series(td)
    q = sc.evaluate_index("BANKNIFTY", s, None, lambda: (_chain(), "2026-12-24", 2), _after(td))
    h = scanner._index_scalp_table_html({"BANKNIFTY": q}, _after(td))
    assert "No signal" in h and "No agreement" in h and "futures feed unavailable" in h
    assert f"{q['direction_read']['close']:,.0f}" in h                       # CMP still shown without a signal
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


def test_cmp_comes_from_the_completed_bar_on_every_row():
    r, now = _signal()
    r["spot"] = 1.0                                   # must not be what the table shows
    c = _cells(scanner._index_scalp_table_html({"NIFTY": r}, now))
    assert c[1].startswith(f"{r['direction_read']['close']:,.0f}")


def test_no_signal_row_keeps_all_columns():
    td = _day(0.0, 30, noise=10.0)
    q = sc.evaluate_index("NIFTY", _series(td), None, lambda: (_chain(), "2026-12-24", 2), _after(td))
    h = scanner._index_scalp_table_html({"NIFTY": q}, _after(td))
    row = h.split("<tbody>")[1].split("</tr>")[0]
    assert len(_cells(row)) == 11 and "/4" in _cells(row)[4]


def test_pnl_cell_and_tooltip():
    r, now = _signal()
    sc.anchor_entry(r, _chain_for(_day(-4.0, 36)), now, {})
    h = scanner._index_scalp_table_html({"NIFTY": r}, now)
    assert "Greek-adjusted indicative estimate (IV held flat); not an executable premium target" in h
    assert f"{r['pnl_pct']:.2f}".lstrip("-") in _cells(h)[9] and f"seen {now:%H:%M}" in _cells(h)[5]
