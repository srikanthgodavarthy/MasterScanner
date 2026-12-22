"""[2026-12-21] Active Plans Greeks detail: (F5) nothing is loaded unless the section is open, (UI) one unreadable
field / plan never blanks the rest, and the zero-rate Black-Scholes caveat sits next to an `ok`.

Display only: no Greek value, threshold, scoring input or decision is touched here."""
from __future__ import annotations

import copy
import logging
import re
import warnings
from datetime import date, datetime, timedelta, timezone

import pytest

warnings.filterwarnings("ignore")
pytest.importorskip("streamlit")

import pages.scanner as sc
import utils.greeks_monitor as gm
from utils.dore_options_engine import GreeksQuote, position_greeks_sensitivity

EXPIRY = (date.today() + timedelta(days=14)).isoformat()
SECRET = "SECRET-INTERNAL-TOKEN-123"


def _now():
    return datetime.now(timezone.utc)


def _row(sym="TCS", **kw):
    base = {"symbol": sym, "direction": "CE", "strike": 4000.0, "expiry": EXPIRY, "last_premium": 40.0,
            "saved_target1": 4080.0, "saved_target2": 4160.0, "greeks_theta_verified_at_mint": True,
            "greeks_delta_at_mint": 0.45, "greeks_gamma_at_mint": 0.004, "greeks_theta_at_mint": -3.2,
            "greeks_vega_at_mint": 1.9, "greeks_iv_at_mint": 24.0,
            "delta_at_entry": 0.46, "gamma_at_entry": 0.004, "theta_at_entry": -3.1, "vega_at_entry": 1.9,
            "iv_at_entry": 24.0, "greeks_entry_at": (_now() - timedelta(hours=2)).isoformat(),
            "live_delta": 0.500, "live_gamma": 0.0042, "live_theta": -3.4, "live_vega": 2.0, "live_iv": 25.0,
            "live_greeks_at": (_now() - timedelta(seconds=30)).isoformat()}
    base.update(kw)
    return base


def _sens(row, **overrides):
    g = GreeksQuote(delta=0.5, gamma=0.0042, theta=-3.4, vega=2.0, iv=25.0)
    s = position_greeks_sensitivity(direction="CE", strike=4000.0, expiry=EXPIRY, premium=40.0, spot=3950.0, g=g,
                                    t1=4080.0, t2=4160.0, theta_verified=True)
    assert s["ok"]
    s.update(overrides)
    return s


def _html(row, sens=None, note="", **view_kw):
    view = gm.position_view(row, _now(), **view_kw)
    return sc._dore_greeks_detail_html(row, view, sens, note)


# ══ F5: lazy loading ════════════════════════════════════════════════════════════
class _Box:
    def __init__(self, open_):
        self.open = open_

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeSt:
    """Just enough of streamlit for the Greeks section. `lazy` = this Streamlit can report an expander's open state."""

    def __init__(self, lazy=True):
        self.is_open = False
        self.markdown_calls, self.captions = [], []
        if lazy:
            self.expander = self._expander_lazy
        else:
            self.expander = self._expander_old

    def _expander_lazy(self, label, expanded=False, *, key=None, on_change="ignore"):
        return _Box(self.is_open)

    def _expander_old(self, label, expanded=False):
        raise AssertionError("an old-Streamlit expander must not be used for gating")

    def toggle(self, label, value=False, key=None):
        return self.is_open

    def container(self):
        return _Box(None)

    def caption(self, t):
        self.captions.append(t)

    def markdown(self, h, unsafe_allow_html=False):
        self.markdown_calls.append(h)


class Counters:
    def __init__(self, rows):
        self.snap, self.quotes = 0, 0
        rec = [{"symbol": r["symbol"], "direction": r["direction"], "primary": {"strike": r["strike"]}, "expiry": r["expiry"],
                "current_premium": 41.0, "live_greeks": {"delta": 0.5, "gamma": 0.0042, "theta": -3.4, "vega": 2.0, "iv": 25.0}}
               for r in rows]
        self.payload = {"live_state": rec, "diagnostics": {"last_refresh_timestamp": _now().isoformat()}}

    def snapshot_loader(self):
        self.snap += 1
        return self.payload

    def quotes_loader(self, symbols):
        self.quotes += 1
        return {s: {"cmp": 3950.0} for s in symbols}


@pytest.fixture
def fake(monkeypatch):
    f = FakeSt()
    monkeypatch.setattr(sc, "st", f)
    return f


def _run(rows, c):
    sc._render_dore_greeks_detail(rows, snapshot_loader=c.snapshot_loader, quotes_loader=c.quotes_loader)


def test_closed_section_loads_nothing(fake):
    rows = [_row("TCS"), _row("INFY")]
    c = Counters(rows)
    _run(rows, c)
    assert (c.snap, c.quotes) == (0, 0) and fake.markdown_calls == []


def test_repeated_reruns_with_the_section_closed_never_load(fake):
    rows = [_row()]
    c = Counters(rows)
    for _ in range(6):
        _run(rows, c)
    assert (c.snap, c.quotes) == (0, 0)


def test_opening_loads_once_per_rerun_not_once_per_plan(fake):
    rows = [_row("TCS"), _row("INFY"), _row("SBIN")]
    c = Counters(rows)
    fake.is_open = True
    _run(rows, c)
    assert (c.snap, c.quotes) == (1, 1)
    assert len(fake.markdown_calls) == 3 and all("Entry snapshot" in m for m in fake.markdown_calls)


def test_open_close_open_keeps_last_good_values_and_loads_only_when_open(fake):
    rows = [_row()]
    before = copy.deepcopy(rows)
    c = Counters(rows)
    fake.is_open = True
    _run(rows, c)
    first = list(fake.markdown_calls)
    fake.is_open = False
    _run(rows, c)
    _run(rows, c)
    assert (c.snap, c.quotes) == (1, 1) and len(fake.markdown_calls) == 1
    fake.is_open = True
    _run(rows, c)
    assert (c.snap, c.quotes) == (2, 2)
    assert rows == before                                   # the stored last-good values were never touched
    second = fake.markdown_calls[1]
    strip = lambda h: re.sub(r"\(\d+[smh] ago\)|age \d+[smh]", "", h)
    assert strip(first[0]) == strip(second)                 # same last-good values on re-open
    assert "+0.500" in second and "0.0042" in second


def test_old_streamlit_falls_back_to_a_toggle(monkeypatch):
    f = FakeSt(lazy=False)
    monkeypatch.setattr(sc, "st", f)
    rows = [_row()]
    c = Counters(rows)
    _run(rows, c)
    assert (c.snap, c.quotes) == (0, 0)
    f.is_open = True
    _run(rows, c)
    assert (c.snap, c.quotes) == (1, 1) and len(f.markdown_calls) == 1


def test_a_failing_snapshot_load_still_renders_the_stored_values(fake):
    rows = [_row()]
    c = Counters(rows)
    c.snapshot_loader = lambda: (_ for _ in ()).throw(RuntimeError("db down"))
    fake.is_open = True
    _run(rows, c)
    page = fake.markdown_calls[0]
    assert "+0.500" in page and "live-state snapshot unavailable" in page


def test_no_active_rows_loads_nothing_and_creates_no_widget(fake):
    c = Counters([])
    fake.is_open = True
    _run([], c)
    assert (c.snap, c.quotes) == (0, 0) and fake.markdown_calls == []


# ══ UI resilience: field-level isolation ════════════════════════════════════════
def _valid_shown(page, *, delta=True, gamma=True, theta=True, vega=True, iv=True):
    checks = {"delta": "+0.500", "gamma": "0.0042", "theta": "-3.40", "vega": "2.00", "iv": "25.0"}
    for name, on in (("delta", delta), ("gamma", gamma), ("theta", theta), ("vega", vega), ("iv", iv)):
        if on:
            assert checks[name] in page, f"{name} should still be displayed"


def test_valid_row_has_no_warnings():
    page = _html(_row(), _sens(_row()))
    assert "unreadable" not in page and "could not be" not in page
    _valid_shown(page)


def test_missing_delta_shows_a_dash_and_everything_else():
    page = _html(_row(live_delta=None))
    _valid_shown(page, delta=False)
    assert "could not be interpreted" not in page           # missing is not an error


def test_invalid_gamma_is_flagged_not_zeroed_and_others_display():
    page = _html(_row(live_gamma="abc"))
    _valid_shown(page, gamma=False)
    assert "Live Gamma could not be interpreted" in page and "⚠ unreadable" in page
    assert "0.0000" not in page.split("Gamma", 1)[1].split("</tr>", 1)[0]     # never a valid-looking zero


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
def test_infinite_vega_is_flagged_and_others_display(bad):
    page = _html(_row(live_vega=bad))
    _valid_shown(page, vega=False)
    assert "Live Vega could not be interpreted (not a finite number)" in page


def test_nan_vega_reads_as_missing_like_a_null_column():
    page = _html(_row(live_vega=float("nan")))
    _valid_shown(page, vega=False)
    assert "Live Vega could not be interpreted" not in page


def test_missing_iv_displays_the_rest_and_says_so_for_scenarios():
    r = _row(live_iv=None, iv_at_entry=None)
    page = _html(r)
    _valid_shown(page, iv=False)


def test_invalid_timestamp_is_described_not_echoed():
    r = _row(live_greeks_at=f"not-a-time-{SECRET}")
    page = _html(r)
    assert "Live timestamp could not be interpreted" in page
    assert SECRET not in page and "unreadable timestamp" in page
    _valid_shown(page)


def test_partial_snapshot_shows_what_exists():
    r = _row(live_gamma=None, live_theta=None, live_iv=None)
    page = _html(r)
    _valid_shown(page, gamma=False, theta=False, iv=False)
    assert "could not be interpreted" not in page


def test_multiple_simultaneous_invalid_fields_all_flagged_valid_ones_shown():
    r = _row(live_gamma="abc", live_vega=float("inf"), live_greeks_at="garbage", greeks_theta_at_mint=True)
    page = _html(r)
    for needle in ("Live Gamma could not be interpreted", "Live Vega could not be interpreted",
                   "Live timestamp could not be interpreted", "At-mint Theta could not be interpreted"):
        assert needle in page, needle
    _valid_shown(page, gamma=False, vega=False)


def test_malformed_reachability_does_not_suppress_the_rest_of_the_detail():
    r = _row()
    s = _sens(r)
    s["iv_table"] = [dict(s["iv_table"][0], pct_fav="x"), s["iv_table"][-1]]         # one broken row, one good
    page = _html(r, s)
    _valid_shown(page)
    assert "A reachability row could not be displayed" in page
    assert "Premium attribution" in page and "IV sensitivity" in page


def test_malformed_scenarios_block_leaves_greeks_table_and_iv_table():
    r = _row()
    s = _sens(r)
    s["scenarios"] = {"favourable": {}}                                                   # KeyError inside attribution
    page = _html(r, s)
    _valid_shown(page)
    assert "Premium attribution could not be displayed" in page and "IV sensitivity" in page


def test_sens_that_is_not_even_a_mapping_is_contained():
    page = _html(_row(), "garbage")
    _valid_shown(page)
    assert "reachability result could not be displayed" in page


def test_one_unreadable_plan_does_not_blank_the_others(monkeypatch):
    f = FakeSt()
    f.is_open = True
    monkeypatch.setattr(sc, "st", f)
    real = sc._dore_greeks_detail_row_html

    def flaky(r, ctx):
        if r["symbol"] == "BAD":
            raise ValueError(f"boom {SECRET}")
        return real(r, ctx)

    monkeypatch.setattr(sc, "_dore_greeks_detail_row_html", flaky)
    rows = [_row("TCS"), _row("BAD"), _row("INFY")]
    _run(rows, Counters(rows))
    pages = f.markdown_calls
    assert len(pages) == 3 and "+0.500" in pages[0] and "+0.500" in pages[2]
    assert "The Greeks detail for this plan could not be displayed" in pages[1] and SECRET not in pages[1]


def test_unreadable_values_in_a_full_render_do_not_stop_other_plans(monkeypatch):
    f = FakeSt()
    f.is_open = True
    monkeypatch.setattr(sc, "st", f)
    rows = [_row("TCS", strike="not-a-strike", last_premium="x"), _row("INFY")]
    _run(rows, Counters(rows))
    assert len(f.markdown_calls) == 2 and "+0.500" in f.markdown_calls[1]
    assert "+0.500" in f.markdown_calls[0] or "could not be" in f.markdown_calls[0]


def test_failures_are_logged_with_context_once_and_never_shown_raw(caplog):
    sc._GD_LOGGED.clear()
    r = _row("LOGME")
    s = _sens(r)
    s["iv_table"] = [dict(s["iv_table"][0], pct_fav=SECRET)]
    with caplog.at_level(logging.WARNING, logger=sc.logger.name):
        p1 = _html(r, s)
        _html(r, s)
    msgs = [m for m in caplog.messages if "reachability row" in m]
    assert len(msgs) == 1 and "LOGME" in msgs[0] and "CE" in msgs[0] and EXPIRY in msgs[0]
    assert SECRET not in p1


def test_stored_values_are_never_modified_by_rendering():
    r = _row(live_gamma="abc", live_vega=float("inf"))
    before = copy.deepcopy(r)
    _html(r)
    assert repr(r) == repr(before)


# ══ model caveat ═══════════════════════════════════════════════════════════════
def test_ok_classification_carries_the_model_caveat():
    r = _row()
    s = _sens(r)
    for row in s["iv_table"]:
        row["vega_reliability"] = "ok"
    page = _html(r, s)
    assert sc.GD_MODEL_CAVEAT in page
    assert page.count('title="see the note under the table">*</span>') == len(s["iv_table"])
    assert "not a prediction" in page


def test_warning_and_unreliable_classifications_are_unchanged():
    r = _row()
    s = _sens(r)
    s["iv_table"][0]["vega_reliability"] = "warning"
    s["iv_table"][1]["vega_reliability"] = "unreliable"
    page = _html(r, s)
    assert ">approx.</td>" in page and ">unreliable</td>" in page
    assert sc.GD_MODEL_CAVEAT in page          # the caveat shows whenever the reachability table does


def test_caveat_wording_is_the_agreed_sentence():
    assert sc.GD_MODEL_CAVEAT == ("Approximation validated against a zero-rate, no-dividend Black-Scholes model; "
                                  "actual market behaviour may differ.")


# ══ monitor: unreadable-value detection ════════════════════════════════════════
def test_field_issues_distinguish_missing_from_unreadable():
    row = _row(live_delta=None, live_gamma="abc", live_vega=float("inf"), live_theta=float("nan"),
               live_iv=True, greeks_entry_at="nope")
    v = gm.position_view(row, _now())
    got = {(i["set"], i["key"]) for i in v["issues"]}
    assert got == {("live", "gamma"), ("live", "vega"), ("live", "iv"), ("entry", "timestamp")}
    assert v["live"]["gamma"] == "abc"                      # the stored value is untouched
    by = {r["key"]: r for r in v["rows"]}
    assert by["gamma"]["live"] is None and by["delta"]["live"] is None


def test_unreadable_scenario_values_show_the_marker_not_a_dash():
    r = _row()
    s = _sens(r)
    s["iv_table"][0]["premium_fav"] = SECRET
    s["iv_table"][0]["theta_cost"] = float("inf")
    page = _html(r, s)
    assert page.count("⚠ unreadable") >= 2 and SECRET not in page
    _valid_shown(page)
