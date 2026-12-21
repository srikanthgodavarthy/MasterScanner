"""[2026-12-14 code review] F1 strict expiry, F2 Black-Scholes solver price domain, F3 quote-unavailable
outcome, F4 clock-skew timestamps. Each class of finding has its reproduction pinned here."""
from __future__ import annotations

import itertools
import math
import random
from datetime import date, datetime, timedelta, timezone

import pytest

import utils.dore_options_engine as E
import utils.greeks_monitor as gm
from tests.test_dore_greeks import _quote
from utils.dore_options_engine import (
    CE, PE, GreeksQuote, _bs_price, _bs_required_move, _bs_required_move_ex, attribute_scenario, iv_sensitivity,
)

NOW = datetime(2026, 12, 14, 6, 30, tzinfo=timezone.utc)
GOOD = {"delta": 0.45, "gamma": 0.004, "theta": -3.2, "vega": 1.9, "iv": 24.0}


def _ago(s):
    return (NOW - timedelta(seconds=s)).isoformat()


# ══ F1: strict, fail-closed expiry ═══════════════════════════════════════════════
MALFORMED = [
    "2026-12-29garbage", "2026-12-299", "2026-12-29 and more", "2026-12-29T99:99:99", "2026-12-29T25:61:61Z",
    "2026-12-29\x00", "2026-12-29T", "2026-12-29,", "2026-02-30", "2026-13-01", "0000-00-00", "29-12-26",
    "12/29/2026", "05/06/2026", "29/12/2026", "2026/12/29", "2026-1-5", "29-1-2026", "2026-12-29T00:00:00+99:99",
    "2026-12-29T00:00:00+0530", "  ", "", "29 Dec", "Dec 29 2026", "29 Dec 2026", "2026-12-29\n2026-12-30",
    "29-Dec-2026x", "29--Dec--2026", "99Dec2026", "29Xyz2026", "2026-12-29T00:00:00Zjunk", "２０２６-１２-２９",
    "٢٠٢٦-١٢-٢٩", "2026-12-29T24:00:00", "2026-12-29T12:60", "20261232", "2026122", "202612299",
]


@pytest.mark.parametrize("bad", MALFORMED)
def test_malformed_expiry_is_rejected_everywhere(bad):
    assert gm.normalize_expiry(bad) is None
    assert gm.contract_key("TCS", "CE", 4000.0, bad) is None


VALID = {
    "2026-12-29": "2026-12-29", "  2026-12-29  ": "2026-12-29", "2026-12-29T00:00:00": "2026-12-29",
    "2026-12-29 15:30": "2026-12-29", "2026-12-29T15:30:45.123456+05:30": "2026-12-29",
    "2026-12-29T00:00:00Z": "2026-12-29", "2026-12-28T20:00:00Z": "2026-12-29",        # 20:00 UTC is 01:30 IST next day
    "29-12-2026": "2026-12-29", "29-Dec-2026": "2026-12-29", "29-dec-2026": "2026-12-29",
    "29Dec2026": "2026-12-29", "29DEC2026": "2026-12-29", "20261229": "2026-12-29", "2027-02-28": "2027-02-28",
}


@pytest.mark.parametrize("raw,want", list(VALID.items()))
def test_documented_formats_normalise_consistently(raw, want):
    assert gm.normalize_expiry(raw) == want


def test_objects_timezones_and_non_strings():
    import pandas as pd
    assert gm.normalize_expiry(date(2026, 12, 29)) == "2026-12-29"
    assert gm.normalize_expiry(datetime(2026, 12, 29, 15, 30)) == "2026-12-29"                       # naive: as written
    assert gm.normalize_expiry(datetime(2026, 12, 28, 20, 0, tzinfo=timezone.utc)) == "2026-12-29"   # aware: IST date
    assert gm.normalize_expiry(pd.Timestamp("2026-12-29")) == "2026-12-29"
    for junk in (pd.NaT, float("nan"), 20261229, 1.5, b"2026-12-29", ("2026-12-29",), ["2026-12-29"], {"a": 1}, True, False, None):
        assert gm.normalize_expiry(junk) is None, repr(junk)
    assert gm.contract_key("TCS", "CE", 4000.0, pd.NaT) is None


def test_mutating_a_valid_expiry_never_yields_a_date():
    """Append, prepend or insert non-digit junk into every documented form: always None, never a date.
    (Digits are excluded on purpose: appending '9' to '...15:30:0' is a different VALID timestamp.)"""
    junk = list("xX -:/.,;\x00\n\t+_") + ["garbage", "T"]      # no "Z": "...00:00Z" is itself a valid form
    for good in ("2026-12-29", "2026-12-29T15:30:00", "29-12-2026", "29-Dec-2026", "29Dec2026", "20261229"):
        for j in junk:
            for cand in (good + j, j + good, good[:4] + j + good[4:], good[:-1] + j):
                if cand.strip() == good:                    # only whitespace was added: trimmed by design
                    continue
                assert gm.normalize_expiry(cand) is None, (cand, gm.normalize_expiry(cand))


def test_random_junk_never_parses():
    rng = random.Random(7)
    alphabet = "0123456789-:/ TZ+.abcDecMar"
    hits = []
    for _ in range(20000):
        x = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 14)))
        r = gm.normalize_expiry(x)
        if r is not None:
            hits.append((x, r))
    # anything that did parse must be one of the documented shapes exactly
    import re
    shapes = [r"\d{4}-\d{2}-\d{2}", r"\d{2}-\d{2}-\d{4}", r"\d{2}-?[A-Za-z]{3}-?\d{4}", r"\d{8}",
              r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d{1,6})?)?(Z|[+-]\d{2}:\d{2})?"]
    assert all(any(re.fullmatch(p, x.strip()) for p in shapes) for x, _ in hits), hits[:5]


def _rec(sym, d, k, exp, **g):
    return {"symbol": sym, "direction": d, "primary": {"strike": k}, "expiry": exp, "live_greeks": dict(GOOD, **g),
            "current_premium": 41.0}


def _val(raw, dir_, premium):
    return E.validate_raw_greeks(raw, dir_, premium)


def _plan_row(exp="2026-12-29"):
    return {"symbol": "TCS", "direction": "CE", "strike": 4000.0, "expiry": exp, "last_premium": 40.0}


def test_matching_is_exact_and_conflicts_are_ambiguous_after_the_fix():
    recs = [_rec("TCS", "CE", 4000.0, "2026-12-29", delta=0.41), _rec("TCS", "CE", 4100.0, "2026-12-29", delta=0.33),
            _rec("TCS", "CE", 4000.0, "2027-01-27", delta=0.47), _rec("TCS", "PE", 4000.0, "2026-12-29", delta=-0.5)]
    idx = gm.index_live_records(recs)
    snap = _ago(20)
    rf = gm.refresh_status(_plan_row(), idx, snap, NOW, validator=_val)
    assert rf["outcome"] == gm.OK and rf["read"]["delta"] == 0.41
    assert gm.refresh_status(_plan_row("2026-12-29garbage"), idx, snap, NOW, validator=_val)["outcome"] == gm.NO_RECORD
    assert gm.refresh_status(_plan_row("2026-12-30"), idx, snap, NOW, validator=_val)["outcome"] == gm.NO_RECORD   # no nearest-date fallback
    near = dict(_plan_row(), strike=4001.0)
    assert gm.refresh_status(near, idx, snap, NOW, validator=_val)["outcome"] == gm.NO_RECORD                      # no nearest-strike fallback
    conflict = gm.index_live_records(recs + [_rec("TCS", "CE", 4000.0, "29-Dec-2026", delta=0.99)])
    assert gm.refresh_status(_plan_row(), conflict, snap, NOW, validator=_val)["outcome"] == gm.AMBIGUOUS


# ══ F2: solver never prices a non-positive stock ═════════════════════════════════
@pytest.fixture
def spy(monkeypatch):
    seen = []
    orig = E._bs_price
    monkeypatch.setattr(E, "_bs_price", lambda S, K, T, v, d: (seen.append(S), orig(S, K, T, v, d))[1])
    return seen


def test_reproduction_impossible_put_target_is_domain_limited_not_a_negative_stock_move(spy):
    S, K, vol = 40.0, 100.0, 1.0
    sig = S * vol * math.sqrt(25 / 365.0)
    r = _bs_required_move_ex(K * 1.2, K, S, PE, 5 / 365.0, vol, sig)              # target above the strike: impossible for a put
    assert r == {"status": "domain_limited", "move": None}
    assert _bs_required_move(K * 1.2, K, S, PE, 5 / 365.0, vol, sig) is None       # compat wrapper (was 60.0: stock at -20)
    assert min(spy) > 0.0


PUT_GRID = list(itertools.product((0.30, 0.60, 0.90, 1.00), (2, 7, 16, 30), (0.4, 1.0, 1.1, 1.5, 3.0), (60.0, 100.0, 130.0)))


@pytest.mark.parametrize("vol,hold,mult,K", PUT_GRID)
def test_put_solver_never_evaluates_a_non_positive_price_or_misreports(spy, vol, hold, mult, K):
    S = 100.0
    cal = max(hold + 5, hold * 1.2)
    P = _bs_price(S, K, cal / 365.0, vol, PE)
    sig = S * vol * math.sqrt(hold / 365.0)
    yrs = (cal - hold) / 365.0
    spy.clear()
    r = _bs_required_move_ex(P * mult, K, S, PE, yrs, vol, sig)
    assert spy == [] or min(spy) > 0.0
    assert r["status"] in {"ok", "already", "unreachable", "domain_limited", "unevaluable"}
    if r["status"] == "ok":
        x = r["move"]
        assert 0.0 < x < S and S - x >= S * E.BS_MIN_PRICE_FRAC - 1e-9               # a real, positive stock price
        assert _bs_price(S - x, K, yrs, vol, PE) == pytest.approx(P * mult, rel=1e-6, abs=1e-9)
    if r["status"] in ("unreachable", "domain_limited"):
        assert r["move"] is None
        assert _bs_price(S * (1 - E.BS_MIN_PRICE_FRAC), K, yrs, vol, PE) < P * mult or r["status"] == "unreachable"


@pytest.mark.parametrize("K,vol,hold,mult", [(80.0, 0.3, 2, 1.5), (120.0, 0.3, 2, 1.5), (100.0, 0.9, 20, 2.0), (140.0, 0.6, 10, 3.0)])
def test_call_solver_deep_itm_otm_high_iv_long_hold(spy, K, vol, hold, mult):
    S, cal = 100.0, hold + 8
    P = _bs_price(S, K, cal / 365.0, vol, CE)
    sig = S * vol * math.sqrt(hold / 365.0)
    r = _bs_required_move_ex(P * mult, K, S, CE, (cal - hold) / 365.0, vol, sig)
    assert min(spy) > 0.0 and r["status"] in {"ok", "unreachable"}
    if r["status"] == "ok":
        assert _bs_price(S + r["move"], K, (cal - hold) / 365.0, vol, CE) == pytest.approx(P * mult, rel=1e-6)


def test_solver_statuses_already_and_unreachable_and_convergence():
    S, K, vol, yrs = 100.0, 102.0, 0.30, 12 / 365.0
    sig = S * vol * math.sqrt(2 / 365.0)
    assert _bs_required_move_ex(0.0001, K, S, CE, yrs, vol, sig) == {"status": "already", "move": 0.0}
    assert _bs_required_move_ex(1e6, K, S, CE, yrs, vol, sig)["status"] == "unreachable"
    moves = [_bs_required_move_ex(_bs_price(S, K, yrs, vol, CE) * m, K, S, CE, yrs, vol, sig)["move"] for m in (1.2, 1.5, 2.0, 3.0)]
    assert all(m is not None for m in moves) and moves == sorted(moves)            # monotone in the target


@pytest.mark.parametrize("kw", [dict(spot=0.0), dict(spot=-5.0), dict(spot=float("nan")), dict(strike=0.0), dict(target=0.0),
                                dict(target=-1.0), dict(target=float("inf")), dict(vol=0.0), dict(vol=-0.2), dict(years=-0.1),
                                dict(sigma=0.0), dict(sigma=float("nan")), dict(dir_="XX"), dict(spot=True), dict(target="5")])
def test_unevaluable_inputs_return_an_explicit_status_not_an_exception(spy, kw):
    a = dict(target=5.0, strike=100.0, spot=100.0, dir_=PE, years=0.03, vol=0.3, sigma=2.0) | kw
    r = _bs_required_move_ex(a["target"], a["strike"], a["spot"], a["dir_"], a["years"], a["vol"], a["sigma"])
    assert r["status"] == "unevaluable" and r["move"] is None and r["reason"]
    assert spy == []                                                                 # nothing was priced
    assert _bs_required_move(a["target"], a["strike"], a["spot"], a["dir_"], a["years"], a["vol"], a["sigma"]) is None


def test_iv_table_for_a_high_iv_long_hold_put_is_safe_and_flags_unreliable(spy):
    S, K, vol, hold, cal = 100.0, 100.0, 0.9, 14.0, 30.0
    P = _bs_price(S, K, cal / 365.0, vol, PE)
    g = GreeksQuote(-0.45, 0.01, -0.6, 0.12, vol * 100)
    rows = iv_sensitivity(P, g, strike=K, spot=S, dir_=PE, hold_days=hold, theta_days=hold,
                          sigma_hold=S * vol * math.sqrt(hold / 365.0), move_sigma=1.0, t1=P * 1.5, t2=K * 1.3, cal_days=cal)
    assert min(spy) > 0.0                                                            # no price <= 0 anywhere in the table
    assert len(rows) == 5
    for r in rows:
        assert r["reach_bs_status"] in {"ok", "unreachable", "domain_limited", "unevaluable"}
        assert r["t2_bs_status"] in {"domain_limited", "unreachable"}                # target above the strike
        assert r["t2_sigma_req_bs"] is None and r["vega_reliability"] == "unreliable"
        assert r["reach_div_sigma"] in (None, float("inf")) or r["reach_div_sigma"] >= 0


def test_attribution_outside_the_price_domain_is_flagged_not_priced():
    g = GreeksQuote(-0.5, 0.01, -1.0, 0.3, 80.0)
    a = attribute_scenario(5.0, g, spot_move=-120.0, days=2.0, iv_shift_pts=0.0, strike=100.0, spot=100.0, dir_=PE,
                           vol_pct=80.0, years_after_hold=0.05)
    assert a["price_domain_ok"] is False and a["bs_reprice"] is None and a["reliable"] is False
    c = a["contributions"]
    assert c["delta"] + c["gamma"] + c["theta"] + c["vega"] == pytest.approx(a["pre_floor_change"], abs=1e-12)
    assert a["taylor_premium"] >= 0.0
    ok = attribute_scenario(5.0, g, spot_move=-3.0, days=2.0, strike=100.0, spot=100.0, dir_=PE, vol_pct=80.0, years_after_hold=0.05)
    assert ok["price_domain_ok"] is True and ok["bs_reprice"] is not None


# ══ F3: "no quote obtained" is not "no Greeks supplied" ═══════════════════════════
def _norec(premium_key=True, premium=None):
    r = {"symbol": "TCS", "direction": "CE", "primary": {"strike": 4000.0}, "expiry": "2026-12-29", "live_greeks": None}
    if premium_key:
        r["current_premium"] = premium
    return r


def test_failed_quote_is_distinguished_from_a_chain_without_greeks():
    snap = _ago(20)
    run = lambda rec: gm.refresh_status(_plan_row(), gm.index_live_records([rec]), snap, NOW, validator=_val)
    q = run(_norec(True, None))
    assert q["outcome"] == gm.QUOTE_UNAVAILABLE and "Upstox request budget" in q["detail"]
    g = run(_norec(True, 41.5))
    assert g["outcome"] == gm.NO_GREEKS and "carried no Greeks" in g["detail"]
    legacy = run(_norec(False))
    assert legacy["outcome"] == gm.NO_GREEKS and "quote status not recorded" in legacy["detail"]
    empty = run(dict(_norec(True, 41.5), live_greeks={"delta": None, "gamma": None, "theta": None, "vega": None, "iv": None}))
    assert empty["outcome"] == gm.NO_GREEKS
    assert run(dict(_norec(True, float("nan"))))["outcome"] == gm.QUOTE_UNAVAILABLE


def test_greeks_present_are_validated_whatever_the_premium_field_says():
    rec = dict(_norec(True, None), live_greeks=dict(GOOD))
    rf = gm.refresh_status(_plan_row(), gm.index_live_records([rec]), _ago(20), NOW, validator=_val)
    assert rf["outcome"] == gm.OK and rf["read"]["delta"] == 0.45


def test_the_view_words_each_outcome_differently_and_keeps_last_good_values():
    row = dict(_plan_row(), live_delta=0.4, live_gamma=0.004, live_theta=-3.0, live_vega=1.8, live_greeks_at=_ago(30))
    snap = _ago(20)
    words = {}
    for lab, rec in (("quote", _norec(True, None)), ("nogreeks", _norec(True, 41.5))):
        rf = gm.refresh_status(row, gm.index_live_records([rec]), snap, NOW, validator=_val)
        v = gm.position_view(row, NOW, refresh=rf)
        words[lab] = " ".join(v["warnings"])
        assert v["live"]["delta"] == 0.4 and v["freshness"]["status"] == gm.FRESH
    assert "no option quote was obtained" in words["quote"] and "Upstox request budget" in words["quote"]
    assert "carried no Greeks" in words["nogreeks"] and "quote" not in words["nogreeks"].lower().replace("quote status", "")


# ══ F4: clock skew is not freshness ══════════════════════════════════════════════
def test_a_timestamp_from_the_future_is_invalid_not_fresh():
    for ahead in (61, 600, 5.5 * 3600, 86400):
        fr = gm.freshness((NOW + timedelta(seconds=ahead)).isoformat(), NOW)
        assert fr["status"] == gm.INVALID and fr["age_s"] is None and fr["skew_s"] == pytest.approx(ahead)
        assert "future" in fr["reason"] and "clock skew" in fr["reason"]
    for ahead in (0, 1, 30, 59.9):                                    # within tolerance: it is simply "now"
        assert gm.freshness((NOW + timedelta(seconds=ahead)).isoformat(), NOW)["status"] == gm.FRESH


def test_naive_ist_stamp_written_as_utc_is_caught():
    naive_ist = (NOW + timedelta(hours=5, minutes=30) - timedelta(seconds=30)).replace(tzinfo=None).isoformat()
    assert gm.freshness(naive_ist, NOW)["status"] == gm.INVALID
    assert gm.freshness(_ago(30), NOW)["status"] == gm.FRESH
    assert gm.freshness(_ago(301), NOW)["status"] == gm.STALE                    # genuine old data is unaffected


def test_skewed_stamps_surface_in_the_view_and_the_snapshot_status():
    row = dict(_plan_row(), live_delta=0.4, live_gamma=0.004, live_theta=-3.0, live_vega=1.8,
               live_greeks_at=(NOW + timedelta(hours=5, minutes=30)).isoformat())
    v = gm.position_view(row, NOW)
    assert v["freshness"]["status"] == gm.INVALID and v["live_label"] == "Live (invalid)"
    assert any("cannot be trusted" in w and "future" in w for w in v["warnings"])
    assert v["live"]["delta"] == 0.4                                              # the values themselves are kept
    future_snap = (NOW + timedelta(hours=5, minutes=30)).isoformat()
    rf = gm.refresh_status(_plan_row(), gm.index_live_records([_rec("TCS", "CE", 4000.0, "2026-12-29")]), future_snap, NOW, validator=_val)
    assert rf["outcome"] == gm.CACHE_MISSING and "future" in rf["detail"] and rf["attempt_age_s"] is None
