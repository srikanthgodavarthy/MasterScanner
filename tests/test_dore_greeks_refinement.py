"""[2026-12-14] Refinement round: live-refresh observability, contract matching, IV reachability validation,
validation edge cases. Companion to test_dore_greeks_enhancement.py."""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import pytest

import utils.greeks_monitor as gm
from tests.test_dore_greeks import _quote
from utils.dore_options_engine import (
    CE, PE, GreeksQuote, _bs_price, _bs_required_move, iv_sensitivity, validate_raw_greeks, vega_reliability,
)
from utils.dore_options_persistence import DoreOptionsPlan, DoreOptionsPlanStatus as S, _apply_live_greeks

NOW = datetime(2026, 12, 14, 6, 30, tzinfo=timezone.utc)
INF = float("inf")
GOOD = {"delta": 0.45, "gamma": 0.004, "theta": -3.2, "vega": 1.9, "iv": 24.0}


def _ago(s):
    return (NOW - timedelta(seconds=s)).isoformat()


def _val(raw, dir_, premium):
    return validate_raw_greeks(raw, dir_, premium)


# ══ 1. live refresh observability ═══════════════════════════════════════════════
def _rec(sym, d, k, exp, **g):
    return {"symbol": sym, "direction": d, "primary": {"strike": k}, "expiry": exp,
            "live_greeks": dict(GOOD, **g) if g is not None else None}


def _plan_row(sym="TCS", d="CE", k=4000.0, exp="2026-12-29", **kw):
    return {"symbol": sym, "direction": d, "strike": k, "expiry": exp, "last_premium": 40.0, **kw}


def _status(row, recs, snap_age=30, **kw):
    return gm.refresh_status(row, gm.index_live_records(recs), _ago(snap_age), NOW, validator=_val, **kw)


def test_attempt_and_success_are_reported_separately_and_the_last_good_read_survives():
    row = _plan_row(live_delta=0.40, live_gamma=0.004, live_theta=-3.0, live_vega=1.8, live_iv=23.0,
                    live_greeks_at=_ago(1200), delta_at_entry=0.50, gamma_at_entry=0.004, theta_at_entry=-3.0,
                    vega_at_entry=1.8, iv_at_entry=23.0)
    rf = _status(row, [_rec("TCS", "CE", 4000.0, "2026-12-29", gamma=INF)], snap_age=20)
    assert rf["outcome"] == gm.REJECTED and rf["reasons"] == ["nonfinite_gamma"]
    assert rf["attempted_at"] == _ago(20) and rf["last_success_at"] == _ago(1200)
    v = gm.position_view(row, NOW, refresh=rf)
    assert v["live"]["delta"] == 0.40 and v["live"]["iv"] == 23.0                       # last good kept
    assert v["freshness"]["status"] == gm.STALE and v["live_label"] == "Last good read (20m ago)"
    assert any(w.startswith("Latest refresh REJECTED") and "Gamma was NaN or infinite" in w for w in v["warnings"])
    assert any("not current" in w for w in v["warnings"])
    assert v["interpretation"][0].startswith("As of the last good read (20m ago)")


def test_only_a_fresh_read_is_called_live():
    mk = lambda age: gm.position_view(_plan_row(live_delta=0.4, live_gamma=0.01, live_theta=-1.0, live_vega=1.0,
                                                 live_greeks_at=_ago(age)), NOW)["live_label"]
    assert mk(30) == "Live"
    assert mk(200) == "Live (3m old)"
    assert mk(900) == "Last good read (15m ago)"
    assert gm.position_view(_plan_row(), NOW)["live_label"] == "Live (none)"


def test_cache_has_no_record_for_the_contract():
    row = _plan_row()
    rf = _status(row, [_rec("TCS", "CE", 4100.0, "2026-12-29"), _rec("INFY", "CE", 4000.0, "2026-12-29")])
    assert rf["outcome"] == gm.NO_RECORD and "read" not in rf                     # nearest strike is NOT used
    assert _status(row, [])["outcome"] == gm.NO_RECORD
    v = gm.position_view(dict(row, live_greeks_at=_ago(30), live_delta=0.4, live_gamma=0.01, live_theta=-1.0,
                              live_vega=1.0), NOW, refresh=rf)
    assert v["live"]["delta"] == 0.4 and any("no live-state record for this contract" in w for w in v["warnings"])


def test_stale_or_missing_cache_makes_no_claim_about_the_latest_attempt():
    row = _plan_row()
    rf = _status(row, [_rec("TCS", "CE", 4000.0, "2026-12-29", gamma=INF)], snap_age=900)
    assert rf["outcome"] == gm.CACHE_STALE and rf["reasons"] == [] and "read" not in rf
    assert gm.refresh_status(row, None, None, NOW, validator=_val)["outcome"] == gm.CACHE_MISSING
    assert gm.refresh_status(row, gm.index_live_records([]), "garbage", NOW, validator=_val)["outcome"] == gm.CACHE_MISSING


def test_chain_without_greeks_and_ok_with_warnings():
    row = _plan_row()
    assert _status(row, [{"symbol": "TCS", "direction": "CE", "primary": {"strike": 4000.0},
                          "expiry": "2026-12-29", "live_greeks": None}])["outcome"] == gm.NO_GREEKS
    ok = _status(row, [_rec("TCS", "CE", 4000.0, "2026-12-29")])
    assert ok["outcome"] == gm.OK and ok["read"]["delta"] == 0.45
    warn = _status(row, [{**_rec("TCS", "CE", 4000.0, "2026-12-29"), "live_greeks": {k: v for k, v in GOOD.items() if k != "iv"}}])
    assert warn["outcome"] == gm.OK_WARN and warn["warnings"] == ["iv_missing"]


# ══ 3. active-plan matching ═════════════════════════════════════════════════════
def _book():
    return [
        _rec("TCS", "CE", 4000.0, "2026-12-29", delta=0.41),
        _rec("TCS", "CE", 4100.0, "2026-12-29", delta=0.33),
        _rec("TCS", "PE", 4000.0, "2026-12-29", delta=-0.55),
        _rec("TCS", "CE", 4000.0, "2027-01-27", delta=0.47),      # same strike, later expiry
        _rec("INFY", "CE", 4000.0, "2026-12-29", delta=0.29),
    ]


@pytest.mark.parametrize("sym,d,k,exp,want", [
    ("TCS", "CE", 4000.0, "2026-12-29", 0.41), ("TCS", "CE", 4100.0, "2026-12-29", 0.33),
    ("TCS", "PE", 4000.0, "2026-12-29", -0.55), ("TCS", "CE", 4000.0, "2027-01-27", 0.47),
    ("INFY", "CE", 4000.0, "2026-12-29", 0.29),
])
def test_each_plan_gets_exactly_its_own_contract_even_with_look_alikes(sym, d, k, exp, want):
    rf = _status(_plan_row(sym, d, k, exp), _book())
    assert rf["outcome"] == gm.OK and rf["read"]["delta"] == want


@pytest.mark.parametrize("plan_expiry", ["2026-12-29", "29-12-2026", "29/12/2026", "29-Dec-2026", "29Dec2026",
                                          "20261229", "2026-12-29T00:00:00", "2026-12-29 00:00:00+05:30",
                                          date(2026, 12, 29), datetime(2026, 12, 29, 15, 30)])
def test_expiry_formatting_differences_still_match_the_same_contract(plan_expiry):
    assert _status(_plan_row(exp=plan_expiry), _book())["read"]["delta"] == 0.41


def test_record_side_format_differences_match_too():
    recs = [_rec("TCS", "CE", 4000.0, "29-Dec-2026", delta=0.41), _rec("tcs", "ce", "4000", date(2027, 1, 27), delta=0.47)]
    assert _status(_plan_row(), recs)["read"]["delta"] == 0.41
    assert _status(_plan_row(exp="2027-01-27"), recs)["read"]["delta"] == 0.47


@pytest.mark.parametrize("bad", [dict(exp=None), dict(exp=""), dict(exp="not a date"), dict(exp="12/29/2026"),
                                 dict(k=None), dict(k=0), dict(k=float("nan")), dict(d="XX"), dict(sym=" ")])
def test_unreadable_identity_never_matches_anything(bad):
    kw = dict(sym="TCS", d="CE", k=4000.0, exp="2026-12-29") | bad
    assert gm.contract_key(kw["sym"], kw["d"], kw["k"], kw["exp"]) is None
    assert _status(_plan_row(kw["sym"], kw["d"], kw["k"], kw["exp"]), _book())["outcome"] == gm.NO_RECORD


def test_unreadable_records_are_not_indexed_and_conflicting_duplicates_are_ambiguous():
    junk = [{"symbol": "TCS", "direction": "CE", "expiry": "??", "primary": {"strike": 4000.0}, "live_greeks": GOOD},
            {"direction": "CE"}, "not a dict", None]
    idx = gm.index_live_records(junk + [_rec("TCS", "CE", 4000.0, "2026-12-29", delta=0.41)])
    assert idx["unkeyed"] == 2 and len(idx["by_key"]) == 1
    same = gm.index_live_records([_rec("TCS", "CE", 4000.0, "2026-12-29"), _rec("TCS", "CE", 4000.0, "29-12-2026")])
    assert len(same["by_key"]) == 1 and not same["ambiguous"]
    conflict = [_rec("TCS", "CE", 4000.0, "2026-12-29", delta=0.41), _rec("TCS", "CE", 4000.0, "2026-12-29", delta=0.52)]
    rf = _status(_plan_row(), conflict)
    assert rf["outcome"] == gm.AMBIGUOUS and "read" not in rf
    carried_gap = [dict(_rec("TCS", "CE", 4000.0, "2026-12-29"), live_greeks=None), _rec("TCS", "CE", 4000.0, "2026-12-29", delta=0.41)]
    assert _status(_plan_row(), carried_gap)["read"]["delta"] == 0.41        # the row that has Greeks wins


# ══ 4. validation edge cases ═══════════════════════════════════════════════════
@pytest.mark.parametrize("field", ["delta", "gamma", "theta", "vega", "iv"])
def test_boolean_greeks_are_rejected_and_numeric_strings_are_not_coerced(field):
    assert _val(dict(GOOD, **{field: True}), CE, 40.0)["errors"] == [f"invalid_{field}"]
    assert _val(dict(GOOD, **{field: False}), CE, 40.0)["errors"] == [f"invalid_{field}"]
    assert _val(dict(GOOD, **{field: "0.4"}), CE, 40.0)["errors"] == [f"invalid_{field}"]
    assert _val(dict(GOOD, **{field: INF}), CE, 40.0)["errors"] == [f"nonfinite_{field}"]
    assert _val(dict(GOOD, **{field: -INF}), CE, 40.0)["errors"] == [f"nonfinite_{field}"]
    assert _val(dict(GOOD, **{field: float("nan")}), CE, 40.0)["errors"] == [f"nonfinite_{field}"]


def test_extremely_large_finite_gamma_and_vega_are_errors_not_data():
    assert "gamma_implausible" in _val(dict(GOOD, gamma=1e12), CE, 40.0)["errors"]                   # no spot: absolute ceiling
    assert "gamma_implausible" in _val(dict(GOOD, gamma=0.7, chain_spot=4000.0), CE, 40.0)["errors"]  # 0.7*4000*1% = 28 delta per 1%
    odd = _val(dict(GOOD, gamma=0.5, chain_spot=4000.0), CE, 40.0)                                    # 20: absurd but under the hard ceiling
    assert odd["ok"] and "gamma_high" in odd["warnings"]
    assert _val(dict(GOOD, gamma=0.01, chain_spot=4000.0), CE, 40.0)["ok"]                            # 0.4 delta per 1%: normal
    assert "vega_implausible" in _val(dict(GOOD, vega=1e9), CE, 40.0)["errors"]
    assert "vega_implausible" in _val(dict(GOOD, vega=41.0), CE, 40.0)["errors"]                      # > the whole premium
    assert "vega_implausible" in _val(dict(GOOD, vega=45.0, chain_spot=4000.0), CE, 4000.0)["errors"]  # > 1% of spot
    big = _val(dict(GOOD, vega=25.0), CE, 40.0)                                                       # 62% of premium: odd, not impossible
    assert big["ok"] and "vega_high" in big["warnings"]


@pytest.mark.parametrize("iv,errs,warns,iv_kept", [
    (100.0, [], [], 100.0), (100.0001, [], ["iv_out_of_range"], None), (145.0, [], ["iv_out_of_range"], None),
    (1.0, [], [], 1.0), (0.9999, [], ["iv_very_low"], 0.9999), (0.0001, [], ["iv_very_low"], 0.0001),
    (0.0, ["iv_nonpositive"], [], None), (-5.0, ["iv_nonpositive"], [], None),
])
def test_iv_sanity_boundaries(iv, errs, warns, iv_kept):
    out = _val(dict(GOOD, iv=iv), CE, 40.0)
    assert out["errors"] == errs and out["warnings"] == warns and out["quote"].iv == iv_kept


def test_positive_theta_missing_iv_and_partial_snapshots():
    assert _val(dict(GOOD, theta=0.2), CE, 40.0)["warnings"] == ["theta_positive_small"]
    assert _val(dict(GOOD, theta=0.5), CE, 40.0)["errors"] == ["theta_positive"]
    no_iv = _val({k: v for k, v in GOOD.items() if k != "iv"}, CE, 40.0)
    assert no_iv["ok"] and no_iv["warnings"] == ["iv_missing"] and no_iv["quote"].iv is None
    for missing in ("delta", "gamma", "theta", "vega"):
        part = _val({k: v for k, v in GOOD.items() if k != missing}, CE, 40.0)
        assert part["status"] == "incomplete" and part["missing"] == [missing] and part["errors"] == ["incomplete"]
        assert getattr(part["quote"], missing) is None                                 # missing is not zero
    assert _val({"delta": 0.4}, CE, 40.0)["status"] == "incomplete"
    assert _val({"iv": 20.0}, CE, 40.0)["missing"] == ["delta", "gamma", "theta", "vega"]


def _plan(**kw):
    return DoreOptionsPlan(plan_id="p", symbol="TCS", direction="CE", strike=4000.0, status=S.ACTIVE, **kw)


def _snap(p):
    return (p.live_delta, p.live_gamma, p.live_theta, p.live_vega, p.live_iv, p.live_greeks_at,
            p.delta_at_entry, p.gamma_at_entry, p.theta_at_entry, p.vega_at_entry, p.iv_at_entry, p.greeks_entry_at)


BAD_READS = [dict(GOOD, gamma=INF), dict(GOOD, vega=1e12), dict(GOOD, gamma=1e9), dict(GOOD, delta=True),
             dict(GOOD, theta="x"), dict(GOOD, theta=9.0), dict(GOOD, iv=0.0), dict(GOOD, delta=-0.3),
             {"delta": 0.5}, {"gamma": 0.01, "vega": 1.0}, {}, {"delta": float("nan"), "gamma": 0.01, "theta": -1, "vega": 1}]


@pytest.mark.parametrize("bad", BAD_READS)
def test_no_bad_or_partial_read_ever_changes_a_stored_snapshot(bad):
    p = _plan()
    _apply_live_greeks(p, {"live_greeks": GOOD}, 40.0, just_activated=True)
    before = _snap(p)
    assert before[5] and before[11]                                              # live + entry captured
    _apply_live_greeks(p, {"live_greeks": bad}, 41.0, just_activated=False)
    assert _snap(p) == before


@pytest.mark.parametrize("bad", BAD_READS)
def test_a_bad_first_read_does_not_freeze_a_corrupt_or_partial_entry(bad):
    p = _plan()
    _apply_live_greeks(p, {"live_greeks": bad}, 40.0, just_activated=True)
    assert p.delta_at_entry is None and p.live_delta is None and not p.live_greeks_at
    assert not p.greeks_entry_at
    _apply_live_greeks(p, {"live_greeks": GOOD}, 41.0, just_activated=False)      # a later clean read fills entry
    assert p.delta_at_entry == 0.45 and p.greeks_entry_at and p.live_greeks_at


def test_warning_reads_are_stored_and_a_later_read_without_iv_does_not_resurrect_an_old_iv():
    p = _plan()
    _apply_live_greeks(p, {"live_greeks": GOOD}, 40.0, just_activated=True)
    _apply_live_greeks(p, {"live_greeks": dict(GOOD, delta=0.50, iv=145.0)}, 41.0, just_activated=False)
    assert p.live_delta == 0.50 and p.live_iv is None and p.iv_at_entry == 24.0     # snapshot is internally consistent


# ══ 2. IV-adjusted reachability vs full Black-Scholes ═══════════════════════════
def _rows(S=100.0, K=102.0, cp="C", dte=14, vol=0.30, hold=2.0, move=1.0, t=(1.2, 1.5)):
    P, g = _quote(S, K, dte, vol, cp)
    dir_ = CE if cp == "C" else PE
    return P, iv_sensitivity(P, g, strike=K, spot=S, dir_=dir_, hold_days=hold, theta_days=hold,
                             sigma_hold=S * vol * math.sqrt(hold / 365.0), move_sigma=move, t1=P * t[0], t2=P * t[1],
                             cal_days=float(dte))


def test_iv_table_keeps_the_five_explicit_shifts_and_reports_divergence_from_black_scholes():
    P, rows = _rows()
    assert [r["shift_pts"] for r in rows] == [-5.0, -2.0, 0.0, 2.0, 5.0]
    for r in rows:
        for k in ("taylor_minus_bs_fav", "be_sigma_bs", "t1_sigma_req_bs", "t2_sigma_req_bs", "reach_div_sigma",
                  "vega_reliability", "vega_reason"):
            assert k in r
        assert r["vega_reliability"] in ("ok", "warning", "unreliable")
    flat = [r for r in rows if r["iv_flat"]][0]
    assert flat["reach_div_sigma"] < 0.25 and flat["vega_reliability"] == "ok"      # ATM-ish, 14 DTE, IV flat: linear is fine


def test_black_scholes_solver_is_consistent_and_honest_about_unreachable_targets():
    S, K, vol, yrs = 100.0, 102.0, 0.30, 12 / 365.0
    sig = S * vol * math.sqrt(2 / 365.0)
    tgt = _bs_price(S, K, yrs, vol, CE) * 1.5
    x = _bs_required_move(tgt, K, S, CE, yrs, vol, sig)
    assert _bs_price(S + x, K, yrs, vol, CE) == pytest.approx(tgt, rel=1e-6)
    assert _bs_required_move(0.0001, K, S, CE, yrs, vol, sig) == 0.0               # already there
    assert _bs_required_move(1e6, K, S, CE, yrs, vol, sig) is None                  # not within 8 sigma
    xp = _bs_required_move(_bs_price(S, 98.0, yrs, vol, PE) * 1.5, 98.0, S, PE, yrs, vol, sig)
    assert xp > 0 and _bs_price(S - xp, 98.0, yrs, vol, PE) == pytest.approx(_bs_price(S, 98.0, yrs, vol, PE) * 1.5, rel=1e-6)


def test_divergence_grows_with_iv_shift_and_the_flag_catches_it():
    P, rows = _rows(S=100.0, K=105.0, dte=7, vol=0.25, hold=3.0, move=1.0)          # ~1.4 sd OTM, hold is 3/7 of life
    by = {r["shift_pts"]: r for r in rows}
    assert by[-5.0]["vega_reliability"] == "unreliable" and by[5.0]["vega_reliability"] == "unreliable"
    assert by[-2.0]["vega_reliability"] in ("warning", "unreliable")
    assert by[0.0]["vega_reliability"] != "unreliable" or by[0.0]["reach_div_sigma"] > 0.25
    assert all(r["hypothetical"] == (r["shift_pts"] != 0) for r in rows)


def test_reliability_rule_regimes():
    assert vega_reliability(0.0, 30.0, 0.2, 0.1)[0] == "ok"
    assert vega_reliability(2.0, 30.0, 0.3, 0.1)[0] == "ok"                          # 7% of IV, near the money
    assert vega_reliability(5.0, 30.0, 0.3, 0.1)[0] == "warning"                     # 17% of IV
    assert vega_reliability(5.0, 20.0, 0.3, 0.1)[0] == "unreliable"                  # 25% of IV
    assert vega_reliability(5.0, 30.0, 1.5, 0.1)[0] == "unreliable"                  # 1.5 sd OTM and a big shift
    assert vega_reliability(5.0, 30.0, 0.3, 0.1, move_sigma=2.0)[0] == "unreliable"  # big stock move and a big shift
    assert vega_reliability(2.0, 30.0, 1.4, 0.1)[0] == "warning"
    assert vega_reliability(2.0, 30.0, 0.3, 0.8)[0] == "warning"
    assert vega_reliability(2.0, None, 0.3, 0.1)[0] == "warning"                     # cannot cross-check -> not "ok"


def test_flag_is_calibrated_against_full_black_scholes_on_the_grid():
    import importlib.util
    spec = importlib.util.spec_from_file_location("grv", "scripts/greeks_reachability_validation.py")
    grv = importlib.util.module_from_spec(spec); spec.loader.exec_module(grv)
    rows = grv.vega_error_grid(moneyness=(-0.10, -0.02, 0.0, 0.05, 0.10), dtes=(3, 7, 14, 30), vols=(0.20, 0.40),
                               holds=(1.0, 3.0), moves=(-1.0, 1.0, 2.0))
    s = grv.summarise(rows)
    assert s["ok"]["n"] > 0.25 * s["n"]                                              # the rule is not trivially "never ok"
    assert s["ok"]["within_tol_ok"] >= 95.0 and s["ok"]["worse_than_tol_bad"] <= 1.0
    assert s["unreliable"]["worse_than_tol_bad"] > s["ok"]["worse_than_tol_bad"]     # and it does flag the bad ones


def test_nothing_in_the_iv_section_reads_as_a_probability():
    import pages.scanner as sc
    from utils.dore_options_engine import position_greeks_sensitivity
    P, g = _quote(100.0, 102.0, 12, 0.30, "C")
    sens = position_greeks_sensitivity(direction=CE, strike=102.0, expiry=None, premium=round(P, 2), spot=100.0, g=g,
                                       t1=P * 1.2, t2=P * 1.5)
    row = {"symbol": "TCS", "direction": "CE", "strike": 102.0, "expiry": "2026-12-29", "live_delta": g.delta,
           "live_gamma": g.gamma, "live_theta": g.theta, "live_vega": g.vega, "live_iv": g.iv, "live_greeks_at": _ago(10)}
    page = sc._dore_greeks_detail_html(row, gm.position_view(row, NOW), sens, "")
    low = page.lower().replace("not a probability", "").replace("not a statement", "")
    for w in ("probab", "chance", "likel", "odds", "will reach", "expected to reach", "pop"):
        assert w not in low, w
    assert "vs full BS" in page and "Constant-vega" in page


def test_ui_labels_stale_values_and_shows_attempt_and_success_times():
    import pages.scanner as sc
    row = {"symbol": "TCS", "direction": "CE", "strike": 4000.0, "expiry": "2026-12-29", "last_premium": 40.0,
           "live_delta": 0.4, "live_gamma": 0.004, "live_theta": -3.0, "live_vega": 1.8, "live_iv": 23.0,
           "live_greeks_at": _ago(1500)}
    rf = _status(row, [_rec("TCS", "CE", 4000.0, "2026-12-29", gamma=INF)], snap_age=15)
    page = sc._dore_greeks_detail_html(row, gm.position_view(row, NOW, refresh=rf), None, "x")
    assert "Last good read (25m ago)" in page and ">Live<" not in page
    assert "successful</b> live read" in page and "attempted</b> refresh" in page
    assert "REJECTED" in page and "Stale" in page
    fresh = dict(row, live_greeks_at=_ago(20))
    ok = sc._dore_greeks_detail_html(fresh, gm.position_view(fresh, NOW, refresh=_status(fresh, [_rec("TCS", "CE", 4000.0, "2026-12-29")])), None, "x")
    assert ">Live</th>" in ok and "REJECTED" not in ok
