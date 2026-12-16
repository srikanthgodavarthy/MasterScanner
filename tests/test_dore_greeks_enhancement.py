"""[2026-12-14] Live Greeks validation, freshness monitor, premium attribution, IV-adjusted reachability,
Active Plans Greeks detail. Existing behaviour (check(), mint gate inputs, defaults) is pinned too."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

import utils.greeks_monitor as gm
from tests.test_dore_greeks import _Sig, _quote, _row
from utils.dore_options_engine import (
    CE, PE, ATTRIBUTION_UNITS, DoreOptionsSettings, GreeksQuote, _plan_level_greeks, attribute_scenario,
    estimate_premium_scenario, evaluate_candidate_greeks, iv_sensitivity, position_greeks_sensitivity,
    validate_raw_greeks,
)
from utils.dore_options_persistence import (
    DoreOptionsPlan, DoreOptionsPlanStatus as S, _apply_live_greeks, _read_live_greeks, active_plan_rows,
)

GOOD = {"delta": 0.45, "gamma": 0.004, "theta": -3.2, "vega": 1.9, "iv": 24.0}
INF = float("inf")


# ── A. live validation ────────────────────────────────────────────────────────
@pytest.mark.parametrize("field,val,code", [
    ("delta", INF, "nonfinite_delta"), ("gamma", INF, "nonfinite_gamma"), ("vega", INF, "nonfinite_vega"),
    ("theta", -INF, "nonfinite_theta"), ("gamma", float("nan"), "nonfinite_gamma"),
    ("iv", INF, "nonfinite_iv"), ("delta", "0.4", "invalid_delta"), ("vega", True, "invalid_vega"),
])
def test_nonfinite_and_non_numeric_values_are_errors(field, val, code):
    v = validate_raw_greeks(dict(GOOD, **{field: val}), CE, 40.0)
    assert v["ok"] is False and code in v["errors"] and v["status"] == "invalid"


def test_sign_range_and_theta_rules():
    assert "delta_sign" in validate_raw_greeks(dict(GOOD, delta=-0.4), CE, 40.0)["errors"]
    assert "delta_sign" in validate_raw_greeks(dict(GOOD, delta=0.4), PE, 40.0)["errors"]
    assert validate_raw_greeks(dict(GOOD, delta=-0.4), PE, 40.0)["ok"] is True
    assert "delta_range" in validate_raw_greeks(dict(GOOD, delta=1.4), CE, 40.0)["errors"]
    assert "gamma_negative" in validate_raw_greeks(dict(GOOD, gamma=-0.001), CE, 40.0)["errors"]
    assert "vega_negative" in validate_raw_greeks(dict(GOOD, vega=-0.1), CE, 40.0)["errors"]
    assert "theta_positive" in validate_raw_greeks(dict(GOOD, theta=2.0), CE, 40.0)["errors"]
    assert "theta_exceeds_premium" in validate_raw_greeks(dict(GOOD, theta=-50.0), CE, 40.0)["errors"]
    tiny = validate_raw_greeks(dict(GOOD, theta=0.1), CE, 40.0)               # <= 1% of premium
    assert tiny["ok"] and "theta_positive_small" in tiny["warnings"]


def test_iv_sanity_matches_the_mint_path_and_missing_iv_is_only_a_warning():
    out = validate_raw_greeks(dict(GOOD, iv=145.0), CE, 40.0)                  # garbage IV: dropped, rest kept
    assert out["ok"] and out["quote"].iv is None and "iv_out_of_range" in out["warnings"]
    assert out["quote"].delta == 0.45
    assert validate_raw_greeks(dict(GOOD, iv=0.0), CE, 40.0)["errors"] == ["iv_nonpositive"]
    no_iv = validate_raw_greeks({k: v for k, v in GOOD.items() if k != "iv"}, CE, 40.0)
    assert no_iv["ok"] and "iv_missing" in no_iv["warnings"] and no_iv["quote"].iv is None


def test_missing_primary_greek_is_incomplete_and_missing_is_not_zero():
    out = validate_raw_greeks({"delta": 0.4, "gamma": 0.01, "vega": 0.2, "iv": 20.0}, CE, 5.0)
    assert out["status"] == "incomplete" and out["missing"] == ["theta"] and out["quote"].theta is None
    assert validate_raw_greeks(None, CE, 5.0) is None and validate_raw_greeks({}, CE, 5.0) is None


def test_near_zero_delta_is_a_live_warning_but_mint_check_is_unchanged():
    q = GreeksQuote(delta=0.005, gamma=0.01, theta=-0.2, vega=0.1, iv=30.0)
    assert q.check(CE, 5.0) == "delta_range"                                   # mint behaviour untouched
    v = q.validate(CE, 5.0)
    assert v["ok"] and "delta_near_zero" in v["warnings"]


def test_read_live_greeks_rejects_infinity_and_keeps_the_check_contract():
    assert _read_live_greeks({"live_greeks": dict(GOOD, gamma=INF)}, "CE", 40.0)["check"] == "nonfinite_gamma"
    ok = _read_live_greeks({"live_greeks": dict(GOOD, iv=145.0)}, "CE", 40.0)
    assert ok["check"] == "" and ok["iv"] is None and "iv_out_of_range" in ok["warnings"]
    assert _read_live_greeks({}, "CE", 40.0) is None


def _plan(**kw):
    return DoreOptionsPlan(plan_id="p", symbol="TCS", direction="CE", strike=4000.0, status=S.ACTIVE, **kw)


def test_invalid_live_read_never_overwrites_the_last_good_snapshot():
    p = _plan()
    _apply_live_greeks(p, {"live_greeks": GOOD}, 40.0, just_activated=True)
    good_at, good = p.live_greeks_at, (p.live_delta, p.live_gamma, p.live_theta, p.live_vega, p.live_iv)
    for bad in (dict(GOOD, gamma=INF), dict(GOOD, delta=-0.3), {"delta": 0.4}, dict(GOOD, vega=float("nan"))):
        _apply_live_greeks(p, {"live_greeks": bad}, 41.0, just_activated=False)
        assert (p.live_delta, p.live_gamma, p.live_theta, p.live_vega, p.live_iv) == good
        assert p.live_greeks_at == good_at                                      # timestamp not advanced either
    assert p.delta_at_entry == 0.45                                             # entry snapshot untouched


# ── B. freshness / comparison ────────────────────────────────────────────────
NOW = datetime(2026, 12, 14, 6, 30, tzinfo=timezone.utc)


def _ago(s):
    return (NOW - timedelta(seconds=s)).isoformat()


def test_freshness_transitions_and_old_but_valid_is_stale_not_invalid():
    f = lambda age, **kw: gm.freshness(_ago(age), NOW, **kw)["status"]
    assert f(30) == gm.FRESH and f(121) == gm.AGING and f(299) == gm.AGING
    assert f(301) == gm.STALE and f(86400) == gm.STALE
    assert f(30, valid=False) == gm.INVALID
    assert gm.freshness(None, NOW)["status"] == gm.UNAVAILABLE
    assert gm.freshness(_ago(10), NOW, has_values=False)["status"] == gm.UNAVAILABLE
    assert gm.freshness("not a time", NOW)["status"] == gm.UNAVAILABLE


def test_stale_threshold_is_configurable():
    cfg = gm.GreeksMonitorConfig(stale_after_s=60, fresh_within_s=20)
    assert gm.freshness(_ago(30), NOW, config=cfg)["status"] == gm.AGING
    assert gm.freshness(_ago(90), NOW, config=cfg)["status"] == gm.STALE
    assert gm.DEFAULT_CONFIG.stale_after_s == 300.0


def test_compare_keeps_missing_as_none_and_measures_the_right_changes():
    rows = {r["key"]: r for r in gm.compare(
        {"delta": 0.40, "gamma": 0.01, "theta": -2.0, "vega": 1.0, "iv": 20.0},
        {"delta": -0.40, "gamma": 0.01, "theta": -2.0, "vega": 1.0, "iv": 20.0},
        {"delta": -0.52, "gamma": 0.012, "theta": -2.6, "vega": 0.8, "iv": 22.5})}
    assert rows["delta"]["abs"] == pytest.approx(0.12) and rows["delta"]["pct"] == pytest.approx(30.0)  # |delta|
    assert rows["theta"]["abs"] == pytest.approx(0.6)                                                    # |theta| larger
    assert rows["iv"]["abs"] == pytest.approx(2.5) and rows["iv"]["pct"] is None                         # points only
    assert rows["vega"]["abs"] == pytest.approx(-0.2)
    none = {r["key"]: r for r in gm.compare({}, {}, {"delta": 0.3})}
    assert none["gamma"]["live"] is None and none["gamma"]["abs"] is None and none["delta"]["abs"] is None


def test_interpretation_is_neutral():
    rows = gm.compare(None, GOOD, dict(GOOD, delta=0.60, gamma=0.006, theta=-4.5, vega=1.2, iv=28.0))
    text = " ".join(gm.interpret(rows)).lower()
    for w in ("buy", "sell", "bullish", "bearish", "good", "bad", "favourable"):
        assert w not in text
    assert "larger" in text and "expanded" in text and "smaller" in text


def test_position_view_never_substitutes_live_for_entry_or_mint():
    row = {"greeks_delta_at_mint": 0.50, "greeks_gamma_at_mint": 0.01, "greeks_theta_at_mint": -3.0,
           "greeks_vega_at_mint": 2.0, "greeks_iv_at_mint": 25.0,
           "live_delta": 0.55, "live_gamma": 0.011, "live_theta": -3.4, "live_vega": 2.1, "live_iv": 26.0,
           "live_greeks_at": _ago(400), "greeks_entry_check": "no_live_greeks"}
    v = gm.position_view(row, NOW)
    assert v["has_entry"] is False and v["entry"]["delta"] is None
    d = {r["key"]: r for r in v["rows"]}["delta"]
    assert d["entry"] is None and d["mint"] == 0.50 and d["live"] == 0.55 and d["ref"] == "mint"
    assert v["freshness"]["status"] == gm.STALE
    assert any("stale" in w.lower() for w in v["warnings"]) and any("Entry Greeks not captured" in w for w in v["warnings"])


def test_position_view_reports_why_the_latest_refresh_was_refused():
    latest = validate_raw_greeks(dict(GOOD, gamma=INF), CE, 40.0)
    row = {"live_delta": 0.4, "live_gamma": 0.01, "live_theta": -1.0, "live_vega": 1.0, "live_greeks_at": _ago(20)}
    v = gm.position_view(row, NOW, latest_read=latest)
    assert any("Latest refresh rejected" in w and "Gamma was NaN or infinite" in w for w in v["warnings"])
    assert v["freshness"]["status"] == gm.FRESH and v["live"]["delta"] == 0.4        # last good kept


# ── C. attribution ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("dir_,cp,K,sgn", [(CE, "C", 102.0, 1.0), (PE, "P", 98.0, -1.0)])
def test_contributions_reconcile_exactly_for_calls_and_puts(dir_, cp, K, sgn):
    P, g = _quote(100.0, K, 10, 0.30, cp)
    for spot_move, iv_shift in ((sgn * 2.0, 0.0), (-sgn * 2.0, -2.0), (0.0, 3.0), (sgn * 1.0, 5.0)):
        a = attribute_scenario(P, g, spot_move, 2.0, iv_shift, strike=K, spot=100.0, dir_=dir_)
        c = a["contributions"]
        assert c["delta"] + c["gamma"] + c["theta"] + c["vega"] == pytest.approx(a["pre_floor_change"], abs=1e-12)
        assert a["pre_floor_premium"] == pytest.approx(P + a["pre_floor_change"], abs=1e-12)
        assert a["taylor_premium"] == pytest.approx(a["pre_floor_premium"] + a["floor_adjustment"], abs=1e-12)
        assert a["reconciliation_error"] == pytest.approx(0.0, abs=1e-12)
        raw = estimate_premium_scenario(P, g, spot_move, 2.0, iv_shift, 0.0)    # same engine, same numbers
        assert c["delta"] == raw["delta_pnl"] and c["vega"] == raw["vega_pnl"]
        assert c["vega"] == pytest.approx(g.vega * iv_shift)
        assert c["theta"] == pytest.approx(g.theta * 2.0)
        assert c["delta"] == pytest.approx(g.delta * spot_move)                  # puts: negative delta x negative move


def test_delta_contribution_sign_for_puts_and_calls():
    _, ce = _quote(100.0, 102.0, 10, 0.30, "C")
    _, pe = _quote(100.0, 98.0, 10, 0.30, "P")
    assert attribute_scenario(5.0, ce, +2.0, 1.0)["contributions"]["delta"] > 0
    assert attribute_scenario(5.0, pe, -2.0, 1.0)["contributions"]["delta"] > 0     # put gains when stock falls
    assert attribute_scenario(5.0, pe, +2.0, 1.0)["contributions"]["delta"] < 0


def test_intrinsic_floor_is_reported_separately_and_contributions_untouched():
    g = GreeksQuote(delta=0.3, gamma=0.01, theta=-2.0, vega=0.5, iv=30.0)
    a = attribute_scenario(1.0, g, -5.0, 3.0, -4.0, strike=110.0, spot=100.0, dir_=CE)   # premium would go negative
    assert a["pre_floor_premium"] < 0 and a["floor_applied"] is True
    assert a["floor_adjustment"] == pytest.approx(-a["pre_floor_premium"], abs=1e-9) or a["floor_adjustment"] > 0
    assert a["taylor_premium"] >= 0
    assert a["contributions"]["theta"] == pytest.approx(-6.0)                           # not rescaled to the floor
    b = attribute_scenario(5.0, g, 0.0, 0.0, 0.0, strike=100.0, spot=100.0, dir_=CE)
    assert b["floor_applied"] is False and b["floor_adjustment"] == pytest.approx(0.0)


def test_taylor_and_black_scholes_are_reported_separately_never_blended():
    P, g = _quote(100.0, 104.0, 3, 0.30, "C")
    kw = dict(strike=104.0, spot=100.0, dir_=CE, vol_pct=g.iv, years_after_hold=1.0 / 365.0)
    a = attribute_scenario(P, g, 4.0, 2.0, 0.0, **kw)
    assert a["bs_reprice"] is not None and a["taylor_premium"] != pytest.approx(a["bs_reprice"]["premium"])
    assert a["bs_reprice"]["taylor_minus_bs"] == pytest.approx(a["taylor_premium"] - a["bs_reprice"]["premium"])
    assert a["method"] == "bs" and a["final_premium"] == pytest.approx(a["bs_reprice"]["premium"])   # gamma-heavy -> BS
    assert a["contributions"]["delta"] == pytest.approx(g.delta * 4.0)                               # still Taylor terms
    flat = attribute_scenario(P, g, 0.2, 0.5, 0.0, strike=104.0, spot=100.0, dir_=CE, vol_pct=g.iv,
                              years_after_hold=2.0 / 365.0, max_gamma_share=0.9)
    assert flat["method"] == "taylor" and flat["reliable"] is True
    assert set(ATTRIBUTION_UNITS) >= {"premium", "delta", "gamma", "theta", "vega", "iv_shift"}


# ── D. IV-adjusted reachability ──────────────────────────────────────────────
def _cg(dir_=CE, K=102.0, cp="C", dte=10):
    s = DoreOptionsSettings()
    P_g = _quote(100.0, K, dte, 0.30, cp)
    prem = round(P_g[0], 2)
    return s, prem, P_g, evaluate_candidate_greeks(_row(P_g, dir_), dir_, prem, K, _Sig(100, 1.9), s, calendar_dte=dte)


def test_iv_flat_row_reproduces_the_existing_reachability_numbers():
    s, prem, _, cg = _cg()
    t1, t2 = round(prem * 1.18, 2), round(prem * 1.50, 2)
    out = _plan_level_greeks(cg, prem, t1, t2)
    flat = [r for r in out["iv_scen"] if r["s"] == 0.0][0]
    assert flat["t1_sigma_req"] == out["t1_sigma_req"] and flat["t2_sigma_req"] == out["t2_sigma_req"]
    assert flat["be_sigma"] == out["be_sigma"]
    assert [r["s"] for r in out["iv_scen"]] == [-5.0, -2.0, 0.0, 2.0, 5.0]
    assert "iv_scen" in cg and "t1_sigma_req" not in cg                   # evaluator rows carry no targets; input not mutated


def test_iv_contraction_raises_required_moves_expansion_lowers_them():
    s, prem, _, cg = _cg()
    out = _plan_level_greeks(cg, prem, round(prem * 1.18, 2), round(prem * 1.50, 2))
    by = {r["s"]: r for r in out["iv_scen"]}
    assert by[-5.0]["t1_sigma_req"] > by[-2.0]["t1_sigma_req"] > by[0.0]["t1_sigma_req"] > by[5.0]["t1_sigma_req"]
    assert by[-5.0]["fav_pct"] < by[0.0]["fav_pct"] < by[5.0]["fav_pct"]
    assert out["iv_theta_cost"] > 0                                       # shift-independent, stored once
    assert by[-5.0]["be_sigma"] > by[0.0]["be_sigma"] > by[5.0]["be_sigma"]


def test_iv_table_calls_and_puts_and_vega_covering_theta():
    for dir_, cp, K in ((CE, "C", 102.0), (PE, "P", 98.0)):
        P, g = _quote(100.0, K, 10, 0.30, cp)
        rows = iv_sensitivity(P, g, strike=K, spot=100.0, dir_=dir_, hold_days=2.0, theta_days=2.0,
                              sigma_hold=2.0, t1=P * 1.2, t2=P * 1.5, cal_days=10.0)
        assert [r["shift_pts"] for r in rows] == [-5.0, -2.0, 0.0, 2.0, 5.0]
        by = {r["shift_pts"]: r for r in rows}
        assert by[0.0]["iv_flat"] and not by[0.0]["hypothetical"] and by[5.0]["hypothetical"]
        assert by[5.0]["premium_fav"] > by[0.0]["premium_fav"] > by[-5.0]["premium_fav"]
        assert by[0.0]["diff_vs_flat_fav"] == 0.0 and by[5.0]["diff_vs_flat_fav"] > 0
        assert by[0.0]["premium_stall"] < P                               # time alone costs a long option
    big_vega = GreeksQuote(delta=0.5, gamma=0.01, theta=-0.2, vega=5.0, iv=30.0)
    r = iv_sensitivity(10.0, big_vega, strike=100.0, spot=100.0, dir_=CE, hold_days=2, theta_days=2,
                       sigma_hold=2.0)[-1]
    assert r["be_move"] == 0.0 and r["be_sigma"] == 0.0               # +5 vol pts of vega outweighs the theta bled


def test_theta_unverified_withholds_attribution_and_iv_rows():
    s = DoreOptionsSettings()
    P_g = _quote(100.0, 102.0, 10, 0.30, "C")
    cg = evaluate_candidate_greeks(_row(P_g, CE), CE, round(P_g[0], 2), 102.0, _Sig(100, 1.9), s, calendar_dte=10,
                                   theta_verdict={"theta_verified": False})
    assert cg["attrib"] is None and cg["iv_scen"] is None
    assert _plan_level_greeks(cg, round(P_g[0], 2), 5.0, 6.0).get("iv_scen") is None


def test_evaluator_attribution_reconciles_and_existing_keys_are_intact():
    s, prem, P_g, cg = _cg()
    a = cg["attrib"]
    assert a["delta"] + a["gamma"] + a["theta"] + a["vega"] == pytest.approx(a["pre_floor_change"], abs=0.005)
    assert a["pre_floor_premium"] == pytest.approx(prem + a["pre_floor_change"], abs=0.005)
    for k in ("fav_pct", "stall_pct", "adv_pct", "method", "reliable", "be_sigma", "gamma_pct", "theta_pct_day"):
        assert k in cg


def test_position_sensitivity_for_an_open_position():
    P, g = _quote(100.0, 102.0, 12, 0.30, "C")
    out = position_greeks_sensitivity(direction=CE, strike=102.0, expiry=None, premium=round(P, 2), spot=100.0, g=g,
                                      t1=P * 1.2, t2=P * 1.5)
    assert out["ok"] and set(out["scenarios"]) == {"favourable", "stall", "adverse"}
    assert out["scenarios"]["favourable"]["final_premium"] > out["scenarios"]["stall"]["final_premium"] \
        > out["scenarios"]["adverse"]["final_premium"]
    assert len(out["iv_table"]) == 5 and out["expiry_known"] is False
    assert position_greeks_sensitivity(direction=CE, strike=102.0, expiry=None, premium=P, spot=100.0,
                                       g=g, theta_verified=False)["why"] == "theta_basis_mismatch"
    assert position_greeks_sensitivity(direction=CE, strike=102.0, expiry=None, premium=0, spot=100.0, g=g)["why"] == "no_premium_or_spot"
    assert position_greeks_sensitivity(direction=CE, strike=102.0, expiry=None, premium=P, spot=100.0,
                                       g=GreeksQuote(0.4, 0.01, -1.0, 1.0, None))["why"] == "no_iv"


# ── E. UI ────────────────────────────────────────────────────────────────────
def _plan_row(**kw):
    p = _plan(**kw)
    p.last_premium, p.entry_locked, p.expiry = 40.0, 38.0, "2026-12-29"
    _apply_live_greeks(p, {"live_greeks": GOOD}, 40.0, just_activated=True)
    return p


def test_active_plan_rows_expose_every_entry_mint_and_live_greek():
    p = _plan_row(greeks_delta_at_mint=0.5, greeks_vega_at_mint=2.0, greeks_iv_at_mint=25.0)
    p.entry_triggered_at = datetime.now(timezone.utc).isoformat()
    (row,) = active_plan_rows({p.contract_key: p})
    for k in ("delta_at_entry", "gamma_at_entry", "theta_at_entry", "vega_at_entry", "iv_at_entry",
              "greeks_entry_at", "greeks_delta_at_mint", "greeks_vega_at_mint", "greeks_iv_at_mint",
              "live_delta", "live_gamma", "live_theta", "live_vega", "live_iv", "live_greeks_at"):
        assert k in row, k
    assert row["gamma_at_entry"] == 0.004 and row["theta_at_entry"] == -3.2 and row["greeks_delta_at_mint"] == 0.5


def test_detail_html_shows_dashes_not_zeros_marks_stale_and_keeps_snapshots_apart():
    import pages.scanner as sc
    row = {"symbol": "TCS", "direction": "CE", "strike": 4000.0, "expiry": "2026-12-29",
           "greeks_delta_at_mint": 0.50, "live_delta": 0.55, "live_gamma": 0.011, "live_theta": -3.4,
           "live_vega": 2.1, "live_iv": 26.0, "live_greeks_at": _ago(900)}
    view = gm.position_view(row, NOW)
    page = sc._dore_greeks_detail_html(row, view, None, "no live or entry Greeks stored yet")
    assert "Stale" in page and "At Mint" in page and "At Entry" in page and "Live" in page
    assert ">+0.500<" in page and ">+0.550<" in page
    assert "title=\"not recorded\"" in page and "+0.000" not in page          # entry absent -> dash, not zero
    assert "Scenarios unavailable" in page


def test_detail_html_with_scenarios_renders_attribution_and_iv_table():
    import pages.scanner as sc
    P, g = _quote(100.0, 102.0, 12, 0.30, "C")
    sens = position_greeks_sensitivity(direction=CE, strike=102.0, expiry=None, premium=round(P, 2), spot=100.0, g=g,
                                       t1=P * 1.2, t2=P * 1.5)
    row = {"symbol": "TCS", "direction": "CE", "strike": 102.0, "expiry": "2026-12-29", "live_delta": g.delta,
           "live_gamma": g.gamma, "live_theta": g.theta, "live_vega": g.vega, "live_iv": g.iv,
           "live_greeks_at": _ago(10)}
    page = sc._dore_greeks_detail_html(row, gm.position_view(row, NOW), sens, "")
    for frag in ("Premium attribution", "Total change (pre-floor)", "Final projected premium",
                 "IV sensitivity — hypothetical shifts, not forecasts", "IV -5 pts", "IV +5 pts", "IV flat",
                 "not a probability", "per option unit"):
        assert frag in page, frag


# ── F. nothing in the decision path moved ────────────────────────────────────
def test_production_defaults_are_unchanged():
    s = DoreOptionsSettings()
    assert s.enable_greeks_diagnostics is True and s.enable_greeks_gate is False
    assert s.enable_gamma_blast is True and s.enable_delta_scaled_exits is True


def test_snapshot_attachment_can_be_switched_off_without_touching_existing_keys():
    s = DoreOptionsSettings(greeks_attach_sensitivity=False)
    P_g = _quote(100.0, 102.0, 10, 0.30, "C")
    cg = evaluate_candidate_greeks(_row(P_g, CE), CE, round(P_g[0], 2), 102.0, _Sig(100, 1.9), s, calendar_dte=10)
    assert cg["attrib"] is None and cg["iv_scen"] is None and cg["ok"] and "fav_pct" in cg
    assert _plan_level_greeks(cg, round(P_g[0], 2), 5.0, 6.0).get("iv_scen") is None
