"""
tests/test_dore_strike_oi.py
Strike-level OI context (2026-11-12): OI build-up at the candidate leg, wall
placement, the zone-PCR diagnostic, the kill switch, and prev_oi capture.
Self-contained (no psycopg2 / persistence import).
"""

from __future__ import annotations

import json
from datetime import date as _date, timedelta as _timedelta

import numpy as np
import pytest

import utils.upstox_client as uc
from utils.dore_options_engine import (
    CE, PE, DoreOptionsSettings, OptionChainSnapshot, OptionTradePlan,
    compute_dore_trade_plan, strike_oi_context, validate_oi_liquidity,
)

SPOT = 100.0
OFF = DoreOptionsSettings(enable_strike_oi_context=False)
ON = DoreOptionsSettings()


def _chain(ce_wall=None, pe_wall=None, mod=None, interval=5.0):
    strikes = {}
    for i in range(-10, 11):
        k = SPOT + i * interval
        strikes[k] = {"ce_premium": 3.0, "pe_premium": 3.0, "ce_oi": 500_000, "pe_oi": 500_000,
                      "ce_close": 3.0, "pe_close": 3.0}
    for k, upd in (mod or {}).items():
        strikes[k].update(upd)
    od = {"expiry": (_date.today() + _timedelta(days=14)).isoformat(), "strike_interval": interval,
          "strike_premiums": strikes, "total_ce_oi": 5_000_000, "total_pe_oi": 5_000_000, "pcr": 1.0,
          "ce_wall_strike": ce_wall, "pe_wall_strike": pe_wall}
    return OptionChainSnapshot.from_upstox(od, dte=14)


# ── build-up classification (the candidate's OWN leg) ───────────────────
@pytest.mark.parametrize("oi,prem,expect,adj", [
    (600_000, 3.6, "LONG_BUILDUP", 8.0),       # OI +20%, premium +20%
    (600_000, 2.4, "SHORT_BUILDUP", -8.0),     # OI +20%, premium -20%
    (400_000, 3.6, "SHORT_COVERING", 4.0),     # OI -20%, premium +20%
    (400_000, 2.4, "LONG_UNWINDING", -4.0),    # OI -20%, premium -20%
])
def test_buildup_classes_for_a_call(oi, prem, expect, adj):
    ch = _chain(mod={105.0: {"ce_oi": oi, "ce_prev_oi": 500_000, "ce_premium": prem}})
    c = strike_oi_context(105.0, CE, ch, SPOT, ON)
    assert c["build"] == expect and c["adj"] == adj
    assert c["oi_chg_pct"] == pytest.approx((oi / 500_000 - 1) * 100, abs=0.1)


def test_a_put_reads_its_own_leg_not_the_calls():
    ch = _chain(mod={95.0: {"pe_oi": 600_000, "pe_prev_oi": 500_000, "pe_premium": 3.6,
                            "ce_oi": 100, "ce_prev_oi": 500_000, "ce_premium": 0.5}})
    assert strike_oi_context(95.0, PE, ch, SPOT, ON)["build"] == "LONG_BUILDUP"
    assert strike_oi_context(95.0, CE, ch, SPOT, ON)["build"] != "LONG_BUILDUP"


def test_missing_or_small_moves_are_never_scored_as_evidence():
    # no prev_oi at all (parser omits it when Upstox reports 0)
    c = strike_oi_context(105.0, CE, _chain(), SPOT, ON)
    assert c["build"] is None and c["oi_chg_pct"] is None and c["adj"] == 0.0
    # OI +2% / premium +2%: both under their minimums
    small = _chain(mod={105.0: {"ce_oi": 510_000, "ce_prev_oi": 500_000, "ce_premium": 3.06}})
    assert strike_oi_context(105.0, CE, small, SPOT, ON)["build"] is None
    # big OI move but flat premium -> not classified
    flat = _chain(mod={105.0: {"ce_oi": 700_000, "ce_prev_oi": 500_000}})
    assert strike_oi_context(105.0, CE, flat, SPOT, ON)["build"] is None


# ── wall placement ──────────────────────────────────────────────────────
def test_call_blocked_by_a_resistance_wall_between_spot_and_strike():
    c = strike_oi_context(110.0, CE, _chain(ce_wall=105.0), SPOT, ON)
    assert c["wall"] == "BLOCKED" and c["adj"] == -8.0 and c["wall_strike"] == 105.0
    assert strike_oi_context(110.0, CE, _chain(ce_wall=120.0), SPOT, ON)["wall"] is None       # wall beyond the strike
    assert strike_oi_context(110.0, CE, _chain(ce_wall=95.0), SPOT, ON)["wall"] is None        # wall below spot


def test_call_supported_by_a_close_put_wall_but_not_a_distant_one():
    assert strike_oi_context(110.0, CE, _chain(pe_wall=98.0), SPOT, ON)["wall"] == "SUPPORTED"
    assert strike_oi_context(110.0, CE, _chain(pe_wall=90.0), SPOT, ON)["wall"] is None        # 10% away > 3%


def test_put_mirrors_the_call_logic():
    assert strike_oi_context(90.0, PE, _chain(pe_wall=95.0), SPOT, ON)["wall"] == "BLOCKED"
    assert strike_oi_context(90.0, PE, _chain(ce_wall=102.0), SPOT, ON)["wall"] == "SUPPORTED"


def test_blocked_beats_supported_when_both_apply():
    c = strike_oi_context(110.0, CE, _chain(ce_wall=105.0, pe_wall=98.0), SPOT, ON)
    assert c["wall"] == "BLOCKED"


# ── zone PCR is a diagnostic and never changes the score ────────────────
def test_zone_pcr_is_reported_and_not_scored():
    ch = _chain(mod={105.0: {"pe_oi": 1_000_000}})
    c = strike_oi_context(105.0, CE, ch, SPOT, ON)
    assert c["zone_pcr"] == pytest.approx((4 * 500_000 + 1_000_000) / (5 * 500_000), abs=0.01)
    assert c["adj"] == 0.0


# ── scoring hook + kill switch ──────────────────────────────────────────
def test_kill_switch_and_missing_spot_reproduce_the_previous_score_exactly():
    ch = _chain(ce_wall=105.0, mod={110.0: {"ce_oi": 600_000, "ce_prev_oi": 500_000, "ce_premium": 3.6}})
    base = validate_oi_liquidity(110.0, CE, ch, OFF, spot=SPOT)
    assert validate_oi_liquidity(110.0, CE, ch, ON) == base                  # no spot -> unchanged
    assert validate_oi_liquidity(110.0, CE, ch, OFF) == base
    assert not any(r.startswith("Strike OI") for r in base[2])


def test_enabled_adds_exactly_the_adjustment_and_labels_it():
    ch = _chain(ce_wall=105.0, mod={110.0: {"ce_oi": 600_000, "ce_prev_oi": 500_000, "ce_premium": 3.6}})
    ok0, s0, r0 = validate_oi_liquidity(110.0, CE, ch, OFF, spot=SPOT)
    ok1, s1, r1 = validate_oi_liquidity(110.0, CE, ch, ON, spot=SPOT)
    assert ok0 and ok1 and s1 - s0 == pytest.approx(8.0 - 8.0)               # long build-up +8, blocked -8
    ch2 = _chain(mod={110.0: {"ce_oi": 600_000, "ce_prev_oi": 500_000, "ce_premium": 3.6}})
    _, a, _ = validate_oi_liquidity(110.0, CE, ch2, OFF, spot=SPOT)
    _, b, rb = validate_oi_liquidity(110.0, CE, ch2, ON, spot=SPOT)
    assert b - a == pytest.approx(8.0)
    assert any("long buildup" in r for r in rb)
    assert not any("CONFLICTS" in r for r in rb)       # must never trip the index PCR demotion by accident


def test_score_stays_inside_0_100():
    ch = _chain(mod={110.0: {"ce_oi": 900_000, "ce_prev_oi": 500_000, "ce_premium": 4.5}}, pe_wall=99.0)
    ch.pcr = 1.3
    ch.ce_wall_strike = 115.0
    _, s, _ = validate_oi_liquidity(110.0, CE, ch, ON, spot=SPOT)
    assert 0.0 <= s <= 100.0


# ── parser ──────────────────────────────────────────────────────────────
def _leg(prev_oi):
    return {"market_data": {"ltp": 3.0, "oi": 1000, "close_price": 3.0, "bid_price": 2.9, "ask_price": 3.1,
                            "prev_oi": prev_oi}}


def test_prev_oi_capture_skips_unusable_values_and_respects_the_band():
    row = {"strike_price": 100.0, "call_options": _leg(800), "put_options": _leg(0)}
    assert uc._strike_prev_oi_fields(row, 100.0) == {"ce_prev_oi": 800.0}        # 0 means "no data"
    assert uc._strike_prev_oi_fields({"strike_price": 100.0, "call_options": _leg(True)}, 100.0) == {}
    assert uc._strike_prev_oi_fields({"strike_price": 140.0, "call_options": _leg(800)}, 100.0) == {}
    assert uc._strike_prev_oi_fields({"strike_price": 140.0, "call_options": _leg(800)}, None) == {"ce_prev_oi": 800.0}
    assert uc._strike_prev_oi_fields({}, 100.0) == {}


def test_index_parser_exposes_prev_oi(monkeypatch):
    chain = [{"strike_price": 100.0, "underlying_spot_price": 100.0,
              "call_options": {**_leg(900), "option_greeks": {}}, "put_options": {**_leg(700), "option_greeks": {}}}]
    monkeypatch.setattr(uc, "_auth_headers", lambda: {"Authorization": "x"})
    monkeypatch.setattr(uc, "is_token_expired", lambda: False)
    monkeypatch.setattr(uc, "_get_option_chain_with_retry", lambda key, expiry: chain)
    out = uc.fetch_oi_resistance("NIFTY", expiry_date="2099-01-01")
    row = out["strike_premiums"][100.0]
    assert row["ce_prev_oi"] == 900.0 and row["pe_prev_oi"] == 700.0 and "ce_close" in row


# ── end to end ──────────────────────────────────────────────────────────
_EXPIRY = (_date.today() + _timedelta(days=14)).isoformat()


def _option_data(price, buildup=False):
    strikes = {}
    base = round(price / 10) * 10
    for i in range(-20, 21):
        k = float(base + i * 10)
        row = {"ce_premium": max(0.3, 1.5 - abs(i) * 0.05), "pe_premium": max(0.3, 1.5 - abs(i) * 0.05),
               "ce_oi": 500_000, "pe_oi": 500_000, "ce_close": 1.45, "pe_close": 1.45}
        if buildup:        # OI +20% day-over-day on a +10% premium move (under the engine's 20% sanity cap)
            row.update({"ce_prev_oi": 416_000, "pe_prev_oi": 416_000,
                        "ce_close": row["ce_premium"] / 1.10, "pe_close": row["pe_premium"] / 1.10})
        strikes[k] = row
    return {"expiry": _EXPIRY, "strike_interval": 10, "strike_premiums": strikes,
            "total_ce_oi": 5_000_000, "total_pe_oi": 5_000_000, "pcr": 1.3,
            "ce_wall_strike": base + 100, "pe_wall_strike": base - 100}


def _scan_row(price):
    return {"Stock": "TESTCO", "CV1_Conviction": 90, "CV1_EntryQuality": 88, "EntryRef": price,
            "T2": price * 1.08, "ATR": price * 0.02, "TrendPhase": "ESTABLISHED", "_rsi": 68, "_vol_ratio": 2.2,
            "_trend_up": True, "_trend_down": False, "_ema_alignment": True, "_above_cloud": True,
            "_trend_structure": True, "PivotDist": 1.0, "EMA20Dist": 3.0, "MoveSince": 2.0, "BarsSince": 2,
            "TrendAge": 25, "EMA Slope": 0.8, "RScomp": 12.0, "ADX": 35}


def _plan(settings, buildup=False):
    close = list(100 * (1.01 ** np.arange(60)))
    return compute_dore_trade_plan(_scan_row(close[-1]), close, _option_data(close[-1], buildup), dte=14,
                                   symbol="TESTCO", market_regime="bullish", settings=settings)


def test_plan_carries_the_strike_oi_read_and_is_json_safe():
    p = _plan(ON, buildup=True)
    assert isinstance(p, OptionTradePlan)
    assert p.strike_oi["build"] == "LONG_BUILDUP" and p.strike_oi["adj"] >= 8.0 - 8.0
    assert set(p.strike_oi) >= {"build", "oi_chg_pct", "prem_chg_pct", "wall", "zone_pcr", "adj"}
    json.dumps(p.to_dict())


def test_disabled_means_no_field_and_the_same_plan_when_there_is_nothing_to_read():
    off, on = _plan(OFF), _plan(ON)                       # no prev_oi in the chain -> nothing to score
    assert off.strike_oi is None and on.strike_oi is not None
    a, b = off.to_dict(), on.to_dict()
    a.pop("strike_oi"), b.pop("strike_oi")
    assert a == b


def test_a_real_signal_moves_the_confidence_score_in_the_expected_direction():
    off, on = _plan(OFF, buildup=True), _plan(ON, buildup=True)
    # long build-up = +8 on the OI-quality sub-score x stock weight 15/100 = +1.2 confidence points
    assert 0.8 <= on.confidence_score - off.confidence_score <= 1.6
    assert any("long buildup" in str(r) for r in on.reasons)
