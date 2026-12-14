"""Live position Greeks on the plan row (2026-12-14): entry set frozen at the ACTIVE
transition, live set refreshed each cycle, gate inputs frozen at mint."""
import utils.supabase_client as sb
from utils.dore_options_persistence import (
    DoreOptionsPlan, DoreOptionsPlanStatus as S, _apply_live_greeks, _gate_inputs_at_mint,
)

GOOD = {"delta": 0.45, "gamma": 0.004, "theta": -3.2, "vega": 1.9, "iv": 24.0}


def _plan(**kw):
    return DoreOptionsPlan(plan_id="p", symbol="TCS", direction="CE", strike=4000.0,
                           status=S.ACTIVE, **kw)


def test_entry_set_frozen_at_activation_and_live_set_refreshed():
    p = _plan()
    _apply_live_greeks(p, {"live_greeks": GOOD}, 40.0, just_activated=True)
    assert (p.delta_at_entry, p.vega_at_entry, p.iv_at_entry) == (0.45, 1.9, 24.0)
    assert p.greeks_entry_at and p.greeks_entry_check == ""
    later = dict(GOOD, delta=0.62, iv=27.0)
    _apply_live_greeks(p, {"live_greeks": later}, 55.0, just_activated=False)
    assert p.delta_at_entry == 0.45 and p.iv_at_entry == 24.0     # entry set never moves
    assert p.live_delta == 0.62 and p.live_iv == 27.0             # live set follows


def test_bad_read_is_withheld_with_reason_not_stored():
    p = _plan()
    _apply_live_greeks(p, {"live_greeks": dict(GOOD, delta=-0.4)}, 40.0, just_activated=True)
    assert p.delta_at_entry is None and p.live_delta is None
    assert p.greeks_entry_check == "delta_sign"


def test_missing_greeks_at_activation_then_late_fill_is_timestamped():
    p = _plan()
    _apply_live_greeks(p, {}, 40.0, just_activated=True)
    assert p.delta_at_entry is None and p.greeks_entry_check == "no_live_greeks"
    _apply_live_greeks(p, {"live_greeks": GOOD}, 41.0, just_activated=False)
    assert p.delta_at_entry == 0.45 and p.greeks_entry_at


def test_gate_inputs_frozen_at_mint():
    row = {"expected_move": 50.0, "current_price": 4000.0, "direction": "CE",
           "greeks": {"ok": True, "theta_verified": True, "theta": -3.2, "gamma": 0.004, "delta": 0.45,
                      "vega": 1.9, "iv": 24.0, "be_sigma": 0.62, "t1_sigma_req": 1.4}}
    out = _gate_inputs_at_mint(row)
    assert out["greeks_delta_at_mint"] == 0.45 and out["greeks_vega_at_mint"] == 1.9
    assert out["greeks_iv_at_mint"] == 24.0
    assert out["greeks_be_sigma_at_mint"] == 0.62 and out["greeks_t1_sigma_req_at_mint"] == 1.4


def test_all_new_columns_in_db_dict_and_migration():
    d = _plan().to_db_dict()
    for c in sb._DORE_LIVE_GREEKS_OPTIONAL_COLUMNS:
        assert c in d, c
        assert f"ADD COLUMN IF NOT EXISTS {c} " in sb.DORE_OPTIONS_PLANS_LIVE_GREEKS_MIGRATION_SQL, c
    assert sb.DORE_OPTIONS_PLANS_LIVE_GREEKS_MIGRATION_SQL.count("ADD COLUMN IF NOT EXISTS") == \
        len(sb._DORE_LIVE_GREEKS_OPTIONAL_COLUMNS)


def test_row_loader_round_trips_new_fields():
    d = _plan(delta_at_entry=0.45, live_iv=26.0, greeks_entry_check="").to_db_dict()
    d.update(plan_id="p", symbol="TCS", direction="CE", strike=4000.0, status="ACTIVE")
    back = sb._dore_options_plan_from_row(d)
    assert back.delta_at_entry == 0.45 and back.live_iv == 26.0


def test_gate_inputs_blank_on_bad_input():
    for bad in (None, {}, "x", {"greeks": {"ok": False}}, {"greeks": {"ok": True, "delta": float("nan")}}):
        assert all(v is None for v in _gate_inputs_at_mint(bad).values())
