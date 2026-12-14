"""A missing-column error must drop only the optional group it names. Postgres appends a quoted
slice of the SQL to the message, which names neighbouring columns; matching on the whole text
dropped the (already migrated) shadow group whenever the newest group was missing."""
import utils.supabase_client as sb
from utils.dore_options_persistence import DoreOptionsPlan, DoreOptionsPlanStatus as S, _gate_inputs_at_mint


def test_only_the_named_group_is_dropped(monkeypatch):
    new = set(sb._DORE_LIVE_GREEKS_OPTIONAL_COLUMNS)
    written = []

    def fake_upsert(table, rows, conflict_cols):
        if any(new & set(r) for r in rows):
            raise Exception('column "greeks_delta_at_mint" of relation "dore_options_plans" does not exist\n'
                            'LINE 1: ...shadow_sl_at, shadow_t1_at, shadow_t2_at, greeks_delta_at_mint...')
        written.extend(rows)

    monkeypatch.setattr(sb.db, "is_available", lambda: True)
    monkeypatch.setattr(sb.db, "upsert_rows", fake_upsert)
    d = DoreOptionsPlan(plan_id="p", symbol="TCS", direction="CE", strike=1.0, status=S.ACTIVE,
                        mint_premium=50.0).to_db_dict()
    assert sb.upsert_dore_options_plans_batch([d]) is True
    assert written[0]["mint_premium"] == 50.0 and "shadow_t1_at" in written[0]
    assert not (new & set(written[0]))


def test_gate_inputs_outside_column_range_are_blanked():
    row = {"greeks": {"ok": True, "delta": 0.4, "be_sigma": 2.5e6, "t1_sigma_req": float("inf")}}
    out = _gate_inputs_at_mint(row)
    assert out["greeks_delta_at_mint"] == 0.4
    assert out["greeks_be_sigma_at_mint"] is None and out["greeks_t1_sigma_req_at_mint"] is None
