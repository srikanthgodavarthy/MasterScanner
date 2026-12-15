"""Strike-level PCR frozen at mint (2026-12-14): shown in the Active Plans 'Strike PCR' column."""
import utils.supabase_client as sb
from utils.dore_options_persistence import DoreOptionsPlan, DoreOptionsPlanStatus as S, _zone_pcr_from_row


def test_zone_pcr_read_from_primary_strike_context():
    assert _zone_pcr_from_row({"strike_oi": {"zone_pcr": 0.63, "adj": 0.0}}) == 0.63


def test_zone_pcr_none_when_absent_or_bad():
    for bad in (None, {}, "x", {"strike_oi": None}, {"strike_oi": {}}, {"strike_oi": {"zone_pcr": None}},
                {"strike_oi": {"zone_pcr": float("nan")}}, {"strike_oi": {"zone_pcr": -1}},
                {"strike_oi": {"zone_pcr": True}}):
        assert _zone_pcr_from_row(bad) is None


def test_chain_pcr_is_not_used_as_a_fallback():
    # the column must never silently show the chain-wide measure
    assert _zone_pcr_from_row({"pcr": 0.63, "strike_oi": None}) is None


def test_db_dict_migration_and_loader_round_trip():
    p = DoreOptionsPlan(plan_id="p", symbol="HDFCLIFE", direction="CE", strike=645.0,
                        status=S.ACTIVE, pcr_at_mint=0.63, zone_pcr_at_mint=0.41)
    d = p.to_db_dict()
    assert d["zone_pcr_at_mint"] == 0.41 and d["pcr_at_mint"] == 0.63   # chain PCR still stored
    assert "zone_pcr_at_mint" in sb._DORE_ZONE_PCR_OPTIONAL_COLUMNS
    assert "ADD COLUMN IF NOT EXISTS zone_pcr_at_mint" in sb.DORE_OPTIONS_PLANS_ZONE_PCR_MIGRATION_SQL
    d.update(plan_id="p", symbol="HDFCLIFE", direction="CE", strike=645.0, status="ACTIVE")
    assert sb._dore_options_plan_from_row(d).zone_pcr_at_mint == 0.41
