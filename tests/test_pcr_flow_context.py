from types import SimpleNamespace

from utils.dore_options_engine import (CE, DORE_OPTIONS_DEFAULTS as S, PE, pcr_flow_context,
                                       validate_oi_liquidity)


def _chain(ce=500_000, pe=500_000, pcr=None):
    row = {"ce_oi": ce, "pe_oi": pe, "ce_prev_oi": 500_000, "pe_prev_oi": 500_000}
    return SimpleNamespace(strike_interval=5.0, strike_premiums={k: dict(row) for k in (90, 95, 100, 105, 110)},
                           pcr=pcr, total_ce_oi=5e7, total_pe_oi=5e7, ce_wall_strike=None, pe_wall_strike=None)


def test_put_writing_on_rising_price_confirms_ce_and_opposes_pe():
    ch = _chain(pe=600_000)
    assert pcr_flow_context(100, CE, ch, 1.0, S)["adj"] == 15
    assert pcr_flow_context(100, PE, ch, 1.0, S)["adj"] == -15


def test_call_writing_on_falling_price_confirms_pe():
    assert pcr_flow_context(100, PE, _chain(ce=600_000), -1.0, S)["adj"] == 15


def test_needs_both_price_and_oi_flow():
    assert pcr_flow_context(100, CE, _chain(pe=600_000), None, S)["adj"] == 0
    assert pcr_flow_context(100, CE, _chain(pe=600_000), 0.1, S)["adj"] == 0
    assert pcr_flow_context(100, CE, _chain(), 1.0, S)["adj"] == 0


def test_flow_outweighs_absolute_pcr_level():
    _, against_level, _ = validate_oi_liquidity(100, CE, _chain(pe=600_000, pcr=0.7), S, underlying_chg_pct=1.0)
    _, level_only, _ = validate_oi_liquidity(100, CE, _chain(pcr=1.4), S, underlying_chg_pct=1.0)
    assert against_level > level_only
