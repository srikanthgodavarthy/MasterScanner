"""POP is breakeven-based and shared by engine + live refresh; probabilities
follow the final strike; futures-based structure levels are in spot terms."""
import pytest

from utils import dore_live_state
from utils.dore_options_engine import compute_dore_trade_plan, OptionTradePlan, DoreOptionsSettings
from utils.dore_options_scan import _futures_basis
from utils.option_pop import breakeven_pop, probability_itm


def test_atm_pop_is_below_half_because_premium_must_be_recovered():
    pop = breakeven_pop(1000, 1000, 30, True, iv_pct=30, years=30 / 365)
    assert 30 < pop < 40


def test_pop_falls_as_premium_rises_and_works_for_puts():
    for is_call in (True, False):
        cheap = breakeven_pop(1000, 1000, 10, is_call, iv_pct=30, years=0.08)
        dear = breakeven_pop(1000, 1000, 50, is_call, iv_pct=30, years=0.08)
        assert cheap > dear


def test_pop_is_none_without_premium_or_volatility():
    assert breakeven_pop(1000, 1000, None, True, iv_pct=30, years=0.1) is None
    assert breakeven_pop(1000, 1000, 10, True) is None


def test_itm_probability_is_signed():
    assert probability_itm(1000, 950, True, 50) > 50 > probability_itm(1000, 1050, True, 50)
    assert probability_itm(1000, 1050, False, 50) > 50 > probability_itm(1000, 950, False, 50)


def test_live_refresh_matches_the_shared_formula(monkeypatch):
    monkeypatch.setattr(dore_live_state, "years_to_expiry", lambda e: 0.08)
    plan = {"direction": "CE", "expiry": "x", "primary": {"strike": 1000}, "pop_iv": 30,
            "expected_move": 80, "probability_of_profit": 99}
    live = dore_live_state._live_quote_for_plan(plan, {"ltp": 30}, 1000)
    assert live["probability_of_profit"] == breakeven_pop(1000, 1000, 30, True, iv_pct=30, years=0.08)


def test_futures_basis_uses_latest_common_date():
    pd = pytest.importorskip("pandas")
    spot = pd.DataFrame({"close": [100.0, 101.0]}, index=pd.to_datetime(["2026-12-08", "2026-12-09"]))
    fut = pd.DataFrame({"close": [102.0, 103.5, 110.0]},
                       index=pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10"]))
    assert _futures_basis(spot, fut) == pytest.approx(2.5)


def _bars(offset=0.0):
    close = [800 + i * 1.5 + (8 if i % 11 < 5 else -8) for i in range(90)]
    opens = [close[0]] + close[:-1]
    high = [max(o, c) + 4 for o, c in zip(opens, close)]
    low = [min(o, c) - 4 for o, c in zip(opens, close)]
    return [[v + offset for v in s] for s in (opens, high, low, close)]


def _plan(fut_offset=None, **settings):
    o, h, l, c = _bars()
    spot = c[-1]
    strikes = {k: {"ce_premium": max(spot - k, 0) + 20, "pe_premium": max(k - spot, 0) + 20,
                   "ce_close": max(spot - k, 0) + 20, "pe_close": max(k - spot, 0) + 20,
                   "ce_oi": 500_000, "pe_oi": 500_000} for k in range(600, 1301, 10)}
    chain = {"expiry": "2026-12-29", "strike_interval": 10, "strike_premiums": strikes,
             "total_ce_oi": 5e6, "total_pe_oi": 5e6, "pcr": 1.2, "ce_iv": 30, "pe_iv": 30}
    kwargs = {}
    if fut_offset is not None:
        fo, fh, fl, fc = _bars(fut_offset)
        kwargs = dict(futures_open_prices=fo, futures_high_prices=fh, futures_low_prices=fl, futures_close_prices=fc)
    row = {"Symbol": "TEST", "CurrentPrice": spot, "ATR": 18, "T2": spot * 1.05, "RSI": 62}
    return compute_dore_trade_plan(row, c, chain, dte=12, symbol="TEST", high_prices=h, low_prices=l,
                                   open_prices=o, settings=DoreOptionsSettings(**settings), **kwargs)


@pytest.mark.parametrize("basis", [0.0, 1.5, -1.5])
def test_futures_basis_does_not_move_structure_levels(basis):
    from test_dore_structural_wiring import _base_row, _bull_ob_ohlc, _option_data_for
    o, h, l, c, _ = _bull_ob_ohlc(n=60)
    shift = lambda series: [v + basis for v in series]
    settings = DoreOptionsSettings(min_structural_rr=0, enable_structural_anchor_distance_cap=False)
    common = dict(dte=14, symbol="TESTCO", market_regime="bullish", settings=settings,
                  high_prices=h, low_prices=l, open_prices=o)
    row = _base_row(c[-1])
    spot_only = compute_dore_trade_plan(row, c, _option_data_for(c[-1]), **common)
    with_fut = compute_dore_trade_plan(
        row, c, _option_data_for(c[-1]), futures_open_prices=shift(o), futures_high_prices=shift(h),
        futures_low_prices=shift(l), futures_close_prices=shift(c), **common)
    assert spot_only.ob_proximal is not None and with_fut.structural_data_source == "Futures"
    for name in ("ob_proximal", "ob_distal", "structural_target_price", "structural_invalidation_level"):
        assert getattr(with_fut, name) == pytest.approx(getattr(spot_only, name))


def test_every_tier_pop_matches_its_own_strike_and_premium():
    plan = _plan(min_structural_rr=0)
    assert isinstance(plan, OptionTradePlan), plan
    from utils.nse_calendar import years_to_expiry
    for cand in (plan.primary, plan.conservative, plan.aggressive):
        assert cand.probability_of_profit == breakeven_pop(
            plan.current_price, cand.strike, cand.premium, plan.direction == "CE",
            iv_pct=cand.pop_iv, years=years_to_expiry("2026-12-29"))


# ── R:R follows the plan's own exits ─────────────────────────────────────────
def test_exit_risk_reward_uses_stop_and_target2_premiums():
    from utils.dore_options_engine import _exit_risk_reward
    assert _exit_risk_reward(100.0, 70.0, 160.0) == 2.0          # (160-100)/(100-70)
    assert _exit_risk_reward(100.0, 100.0, 160.0) is None        # no risk -> undefined
    assert _exit_risk_reward(None, 70.0, 160.0) is None
    assert _exit_risk_reward(100.0, 70.0, 90.0) == 0.0           # capped target below entry -> no reward


def test_live_current_risk_reward_is_measured_to_target2():
    from utils.dore_live_state import _live_quote_for_plan
    plan = {"symbol": "TESTCO", "direction": "CE", "strike": 100.0, "expiry": "2099-01-01",
            "stop_loss": 7.0, "target1": 13.0, "target2": 16.0, "entry_zone": [9.5, 10.5]}
    out = _live_quote_for_plan(plan, {"ltp": 10.0}, 100.0)
    assert out["current_risk_reward"] == 2.0                      # (16-10)/(10-7), not (13-10)/(10-7)
