"""V3.1 integration: production call paths, fill accounting, portfolio, baseline vs ranked."""
from datetime import datetime, timedelta

import pytest

from test_dore_gamma_blast import _plan
from test_index_scalp import _close, _day, _loader, _series
from utils import dore_options_engine as eng
from utils import index_scalp as sc
from utils import iv_intraday_store
from utils import option_analytics as oa
from utils import option_analytics_live as live
from utils import position_accounting as pa
from utils.option_costs import COST_DEFAULTS

Settings = eng.DoreOptionsSettings


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    iv_intraday_store.reset()
    import utils.nse_calendar as cal
    real, frozen = cal.years_to_expiry, {}
    monkeypatch.setattr(cal, "years_to_expiry", lambda e, *a: frozen.setdefault(str(e), real(e, *a)))
    monkeypatch.setattr(eng, "_now_ist_naive", lambda: datetime(2026, 12, 29, 10, 0))
    monkeypatch.setattr(oa, "years_to_expiry", lambda e, now: 8 / 252)
    yield
    iv_intraday_store.reset()


def _spy(monkeypatch, name):
    calls, real = [], getattr(oa, name)

    def wrapper(*a, **k):
        calls.append((a, k))
        return real(*a, **k)
    monkeypatch.setattr(oa, name, wrapper)
    return calls


# ── P1 holding sessions ───────────────────────────────────────────
@pytest.mark.parametrize("sessions", [1, 2, 3, 5])
def test_dore_call_sites_use_trading_session_hold(monkeypatch, sessions):
    reports, spreads = _spy(monkeypatch, "strike_report"), _spy(monkeypatch, "best_debit_spread")
    _plan(Settings(option_analytics_hold_sessions=sessions, greeks_scenario_hold_days=9.0))
    assert reports and spreads
    for args, _ in reports:
        assert args[7] == pytest.approx(sessions / 252)          # horizon_years
    assert spreads[0][0][7] == pytest.approx(sessions / 252)


def test_calendar_scenario_setting_is_separate():
    assert Settings().greeks_scenario_hold_days == 2.0 and Settings().option_analytics_hold_sessions == 2.0
    a = _plan(Settings(option_analytics_hold_sessions=1))
    b = _plan(Settings(option_analytics_hold_sessions=5))
    assert a.greeks["theta_days"] == pytest.approx(b.greeks["theta_days"], abs=1e-3)


# ── P2 / P5 forecast volatility ───────────────────────────────────
def test_dore_passes_forecast_not_realised_to_valuation(monkeypatch):
    forecasts, reports = _spy(monkeypatch, "forecast_vol"), _spy(monkeypatch, "strike_report")
    an = _plan(Settings()).analytics
    assert forecasts and reports[0][0][8] != reports[0][1]["realised"]
    assert {an["realised_vol"], an["implied_vol"], an["forecast_vol"]} and an["forecast_vol"] != an["realised_vol"]
    rv, atm = an["realised_vol"] / 100, an["atm_iv"] / 100
    assert an["forecast_vol"] == pytest.approx((0.4 * rv * rv + 0.6 * atm * atm) ** 0.5 * 100, abs=0.05)


def test_no_implied_vol_means_no_dore_analytics_rather_than_realised(monkeypatch):
    monkeypatch.setattr(oa, "atm_iv", lambda *a: None)
    assert _plan(Settings()).analytics is None


def _scalp(monkeypatch=None, **over):
    from dataclasses import replace
    td = _day(-4.0, 36)
    return sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(td=td), _close(td),
                             replace(sc.DEFAULT_SETTINGS, **over), 75)


def test_scalp_first_touch_receives_the_forecast(monkeypatch):
    monkeypatch.undo()
    forecasts, touches = _spy(monkeypatch, "forecast_vol"), _spy(monkeypatch, "first_touch")
    an = _scalp()["levels"]["analytics"]
    sigma = touches[0][0][3]
    assert forecasts and sigma * 100 == pytest.approx(an["forecast_vol"], abs=0.01)
    assert an["forecast_vol"] != an["realised_vol"] and an["implied_vol"] > 0


# ── production restrictions ───────────────────────────────────────
def test_scalp_decision_and_ratios_match_the_delta_only_engine(monkeypatch):
    monkeypatch.undo()
    with_model = _scalp()
    monkeypatch.setattr(sc, "_model_projection", lambda *a: (None, None, "off"))
    without = _scalp()
    for k in ("status", "reason", "direction", "since", "time_stop"):
        assert with_model.get(k) == without.get(k)
    a, b = with_model["levels"], without["levels"]
    assert (a["index"], a["rr_gross"], a["rr_net"]) == (b["index"], b["rr_gross"], b["rr_net"])


def test_model_gates_are_off_by_default_and_reject_thin_depth_only_when_on(monkeypatch):
    monkeypatch.undo()
    assert not sc.DEFAULT_SETTINGS.model_gates_enabled and not Settings().enable_greek_strike_ranking
    from dataclasses import replace
    td = _day(-4.0, 36)
    huge = replace(sc.DEFAULT_SETTINGS, order_lots=10_000)
    args = ("NIFTY", _series(td), _series(td), _loader(td=td), _close(td))
    assert sc.evaluate_index(*args, huge, 75)["status"] == "SIGNAL"
    on = sc.evaluate_index(*args, replace(huge, model_gates_enabled=True), 75)
    assert on["status"] == "NO_SIGNAL" and "Execution quality D" in on["reason"]


# ── P4 baseline vs ranked ─────────────────────────────────────────
def _favour(monkeypatch, label):
    real = eng._greek_tier_reports

    def fake(*a):
        out = real(*a)
        for k, r in out.items():
            r.update(ev_pct=50.0 if k == label else -10.0, exec_grade="A")
        return out
    monkeypatch.setattr(eng, "_greek_tier_reports", fake)


DECISION = ("primary", "conservative", "aggressive", "direction", "expiry", "entry_zone", "stop_loss", "target1",
            "target2", "confidence_score", "qualification_score")


def test_disabled_ranking_reproduces_the_original_selection(monkeypatch):
    monkeypatch.setattr(eng, "_greek_tier_reports", lambda *a: {})
    original = _plan(Settings()).to_dict()
    monkeypatch.undo()
    iv_intraday_store.reset()
    baseline = _plan(Settings()).analytics["baseline_label"]
    other = next(k for k in ("Aggressive", "Conservative", "Balanced") if k.lower() != baseline.lower())
    labels = {k.lower(): k for k in _plan(Settings()).analytics["tier_ev_pct"]}
    other = labels[other.lower()]
    _favour(monkeypatch, other)
    iv_intraday_store.reset()
    off = _plan(Settings())
    for key in DECISION:
        assert off.to_dict().get(key) == original.get(key)
    an = off.analytics
    assert an["baseline_label"] == an["actual_label"] == baseline
    assert an["ranked_label"] == other and an["ranked_strike"] != an["baseline_strike"]
    iv_intraday_store.reset()
    on = _plan(Settings(enable_greek_strike_ranking=True))
    assert on.analytics["actual_label"] == other and on.analytics["baseline_label"] == baseline
    assert on.primary.strike == an["ranked_strike"] and on.analytics["ranked_from"] == baseline


# ── P6 fills ──────────────────────────────────────────────────────
T0 = datetime(2026, 12, 29, 10)


def _fill(fid, order, side, qty, price, m=0, pos="p"):
    return {"fill_id": fid, "order_id": order, "position_id": pos, "label": "x", "side": side, "qty": qty,
            "price": float(price), "ref_price": None, "filled_at": T0 + timedelta(minutes=m)}


def test_partial_fills_of_one_order_pay_brokerage_once():
    split = [_fill("1", "A", "BUY", 25, 100), _fill("2", "A", "BUY", 50, 100, 1)]
    one = [_fill("1", "A", "BUY", 75, 100)]
    assert pa.account(split)["charges"] == pytest.approx(pa.account(one)["charges"], abs=0.01)
    two_orders = [_fill("1", "A", "BUY", 25, 100), _fill("2", "B", "BUY", 50, 100, 1)]
    extra = pa.account(two_orders)["charges"] - pa.account(one)["charges"]
    assert extra == pytest.approx(COST_DEFAULTS.brokerage_per_order * (1 + COST_DEFAULTS.gst_pct / 100), abs=0.01)


def test_partial_exit_allocates_entry_costs_to_the_units_sold():
    fills = [_fill("1", "A", "BUY", 150, 100), _fill("2", "B", "SELL", 75, 110, 5)]
    acc = pa.account(fills)
    buy, sell = pa.allocate_charges(fills)
    assert acc["open_qty"] == 75 and acc["open_charges"] == pytest.approx(buy / 2, abs=0.01)
    assert acc["realised_net"] == pytest.approx(750 - buy / 2 - sell, abs=0.01)


def test_duplicates_conflicts_and_oversells():
    held = [_fill("1", "A", "BUY", 75, 100)]
    assert pa.check_new_fill(held, _fill("1", "A", "BUY", 75, 100, 9)) == "duplicate"
    for bad in (_fill("1", "A", "BUY", 75, 101), _fill("2", "A", "SELL", 75, 100),
                _fill("3", "C", "SELL", 100, 100)):
        with pytest.raises(ValueError):
            pa.check_new_fill(held, bad)
    assert pa.derived_fill_id("A", "BUY", 75, 100) == pa.derived_fill_id("A", "BUY", 75, 100.0)
    assert pa.slippage_pct(dict(_fill("1", "A", "BUY", 75, 101), ref_price=100.0)) == pytest.approx(1.0)
    assert pa.slippage_pct(dict(_fill("1", "A", "SELL", 75, 99), ref_price=100.0)) == pytest.approx(1.0)


# ── P3 portfolio ──────────────────────────────────────────────────
def _row(key="k", status="ACTIVE"):
    return {"symbol": "NIFTY", "strike": 25000, "direction": "CE", "status": status, "contract_key": key,
            "live_delta": 0.5, "live_theta": -10.0, "live_vega": 8.0}


def _book(rows, filled):
    return live.portfolio(rows, [], {"NIFTY": 25000.0}, {"NIFTY": 75}, filled)


def test_no_fills_means_no_position():
    out = _book([_row()], {})
    assert out["n_plans"] == 0 and out["theta_rs_per_day"] == 0 and out["unfilled"] == ["NIFTY 25000 CE"]


@pytest.mark.parametrize("fills,units", [
    ([("BUY", 25)], 25), ([("BUY", 75), ("BUY", 75)], 150), ([("BUY", 150), ("SELL", 50)], 100),
    ([("BUY", 75), ("SELL", 75)], 0)])
def test_portfolio_uses_the_open_filled_quantity(fills, units):
    rows = [_fill(str(i), str(i), side, q, 100, i, "k") for i, (side, q) in enumerate(fills)]
    out = _book([_row()], {"k": pa.account(rows)["open_qty"]})
    assert out["theta_rs_per_day"] == -10.0 * units and out["unfilled"] == []
    assert out["n_plans"] == (1 if units else 0)
    if units:
        assert out["positions"][0]["Lots"] == round(units / 75, 2)


def test_filled_but_inactive_counts_and_unknown_positions_are_reported():
    out = _book([_row(status="WAITING")], {"k": 75, "gone": 50})
    assert out["n_plans"] == 1 and out["unpriced"] == ["gone"]


def test_forecast_vol_is_described_as_an_untuned_blend():
    an = _plan(Settings()).analytics
    assert oa.describe_forecast(an) == "untuned blend 40% realised / 60% implied"
    assert oa.describe_forecast({"vol_source": "implied_only"}).startswith("implied only")
    one, five = (oa.forecast_vol(0.1, 0.14, 8 / 252, oa.VolForecastConfig(horizon_sessions=h)) for h in (1, 5))
    assert one["sigma"] == five["sigma"]                      # the stated limitation: horizon does not move it
