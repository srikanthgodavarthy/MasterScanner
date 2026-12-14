import math
from utils.book_greeks import ASSUMES_LABEL, beta_to_index, book_greeks


def test_delta_rupees_per_1pct_nifty_and_label():
    rows = [{"symbol": "TCS", "status": "ACTIVE", "live_delta": 0.5, "live_vega": 2.0, "live_theta": -3.0},
            {"symbol": "INFY", "status": "ACTIVE", "live_delta": -0.4, "live_vega": 1.0, "live_theta": -2.0}]
    r = book_greeks(rows, {"TCS": 4000.0, "INFY": 1500.0}, {"TCS": 0.8}, {"TCS": 175, "INFY": 400})
    assert r["delta_rs_per_1pct_nifty"] == round(0.5 * 175 * 4000 * 0.8 * 0.01 + -0.4 * 400 * 1500 * 1.0 * 0.01, 2)
    assert r["vega_rs_per_iv_pt"] == 2.0 * 175 + 1.0 * 400 and r["theta_rs_per_day"] == -3.0 * 175 - 2.0 * 400
    assert r["beta_defaulted"] == ["INFY"] and r["assumptions"] == ASSUMES_LABEL


def test_missing_delta_is_skipped_not_zeroed():
    r = book_greeks([{"symbol": "TCS", "status": "ACTIVE", "live_delta": None, "live_vega": 2.0}], {"TCS": 4000.0})
    assert r["n_in_delta"] == 0 and r["skipped"] == [{"symbol": "TCS", "why": "no_live_delta"}]
    assert r["vega_rs_per_iv_pt"] == 2.0


def test_default_lot_is_reported():
    r = book_greeks([{"symbol": "TCS", "status": "ACTIVE", "live_delta": 0.5}], {"TCS": 100.0})
    assert r["lot_defaulted"] == ["TCS"]


def test_beta_recovers_known_slope_and_refuses_thin_data():
    idx = [100.0]
    for k in range(120):
        idx.append(idx[-1] * math.exp(0.01 * math.sin(k) + 0.0005))
    stk = [50.0]
    for k in range(1, len(idx)):
        stk.append(stk[-1] * math.exp(1.3 * math.log(idx[k] / idx[k - 1])))
    assert abs(beta_to_index(stk, idx) - 1.3) < 1e-9
    assert beta_to_index(stk[:30], idx[:30]) is None
