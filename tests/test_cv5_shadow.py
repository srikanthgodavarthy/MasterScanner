"""CV5 shadow: bounded, causal, and inert unless enabled."""
import numpy as np
import pandas as pd

from utils.cv5_shadow import compute_cv5
from utils.scoring_core import ScoringParams, build_indicators, compute_bar


def _data(n=600, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.001, 0.018, n))), idx)
    df = pd.DataFrame({"open": c.shift(1).fillna(c.iloc[0]), "high": c * 1.012,
                       "low": c * 0.988, "close": c,
                       "volume": rng.integers(5e5, 3e6, n).astype(float)}, idx)
    nifty = pd.Series(18000 * np.exp(np.cumsum(rng.normal(0.0004, 0.009, n))), idx)
    return df, nifty


def _score(df, nifty, i):
    p = ScoringParams()
    ia = build_indicators(df, nifty, p)
    return compute_cv5(ia, i, compute_bar(ia, i, p), swing_label="HH", pvt_lb=p.pvt_lb)


def test_scores_bounded():
    for seed in range(5):
        out = _score(*_data(seed=seed), i=-1)
        for k, v in out.items():
            if k not in ("cv5_room_r", "cv5_deterioration"):
                assert 0 <= v <= 100, (k, v)


def test_no_lookahead():
    df, nifty = _data()
    for i in (300, 420, 550):
        assert _score(df, nifty, i) == _score(df.iloc[: i + 1], nifty.iloc[: i + 1], -1)


def test_table_renders():
    from utils.cv5_table import cv5_table_html
    row = {"Stock": "A<B", "CV1_Leadership": 70, "CV1_Conviction": 60, "CV1_EntryQuality": 60,
           **_score(*_data(), i=-1)}
    html = cv5_table_html(pd.DataFrame([row]))
    assert "A&lt;B" in html and "CV5 values" not in html
    assert "Run a new scan" in cv5_table_html(pd.DataFrame([{"Stock": "A"}]))


def test_recent_swing_high_is_resistance():
    """A peak 8 bars old is not yet a 20-bar pivot but must cap the room."""
    from utils.cv5_shadow import _inputs
    df, nifty = _data()
    df = df.iloc[:400].copy()
    last = df["close"].iloc[-1]
    peak = df["high"].iloc[-60:].max() * 1.05
    df.iloc[-9, df.columns.get_loc("high")] = peak
    p = ScoringParams()
    ia = build_indicators(df, nifty.iloc[:400], p)
    x = _inputs(ia, -1, compute_bar(ia, -1, p), p.pvt_lb)
    assert x["room_atr"] is not None
    assert last + x["room_atr"] * x["atr"] <= peak * 1.0001


def test_short_term_rs_ignores_composite():
    from dataclasses import replace
    from utils.cv5_shadow import _inputs, _leadership
    df, nifty = _data()
    p = ScoringParams()
    ia = build_indicators(df, nifty, p)
    r = compute_bar(ia, -1, p)
    x = _inputs(ia, -1, r, p.pvt_lb)
    a = _leadership(replace(r, rs_val=-1.0), x, None)["rs"]
    b = _leadership(replace(r, rs_val=1.0), x, None)["rs"]
    assert a == b


def _inputs_for(df, nifty):
    from utils.cv5_shadow import _inputs
    p = ScoringParams()
    ia = build_indicators(df, nifty, p)
    r = compute_bar(ia, -1, p)
    return _inputs(ia, -1, r, p.pvt_lb), r


def _drift_up(dip_bars_ago=None, n=200):
    """Steady rise, so there are no swing lows except an optional injected dip.
    A spike 60 bars back supplies resistance, needed to recover risk from room_r."""
    idx = pd.bdate_range("2022-01-03", periods=n)
    c = pd.Series(100 + 0.1 * np.arange(n), idx)
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c,
                       "volume": 1e6}, idx)
    df.iloc[-61, df.columns.get_loc("high")] = 130.0
    if dip_bars_ago is not None:
        df.iloc[-1 - dip_bars_ago, df.columns.get_loc("low")] = 117.5
    return df, pd.Series(18000.0, idx)


def _stop_and_risk(x):
    risk = x["room_atr"] * x["atr"] / x["room_r"]
    return x["close"] - risk, risk


def test_recent_swing_low_sets_support_stop_and_risk():
    """A low 8 bars old is not yet a 20-bar pivot but must anchor the stop."""
    base, _ = _inputs_for(*_drift_up())
    assert base["support_atr"] is None
    base_stop, base_risk = _stop_and_risk(base)
    assert np.isclose(base_stop, base["close"] - 2 * base["atr"])  # ATR fallback

    x, _ = _inputs_for(*_drift_up(dip_bars_ago=8))
    assert np.isclose(x["close"] - x["support_atr"] * x["atr"], 117.5)
    stop, risk = _stop_and_risk(x)
    assert np.isclose(stop, 117.5 - 0.25 * x["atr"])
    assert np.isclose(risk, x["close"] - stop)
    assert risk < base_risk
    assert x["room_r"] > base["room_r"]


def test_unconfirmed_low_is_not_support():
    """Only 3 later bars: fewer than the 5 needed to confirm the swing."""
    x, _ = _inputs_for(*_drift_up(dip_bars_ago=3))
    assert x["support_atr"] is None
    stop, _ = _stop_and_risk(x)
    assert np.isclose(stop, x["close"] - 2 * x["atr"])


def test_rs5_matches_manual_nifty_relative_return():
    from dataclasses import replace
    from utils.cv5_shadow import _leadership
    idx = pd.bdate_range("2022-01-03", periods=100)
    c = pd.Series(200.0, idx)
    nifty = pd.Series(20000.0, idx)
    # Last six bars. Bars 4 and 6 back differ, so an off-by-one window fails.
    c.iloc[-7:] = [150, 200, 230, 190, 220, 205, 210]
    nifty.iloc[-7:] = [19000, 20000, 20100, 19900, 20200, 20300, 20400]
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99,
                       "close": c, "volume": 1e6}, idx)
    x, r = _inputs_for(df, nifty)

    # Stock +5%, Nifty +2%, relative return 1.05 / 1.02 - 1 = +2.941176%.
    expected = (210 / 200) / (20400 / 20000) - 1
    assert np.isclose(expected, 0.02941176470588)
    # Tolerance allows for Nifty being held as float32 in the indicator arrays.
    assert np.isclose(x["rs5"], expected, rtol=0, atol=1e-6)

    # Isolate the 5-bar term: mid = 2, short (0.3 * rs5 > 0) = 3, consistency = 2.5.
    flat = replace(r, rs1=0.0, rs3=0.0, rs6=0.0)
    assert _leadership(flat, x, None)["rs"] == 7.5
    # With rs5 at zero: mid = 2, short = 1, consistency = 0.
    assert _leadership(flat, {**x, "rs5": 0.0}, None)["rs"] == 3


def test_every_table_header_has_hover_text():
    from utils.cv5_table import _GROUPS, _TIPS, _TOTALS, cv5_table_html
    keys = {n for n, _, _ in _TOTALS} | {c for _, _, cols in _GROUPS for c, _, _ in cols}
    assert set(_TIPS) == keys
    out = cv5_table_html(pd.DataFrame([{"Stock": "X", "cv5_leadership": 70}]))
    assert out.count("title=") == len(keys)
    assert "&#10;" in out
