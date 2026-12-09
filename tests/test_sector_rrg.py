"""RRG engine: quadrant classification, trail ordering, safe empties."""
import numpy as np
import pandas as pd
import pytest

from utils import sector_rotation as sr

COLS = ["Sector", "RsRatio", "RsMomentum", "Quadrant", "PrevQuadrant",
        "Distance", "HeadingDeg", "StockCount", "Trail"]
N = 320


def _dates(n=N):
    return pd.bdate_range("2025-09-01", periods=n, tz="Asia/Kolkata")   # tz-aware on purpose


def _closes(rets, dates):
    return pd.DataFrame({"close": 100.0 * np.cumprod(1.0 + rets)}, index=dates)


def _fixture():
    d = _dates()
    rng = np.random.default_rng(7)
    bench_ret = 0.0004 + rng.normal(0, 0.003, N)
    ramp = (np.arange(N) / N) ** 2 * 0.006          # excess return accelerating to +/-0.6%/day
    hist = {}
    for sym, sign in (("TCS", 1), ("INFY", 1), ("SUNPHARMA", -1), ("CIPLA", -1)):
        hist[sym] = _closes(bench_ret + sign * ramp + rng.normal(0, 0.0005, N), d)
    nifty = pd.Series(100.0 * np.cumprod(1.0 + bench_ret), index=d)
    df = pd.DataFrame({"Stock": list(hist)})
    return df, hist, nifty


def test_quadrants_and_trail_order():
    df, hist, nifty = _fixture()
    out = sr.compute_sector_rrg(df, history=hist, nifty=nifty, trail_len=6)
    assert list(out.columns) == COLS
    by = out.set_index("Sector")
    assert by.loc["IT", "Quadrant"] == "Leading"
    assert by.loc["Pharma", "Quadrant"] == "Lagging"
    assert by.loc["IT", "StockCount"] == 2
    for trail in out["Trail"]:
        dates = [p["date"] for p in trail]
        assert len(trail) == 6 and dates == sorted(dates)          # oldest -> newest
        assert set(trail[0]) == {"date", "rs_ratio", "rs_momentum"}
    # sorted by quadrant order (Leading before Lagging)
    assert list(out["Sector"]).index("IT") < list(out["Sector"]).index("Pharma")
    last = by.loc["IT", "Trail"][-1]
    assert abs(last["rs_ratio"] - by.loc["IT", "RsRatio"]) < 0.01
    assert abs(last["rs_momentum"] - by.loc["IT", "RsMomentum"]) < 0.01


def test_daily_timeframe_runs():
    df, hist, nifty = _fixture()
    out = sr.compute_sector_rrg(df, history=hist, nifty=nifty, timeframe="D", trail_len=4)
    assert not out.empty and all(len(t) == 4 for t in out["Trail"])


def test_empty_and_short_history_are_safe():
    df, hist, nifty = _fixture()
    for bad in (pd.DataFrame(), None, pd.DataFrame({"X": [1]})):
        out = sr.compute_sector_rrg(bad, history=hist, nifty=nifty)
        assert out.empty and list(out.columns) == COLS
    short = {k: v.iloc[:8] for k, v in hist.items()}                 # < 10 bars -> skipped
    assert sr.compute_sector_rrg(df, history=short, nifty=nifty).empty
    assert sr.compute_sector_rrg(df, history=hist, nifty=nifty.iloc[:15]).empty
    assert sr.compute_sector_rrg(df, history={}, nifty=nifty).empty


def test_quadrant_boundaries():
    q = sr._rrg_quadrant
    assert q(100, 100) == "Leading" and q(100, 99.9) == "Weakening"
    assert q(99.9, 99.9) == "Lagging" and q(99.9, 100) == "Improving"


def test_normalize_date_index():
    idx = pd.to_datetime(["2026-01-02 15:30", "2026-01-01 09:00", "2026-01-02 10:00", None]).tz_localize("Asia/Kolkata")
    s = sr._normalize_date_index(pd.Series([1.0, 2.0, 3.0, 4.0], index=idx))
    assert s.index.tz is None and list(s.index.strftime("%Y-%m-%d")) == ["2026-01-01", "2026-01-02"]
    assert s.iloc[-1] == 3.0                                         # duplicate day keeps last


def test_embed_payload_from_real_rrg_output():
    from utils.rrg_embed import build_rrg_payload, rrg_embed_html
    df, hist, nifty = _fixture()
    out = sr.compute_sector_rrg(df, history=hist, nifty=nifty)
    p = build_rrg_payload(out, {"IT": 0.65}, "W")
    assert [s["name"] for s in p["sectors"]] == list(out["Sector"])           # order preserved
    it = next(s for s in p["sectors"] if s["name"] == "IT")
    assert it["chg"] == 0.65 and len(it["xs"]) == len(it["ys"]) == len(it["dates"]) >= 2
    assert build_rrg_payload(pd.DataFrame(columns=COLS))["sectors"] == []
    assert "No sectors" in rrg_embed_html(build_rrg_payload(pd.DataFrame(columns=COLS)))