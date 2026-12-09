"""[2026-12-08] Leadership's Market/Sector component scores WEEKLY SECTOR STRENGTH (not rs_vs_sector twice)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

from utils import conviction_score_v1 as cv
from utils.scoring_core import BarResult, ScoringParams, build_indicators, compute_bar
from utils.sector_weekly import strength_from_rrg, weekly_sector_rrg_daily


def _market(n=420, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    nifty = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n))), index=idx)
    return idx, nifty


# ── the weekly series ───────────────────────────────────────────────────────
def test_steady_outperformer_scores_high_and_underperformer_low():
    idx, nifty = _market()
    up = nifty * np.exp(np.linspace(0, 0.30, len(idx)))
    dn = nifty * np.exp(np.linspace(0, -0.30, len(idx)))
    w_up, w_dn = weekly_sector_rrg_daily(up, nifty).dropna().iloc[-1], weekly_sector_rrg_daily(dn, nifty).dropna().iloc[-1]
    assert strength_from_rrg(w_up.rr, w_up.rm) > 65 > 40 > strength_from_rrg(w_dn.rr, w_dn.rm)


def test_weekly_series_is_causal_future_data_cannot_change_the_past():
    idx, nifty = _market()
    rng = np.random.default_rng(5)
    sector = nifty * np.exp(np.cumsum(rng.normal(0.0002, 0.004, len(idx))))
    full = weekly_sector_rrg_daily(sector, nifty)
    cut = 300
    part = weekly_sector_rrg_daily(sector.iloc[:cut], nifty.iloc[:cut])
    a, b = full.iloc[:cut].dropna(), part.dropna()
    common = a.index.intersection(b.index)
    # every daily bar the truncated run could see is identical -> nothing from later weeks leaked backwards
    assert len(common) > 100
    assert np.allclose(a.loc[common].values, b.loc[common].values, equal_nan=True)


def test_value_is_constant_within_a_week_and_changes_only_on_new_week():
    idx, nifty = _market()
    sector = nifty * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.005, len(idx))))
    w = weekly_sector_rrg_daily(sector, nifty).dropna()
    wk = w.groupby(w.index.to_period("W-FRI")).rr.nunique()
    assert (wk.iloc[1:-1] <= 2).all()          # a week sees at most 2 distinct values (Friday's close updates it)


def test_unavailable_when_missing_or_too_short():
    idx, nifty = _market(60)
    assert weekly_sector_rrg_daily(None, nifty) is None and weekly_sector_rrg_daily(nifty, None) is None
    assert weekly_sector_rrg_daily(nifty * 1.1, nifty) is None                  # < 12 weeks of history
    assert np.isnan(strength_from_rrg(float("nan"), 100))
    assert strength_from_rrg(100, 100) == 50.0 and strength_from_rrg(120, 120) == 100.0 and strength_from_rrg(80, 80) == 0.0


# ── Leadership component ─────────────────────────────────────────────────────
def _r(**kw):
    r = BarResult()
    r.rs_composite, r.rs_consistency = 0.05, 0.6
    r.rs_sector_available, r.rs_vs_sector = True, 0.0
    r.sector_weekly_available, r.sector_weekly_strength = True, 70.0
    r.trend_up = r.ema_alignment = True
    r.adx_val, r.trend_age_bars, r.vol_ratio_5d_avg = 28, 30, 1.3
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def _mkt(r, settings=None):
    return cv._leadership_v4(r, settings=settings)[1]["ls_market_sector_leadership"]


def test_ladder_pays_8_5_2_0_on_weekly_strength():
    k = cv.cv4_weight_profile(None)["k_ls"]
    pts = [_mkt(_r(sector_weekly_strength=s)) for s in (90, 65, 64.9, 50, 49.9, 40, 39.9, 0)]
    assert pts == [round(8 * k), round(8 * k), round(5 * k), round(5 * k), round(2 * k), round(2 * k), 0, 0]


def test_one_variable_is_no_longer_scored_twice():
    base = _r(sector_weekly_strength=70, rs_vs_sector=-0.2)
    better = _r(sector_weekly_strength=70, rs_vs_sector=+0.2)
    ls_b, subs_b = cv._leadership_v4(base)
    ls_g, subs_g = cv._leadership_v4(better)
    assert subs_b["ls_market_sector_leadership"] == subs_g["ls_market_sector_leadership"]   # sector component ignores it
    assert subs_g["ls_relative_strength"] > subs_b["ls_relative_strength"]                  # rs_sector (10) still counts


def test_weekly_strength_moves_only_the_market_sector_component():
    lo, hi = _r(sector_weekly_strength=20), _r(sector_weekly_strength=80)
    s_lo, s_hi = cv._leadership_v4(lo)[1], cv._leadership_v4(hi)[1]
    diff = {k: s_hi[k] - s_lo[k] for k in s_hi if s_hi[k] != s_lo[k]}
    assert list(diff) == ["ls_market_sector_leadership"] and diff["ls_market_sector_leadership"] > 0


def test_fallbacks_legacy_switch_and_missing_credit():
    k = cv.cv4_weight_profile(None)["k_ls"]
    # weekly unavailable but stock-vs-sector available -> old ladder
    assert _mkt(_r(sector_weekly_available=False, rs_vs_sector=0.06)) == round(8 * k)
    assert _mkt(_r(sector_weekly_available=False, rs_vs_sector=0.0)) == round(5 * k)
    # legacy switch restores the old ladder even when weekly data exists
    legacy = {"cv4_legacy_ls_market_sector": True}
    assert _mkt(_r(sector_weekly_strength=95, rs_vs_sector=-0.2), legacy) == 0
    assert _mkt(_r(sector_weekly_strength=5, rs_vs_sector=0.2), legacy) == round(8 * k)
    # nothing available -> the documented missing-data credit
    miss = _mkt(_r(sector_weekly_available=False, rs_sector_available=False))
    assert miss == round(cv.SECTOR_MISSING_MKT_PTS_DEFAULT * k)


def test_budget_and_scale_are_unchanged():
    assert cv.WEEKLY_SECTOR_STRENGTH_LADDER[0][1] == 8                 # 15 nominal - 7 moved to Conviction
    assert cv.CV4_LEGACY_DEFAULTS["cv4_legacy_ls_market_sector"] is False
    from utils.settings_defaults import DEFAULTS
    assert DEFAULTS["cv4_legacy_ls_market_sector"] is False


# ── end to end through build_indicators / compute_bar ────────────────────────
def test_end_to_end_bar_carries_weekly_sector_strength():
    idx, nifty = _market(520)
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0006, 0.014, len(idx))))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                       "volume": rng.integers(8e5, 3e6, len(idx)).astype(float)}, index=idx)
    sector = nifty * np.exp(np.linspace(0, 0.35, len(idx)))              # a sector that keeps beating Nifty
    params = ScoringParams()
    ia = build_indicators(df, nifty, params, sector_series=sector)
    r = compute_bar(ia, len(df) - 1, params)
    assert r is not None and r.sector_weekly_available and r.sector_weekly_strength > 55
    ia_none = build_indicators(df, nifty, params)
    r2 = compute_bar(ia_none, len(df) - 1, params)
    assert r2 is not None and not r2.sector_weekly_available and r2.sector_weekly_strength == 50.0
    assert ia._sector_w_rr is not None and ia_none._sector_w_rr is None
