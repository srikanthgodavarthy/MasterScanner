"""[2026-12-10] 3-point daily direction: a mid-week sector spike / collapse reaches Leadership within the week."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

from utils import conviction_score_v1 as cv
from utils.scoring_core import BarResult, ScoringParams, build_indicators, compute_bar
from utils.sector_weekly import (DIR_MIN_NET, DIR_PTS, daily_sector_trail, sector_direction_daily,
                                 weekly_sector_rrg_daily)


def _market(n=300, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    nifty = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.006, n))), index=idx)
    return idx, nifty


def _sector(nifty, spike_at, per_day, days=6, seed=2, noise=0.0015):
    """Sector tracks Nifty with noise, then out/under-performs by `per_day` log-return for `days` bars."""
    rng = np.random.default_rng(seed)
    drift = rng.normal(0, noise, len(nifty))
    drift[spike_at:spike_at + days] += per_day
    return nifty * np.exp(np.cumsum(drift))


def _at(df, date):
    return df.loc[date]


# ── the series ───────────────────────────────────────────────────────────────
def test_spike_inside_a_week_flips_direction_while_weekly_value_does_not_move():
    idx, nifty = _market()
    start = next(i for i in range(200, 260) if idx[i].weekday() == 1)          # a Tuesday: spike starts mid-week
    sector = _sector(nifty, start, +0.012)
    wk = weekly_sector_rrg_daily(sector, nifty)
    d = sector_direction_daily(sector, nifty)
    tue_to_thu = [idx[start + k] for k in range(3)]
    # the weekly point cannot move Tue..Thu (it updates when Friday closes)...
    assert wk.loc[tue_to_thu, "rr"].nunique() == 1
    # ...yet by Thursday the three completed daily points (Mon, Tue, Wed) already show the sector rising
    thu = idx[start + 2]
    assert int(d.loc[thu, "dir"]) == 1 and d.loc[thu, "net"] >= DIR_MIN_NET
    assert int(d.loc[idx[start], "dir"]) != 1                                  # before the move there is nothing to react to


def test_collapse_gives_negative_direction_and_noise_is_mostly_flat():
    idx, nifty = _market()
    start = next(i for i in range(200, 260) if idx[i].weekday() == 1)
    down = sector_direction_daily(_sector(nifty, start, -0.012), nifty)
    assert {int(down.loc[idx[start + k], "dir"]) for k in (1, 2)} == {-1}      # Wed and Thu of the collapse week
    flat = []
    for seed in range(6):                                     # pure noise: three-point agreement fires on ~13% of days
        quiet = sector_direction_daily(_sector(nifty, 10_000, 0.0, seed=seed), nifty)
        flat.append((quiet[quiet["ok"]]["dir"] == 0).mean())
    assert 0.75 < float(np.mean(flat)) < 0.97


def test_direction_is_one_bar_lagged_and_causal():
    idx, nifty = _market()
    sector = _sector(nifty, 220, +0.01)
    full = sector_direction_daily(sector, nifty)
    # 1) a bar never sees its own close: wrecking the last bar's sector value changes nothing at that bar
    bent = sector.copy(); bent.iloc[-1] *= 3.0
    assert int(sector_direction_daily(bent, nifty)["dir"].iloc[-1]) == int(full["dir"].iloc[-1])
    # 2) future data can't change the past: a truncated run matches the full run bar for bar
    cut = 250
    part = sector_direction_daily(sector.iloc[:cut], nifty.iloc[:cut])
    assert (part["dir"].values == full["dir"].values[:cut]).all()
    assert np.allclose(part["net"].values, full["net"].values[:cut])


def test_unavailable_when_inputs_missing_or_history_too_short():
    idx, nifty = _market(30)
    assert sector_direction_daily(None, nifty) is None and daily_sector_trail(nifty, None) is None
    assert sector_direction_daily(nifty * 1.05, nifty) is None                     # not enough bars for the z-scores


# ── Leadership ladder ────────────────────────────────────────────────────────
def _r(strength, direction=None, **kw):
    r = BarResult()
    r.rs_composite, r.rs_consistency = 0.05, 0.6
    r.rs_sector_available, r.rs_vs_sector = True, 0.0
    r.sector_weekly_available, r.sector_weekly_strength = True, strength
    if direction is not None:
        r.sector_dir_available, r.sector_dir = True, direction
    r.trend_up = r.ema_alignment = True
    r.adx_val, r.trend_age_bars, r.vol_ratio_5d_avg = 28, 30, 1.3
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def _mkt(r, settings=None):
    return cv._leadership_v4(r, settings=settings)[1]["ls_market_sector_leadership"]


def test_direction_moves_the_sector_up_or_down_one_rung():
    k = cv.cv4_weight_profile(None)["k_ls"]
    pts = lambda n: round(n * k)
    assert _mkt(_r(55, +1)) == pts(8) and _mkt(_r(55, 0)) == pts(5) and _mkt(_r(55)) == pts(5)   # 55 -> 65: top rung
    assert _mkt(_r(52, -1)) == pts(2) and _mkt(_r(42, -1)) == 0                                 # falling sector loses a rung
    assert _mkt(_r(45, +1)) == pts(5) and _mkt(_r(75, -1)) == pts(8)                            # still top at 65
    assert _mkt(_r(98, +1)) == pts(8) and _mkt(_r(3, -1)) == 0                                  # clamped, never overflows


def test_direction_is_ignored_when_unavailable_or_legacy_switch_set():
    k = cv.cv4_weight_profile(None)["k_ls"]
    assert _mkt(_r(55, +1), {"cv4_legacy_ls_sector_direction": True}) == round(5 * k)
    r = _r(55, +1); r.sector_dir_available = False
    assert _mkt(r) == round(5 * k)
    # the shift touches only the Market/Sector component
    a, b = cv._leadership_v4(_r(55, 0))[1], cv._leadership_v4(_r(55, +1))[1]
    assert [x for x in a if a[x] != b[x]] == ["ls_market_sector_leadership"]


def test_budget_scale_and_registry_unchanged():
    assert cv.SECTOR_DIR_PTS == DIR_PTS == 10.0 and cv.WEEKLY_SECTOR_STRENGTH_LADDER[0][1] == 8
    assert cv.CV4_LEGACY_DEFAULTS["cv4_legacy_ls_sector_direction"] is False
    from utils.settings_defaults import DEFAULTS
    assert DEFAULTS["cv4_legacy_ls_sector_direction"] is False


# ── end to end ───────────────────────────────────────────────────────────────
def test_end_to_end_live_style_bar_carries_direction_and_scores_a_spike_higher():
    idx, nifty = _market(420)
    start = len(idx) - 4                    # 3-day spike ending one bar before the last bar
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0006, 0.014, len(idx))))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                       "volume": rng.integers(8e5, 3e6, len(idx)).astype(float)}, index=idx)
    params = ScoringParams()
    flat = _sector(nifty, 10_000, 0.0, seed=2)
    spike = _sector(nifty, start, +0.014, days=3, seed=2)       # seed fixed: detection is ~76%, not 100%
    ia_flat = build_indicators(df, nifty, params, sector_series=flat)
    ia_up = build_indicators(df, nifty, params, sector_series=spike)
    up = [compute_bar(ia_up, len(df) - k, params) for k in (2, 1)]            # the two bars after the spike days
    assert all(r.sector_dir_available for r in up)
    assert any(r.sector_dir == 1 and r.sector_dir_net >= DIR_MIN_NET for r in up)
    assert all(compute_bar(ia_flat, len(df) - k, params).sector_dir == 0 for k in (2, 1))
    none = compute_bar(build_indicators(df, nifty, params), len(df) - 1, params)
    assert not none.sector_dir_available and none.sector_dir == 0
