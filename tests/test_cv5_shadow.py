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
