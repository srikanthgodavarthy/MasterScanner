"""[2026-12-02] Backtest follows the SMC-removed CV4 defaults (live/backtest parity).

Defaults: SMC off, no rescale. Every signal/trade row records the CV4 regime that scored it,
so a trades CSV is self-describing. One scripted bar goes through the REAL compute_conviction_v4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils import backtest_engine as be
from utils.promotion_engine import PromotionResult
from utils.scoring_core import BarResult

_BAR, _N = 215, 260


def _df():
    px = 100 + np.cumsum(np.random.RandomState(7).randn(_N) * 0.4)
    idx = pd.date_range("2023-01-01", periods=_N, freq="B")
    return pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px,
                         "volume": np.random.RandomState(8).randint(1e5, 1e6, _N)}, index=idx)


def _nifty():
    px = 100 + np.cumsum(np.random.RandomState(9).randn(_N) * 0.3)
    return pd.Series(px, index=pd.date_range("2023-01-01", periods=_N, freq="B"))


class _IA:
    def __init__(self, df):
        self.c = df["close"].reset_index(drop=True)
        self.v = df["volume"].reset_index(drop=True)
        nan = pd.Series([np.nan] * len(df))
        self.ph_causal, self.pl_causal = nan, nan.copy()


def _bar():
    r = BarResult()
    r.tier1_prime = True
    r.entry, r.sl, r.t1, r.t2, r.t3 = 100.0, 96.0, 106.0, 112.0, 120.0
    r.bars_since_setup_actual = 1
    r.trend_age_bars = 20
    r.norm_score = 80
    r.atr_at_setup = 2.0
    r.buy_type = "X"
    return r


@pytest.fixture
def run(monkeypatch):
    def _run(settings=None):
        df = _df()
        monkeypatch.setattr(be, "build_indicators", lambda *a, **k: _IA(df))
        monkeypatch.setattr(be, "compute_bar", lambda ia, i, params, **k: _bar() if i == _BAR else None)
        import utils.promotion_engine as pe
        monkeypatch.setattr(pe, "evaluate_promotion", lambda *a, **k: PromotionResult(
            applicable=True, promoted=False, tier="Watch", bypassed=False, promo_score=0, risk_reward=0.0))
        s = {"shadow_no_admission_gate": True}
        s.update(settings or {})
        sigs, _ = be.generate_signals_historical(df, _nifty(), settings=s)
        return sigs
    return _run


def test_default_rows_are_stamped_smc_off_and_rescaled(run):
    sig = run()
    assert len(sig) == 1
    assert sig["cv4_smc_scoring"].iloc[0] == False      # noqa: E712
    assert sig["cv4_smc_rescaled"].iloc[0] == True      # noqa: E712  (default since 2026-12-07)


def test_default_scores_carry_no_smc_points(run):
    sig = run()
    assert int(sig["eq_smc_entry_structure"].iloc[0]) == 0


def test_opting_out_of_the_rescale_is_stamped_and_stays_on_native_scale(run):
    sig = run({"cv4_smc_rescale_when_disabled": False})
    assert sig["cv4_smc_scoring"].iloc[0] == False      # noqa: E712
    assert sig["cv4_smc_rescaled"].iloc[0] == False     # noqa: E712
    assert int(sig["eq_smc_entry_structure"].iloc[0]) == 0
    assert sig["entry_quality_score"].iloc[0] <= 75     # un-rescaled EQ ceiling without SMC
    assert sig["entry_quality_score"].iloc[0] <= run()["entry_quality_score"].iloc[0]


def test_smc_scoring_opt_in_is_stamped(run):
    sig = run({"cv4_smc_scoring_enabled": True})
    assert sig["cv4_smc_scoring"].iloc[0] == True       # noqa: E712
    assert sig["cv4_smc_rescaled"].iloc[0] == False     # noqa: E712  (rescale only applies while SMC is off)
