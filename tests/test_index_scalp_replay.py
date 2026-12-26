"""Point-in-time replay + outcome evaluation of the Index Scalp lane (2026-12-23)."""
from datetime import datetime, time, timedelta

import pandas as pd
import pytest

from test_index_scalp import BAR, D0, _bars, _history
from utils import index_scalp as sc
from utils import index_scalp_replay as rp


def _frame(per_bar, n=70, noise=12.0, day=D0, start=25600.0):
    td = _bars(day, start, per_bar, n, noise=noise)
    return pd.concat([_history(), td]).sort_index(), td


def test_replay_entry_is_next_bar_open_and_decision_is_a_bar_close():
    full, td = _frame(-4.0)
    trades = rp.replay_day("NIFTY", full, full, D0.date(), sc.ScalpSettings(time_stop_bars=12))
    assert trades
    t = trades[0]
    k = list(td.index).index(t["decided_at"] - BAR)
    assert t["entry"] == pytest.approx(float(td["open"].iloc[k + 1]))
    assert t["decided_at"] == td.index[k] + BAR


def test_replay_signals_do_not_depend_on_bars_after_the_decision():
    full, td = _frame(-4.0)
    base = rp.replay_day("NIFTY", full, full, D0.date())
    for tr in base[:3]:
        cut = full[full.index + BAR <= tr["decided_at"]]
        again = sc.evaluate_direction(cut, cut, tr["decided_at"])
        assert again["direction"] == tr["direction"] and again["since"] == tr["since"]
    wild = full.copy()
    late = wild.index >= datetime.combine(D0.date(), time(11, 0))
    wild.loc[late, ["open", "high", "low", "close"]] *= 1.4
    altered = rp.replay_day("NIFTY", wild, wild, D0.date())
    early = lambda ts: [(t["direction"], t["since"], t["decided_at"]) for t in ts
                        if t["decided_at"] <= datetime.combine(D0.date(), time(11, 0))]
    assert early(altered) == early(base)


def test_each_signal_is_traded_once():
    full, _ = _frame(-4.0)
    trades = rp.replay_day("NIFTY", full, full, D0.date())
    keys = [(t["direction"], t["since"]) for t in trades]
    assert len(keys) == len(set(keys))


def _b(o, h, l, c, t0=datetime(2026, 12, 22, 10, 0)):
    return pd.DataFrame([(t0, o, h, l, c, 0)], columns=["t", "open", "high", "low", "close", "volume"]).set_index("t")


def test_same_bar_stop_and_target_is_scored_as_a_stop():
    bars = _b(100, 130, 80, 100)                               # spans stop (90) and T1 (115) for a CE
    r = rp._simulate(bars, 1.0, 100.0, 10.0, 15.0, 30.0, datetime(2026, 12, 22, 11, 0))
    assert r["outcome_t1"] == "STOP" and r["r_t1"] == -1.0 and r["ambiguous_bar"] is True


def test_target_stop_and_time_outcomes_in_r():
    t0 = datetime(2026, 12, 22, 10, 0)
    up = pd.concat([_b(100, 106, 99, 105, t0), _b(105, 118, 104, 117, t0 + BAR)])
    r = rp._simulate(up, 1.0, 100.0, 10.0, 15.0, 30.0, t0 + 10 * BAR)
    assert r["outcome_t1"] == "T1" and r["r_t1"] == pytest.approx(1.5) and r["outcome_t2"] == "TIME"
    drift = pd.concat([_b(100, 103, 98, 102, t0), _b(102, 104, 100, 104, t0 + BAR)])
    r = rp._simulate(drift, 1.0, 100.0, 10.0, 15.0, 30.0, t0 + 10 * BAR)
    assert r["outcome_t1"] == "TIME" and r["r_t1"] == pytest.approx(0.4)
    pe = _b(100, 101, 84, 85)                                      # PE: T1 at 85
    r = rp._simulate(pe, -1.0, 100.0, 10.0, 15.0, 30.0, t0 + 10 * BAR)
    assert r["outcome_t1"] == "T1"
    cut = rp._simulate(up, 1.0, 100.0, 10.0, 15.0, 30.0, t0 + BAR)  # deadline excludes the second bar
    assert cut["outcome_t1"] == "TIME" and cut["bars_held"] == 1


def test_costs_reduce_r_and_ce_pe_are_summarised_independently():
    fall, _ = _frame(-4.0, day=D0)
    rise, _ = _frame(+4.0, day=D0 + timedelta(days=1), start=25400.0)
    t_pe = rp.replay_day("NIFTY", fall, fall, D0.date())
    t_ce = rp.replay_day("NIFTY", rise, rise, (D0 + timedelta(days=1)).date())
    assert t_pe and t_ce
    df = pd.DataFrame(t_pe + t_ce)
    s = rp.summarize(df)
    assert set(s.index) == {"CE", "PE"} and s.loc["PE", "trades"] == len(t_pe) and s.loc["CE", "trades"] == len(t_ce)
    costed = pd.DataFrame(rp.replay_day("NIFTY", fall, fall, D0.date(), cost_r=0.25))
    base = pd.DataFrame(t_pe)
    assert (costed["r_t1"].values == pytest.approx(base["r_t1"].values - 0.25))
    assert len(rp.summarize(df, by=("direction", "index"))) == 2


def test_empty_summary_is_safe():
    assert rp.summarize(pd.DataFrame()).empty
