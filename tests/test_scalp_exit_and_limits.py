"""Live-price index exits, breakeven after T1, and stock concentration limits."""
from datetime import datetime

import pandas as pd

from utils import index_scalp_persistence as ps
from utils import stock_scalp as ss

PLAN = {"seen_at": datetime(2026, 12, 31, 10, 2), "time_stop": datetime(2026, 12, 31, 11, 2), "direction": "CE",
        "t1_hit_at": None, "levels": {"index": {"ref": 100.0, "stop": 90.0, "stop_pts": 10.0,
                                                "t1": 115.0, "t2": 130.0}}}
AT = datetime(2026, 12, 31, 10, 3)


def _bars(*rows):
    return pd.DataFrame([{"high": h, "low": l, "close": c} for _, h, l, c in rows],
                        index=pd.DatetimeIndex([f"2026-12-31 {t}" for t, *_ in rows]))


def test_live_price_closes_without_waiting_for_the_bar():
    out = ps.advance(PLAN, pd.DataFrame(), AT, live_px=88.0)
    assert out["closed_reason"] == "SL" and out["closed_at"] == AT and out["result_r"] == -1.2
    assert ps.advance(PLAN, pd.DataFrame(), AT, live_px=131.0)["closed_reason"] == "T2"
    assert ps.advance(PLAN, pd.DataFrame(), AT, live_px=116.0) == {"t1_hit_at": AT}
    assert ps.advance(PLAN, pd.DataFrame(), AT) == {"t1_hit_at": None}


def test_stop_is_the_entry_after_t1_but_not_before():
    bars = _bars(("10:05", 101, 95, 100), ("10:10", 116, 101, 114), ("10:15", 112, 99, 105))
    out = ps.advance(PLAN, bars, datetime(2026, 12, 31, 10, 20))
    assert out["closed_reason"] == "BREAKEVEN" and out["result_r"] == 0
    # re-read with T1 already stored: the earlier dip below the entry stays harmless
    stored = dict(PLAN, t1_hit_at=datetime(2026, 12, 31, 10, 15))
    assert ps.advance(stored, bars.iloc[:2], datetime(2026, 12, 31, 10, 16)) == {"t1_hit_at": stored["t1_hit_at"]}
    assert ps.advance(stored, pd.DataFrame(), datetime(2026, 12, 31, 10, 16), live_px=99.0)["closed_reason"] \
        == "BREAKEVEN"


def test_concentration_limits():
    from utils.sector_map import SYMBOL_TO_SECTOR
    S = ss.StockScalpSettings()
    sector = next(iter(SYMBOL_TO_SECTOR.values()))
    a, b, c = [s for s, v in SYMBOL_TO_SECTOR.items() if v == sector][:3]
    held = [{"symbol": a, "direction": "CE"}, {"symbol": b, "direction": "CE"}]
    assert ss.concentration_reason(c, "CE", held, S).startswith("sector limit")
    assert ss.concentration_reason(c, "PE", held, S) is None
    three = held + [{"symbol": "UNMAPPED1", "direction": "CE"}]
    assert ss.concentration_reason("UNMAPPED2", "CE", three, S).startswith("direction limit")
    assert ss.concentration_reason("UNMAPPED2", "CE", held, S) is None


def test_replay_run_policy_moves_the_stop_to_entry_after_t1():
    from datetime import timedelta

    from utils.index_scalp_replay import _simulate
    bars = _bars(("10:05", 116, 101, 114), ("10:10", 112, 99, 105))
    out = _simulate(bars, 1.0, 100.0, 10.0, 15.0, 30.0, bars.index[0] + timedelta(hours=1))
    assert out["outcome_t2"] == "BREAKEVEN" and out["r_t2"] == 0 and out["outcome_t1"] == "T1"
