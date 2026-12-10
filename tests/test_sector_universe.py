"""[2026-12-10] Sector peers come from the whole universe (not the scan batch); breakdown inputs match the score."""
import numpy as np
import pandas as pd
import pytest

from utils import conviction_score_v1 as cv
from utils import history_store, sector_universe
from utils.scoring_core import BarResult
from utils.sector_map import SECTOR_MAP, sector_benchmark_for_symbol


def _hist(n=250):
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"close": np.linspace(100, 120, n)}, index=idx)


def test_baskets_use_whole_universe_skip_short_history_and_are_cached(monkeypatch):
    sector, members = max(SECTOR_MAP.items(), key=lambda kv: len(kv[1]))
    universe = list(members)[:10]
    calls = []

    def fake(symbols, **kw):
        calls.append(list(symbols))
        return {s: _hist(123 if s == universe[-1] else 250) for s in symbols}

    monkeypatch.setattr(history_store, "get_live_history_cached", fake)
    sector_universe.clear()
    frames = sector_universe.universe_sector_frames(universe)
    sector_universe.universe_sector_frames(universe)                 # second batch of the cycle
    assert len(calls) == 1
    assert frames[sector].shape[1] == 9                              # the 123-bar listing is not a peer
    assert sector_benchmark_for_symbol(frames, universe[-1]) is not None   # ...but is still benchmarked
    sector_universe.clear()


@pytest.mark.parametrize("strength,direction,adj", [(55, 1, 65), (45, -1, 35), (55, 0, 55), (98, 1, 100)])
def test_breakdown_inputs_match_what_was_scored(strength, direction, adj):
    r = BarResult()
    r.sector_weekly_available, r.sector_weekly_strength = True, strength
    r.sector_dir_available, r.sector_dir = True, direction
    got = cv.cv4_sector_inputs(r)
    assert (got["_cv4_ws"], got["_cv4_ws_dir"], got["_cv4_ws_adj"]) == (strength, direction, adj)
    r.sector_weekly_available = False
    assert set(cv.cv4_sector_inputs(r).values()) == {None}
