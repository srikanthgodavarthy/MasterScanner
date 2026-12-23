"""Sector peer baskets built from the WHOLE universe, shared by every scan batch.

[2026-12-10] run_scanner() used to build the baskets from only the symbols it was given. The live scanner calls
it with ~25 symbols at a time, so a "sector" was whichever one or two names happened to share a batch. The baskets
now come from the full universe's cached daily history, rebuilt at most once per TTL and shared by all batches.
"""
from __future__ import annotations

import logging
import threading
import time

from utils.sector_map import build_sector_benchmark_frames

logger = logging.getLogger(__name__)

TTL_SECS = 240          # just under the 300s live cycle -> rebuilt about once per cycle
FETCH_CHUNK = 150       # same chunk size run_scanner() uses, to bound the cold-start fetch
LOOKBACK_BARS = 210     # matches build_sector_benchmark_frames()

_LOCK = threading.Lock()
_CACHE: dict = {}       # source -> (built_at, frames)


def universe_sector_frames(universe: list, source: str = "yfinance") -> dict:
    """{sector: DataFrame of rebased peer closes} for `universe`. Empty dict if nothing usable."""
    with _LOCK:
        hit = _CACHE.get(source)
        if hit and time.time() - hit[0] < TTL_SECS:
            return hit[1]

        from utils.history_store import get_live_history_cached
        closes: dict = {}
        for start in range(0, len(universe), FETCH_CHUNK):
            chunk = list(universe[start:start + FETCH_CHUNK])
            data = get_live_history_cached(chunk, years=1.0, min_bars=60, source=source)
            if source == "upstox":
                missing = [s for s in chunk if s not in data]
                if missing:
                    data.update(get_live_history_cached(missing, years=1.0, min_bars=60, source="yfinance"))
            for sym, df in data.items():
                # Only full-window peers: a recent listing would enter the basket at 100 part-way through,
                # moving the sector average even though no price moved.
                if df is not None and "close" in df.columns and len(df) >= LOOKBACK_BARS:
                    closes[sym] = df["close"]

        # ffill: a peer without today's bar yet keeps its last close instead of dropping out of the average.
        frames = {k: v.ffill() for k, v in build_sector_benchmark_frames(closes).items()}
        if frames:
            _CACHE[source] = (time.time(), frames)
        logger.info("[sector_universe] %d sector basket(s) from %d/%d symbols", len(frames), len(closes), len(universe))
        return frames


def cached_source() -> "str | None":
    """Source of the most recently built baskets, or None."""
    with _LOCK:
        return max(_CACHE, key=lambda k: _CACHE[k][0]) if _CACHE else None


def clear() -> None:
    with _LOCK:
        _CACHE.clear()
