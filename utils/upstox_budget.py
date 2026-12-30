"""
utils/upstox_budget.py — one request budget for EVERY Upstox call in the process.

WHY
---
Upstox limits each user to 50 requests/second, 500/minute and 2,000 per 30 minutes for its standard APIs
(historical candles, quotes, option chain, option contracts all count; see
https://upstox.com/developer/api-documentation/rate-limiting). Until now the app only spaced calls to
~20/s, with a separate 3/s bucket for option chains, so nothing stopped the minute or 30-minute window
from running out. When it did (2026-12-14 06:12 UTC), every candle fetch got a 429, six workers retried in
lockstep (1.5s, 3s, 6s), and 104 of 157 futures symbols failed while their retries kept the window full.

WHAT
----
* Sliding windows at 1s / 60s / 1800s, set a little under Upstox's caps (HEADROOM below) because other
  things share the same token (a page open in a browser, the pilot-check page, a local run).
* Two priorities. "critical" (open positions, entry triggers) may use the whole budget. "bulk" (the
  5-minute scan, candle backfills) may use only BULK_FRACTION of it, so a bulk burst can never starve the
  60-second position refresh.
* Fail fast instead of piling up. If a bulk call would have to wait longer than `max_wait`, it is refused
  (acquire() returns False) and ALL bulk calls are refused for the next few seconds, so a 157-symbol batch
  ends in seconds with partial data, not 26 waves of 11 seconds of retries. Callers already treat a missing
  symbol as "fall back / try next cycle".
* A global cool-down after any real 429: every caller pauses, with doubling length (5s, 10s, 20s ... 60s).
* The windows and the 429 cool-down are shared by all processes through Postgres
  (utils.upstox_budget_shared); without a database they are per process.
* A one-line usage log every minute, by tag, so the next log shows the real call counts.

Tune with environment variables: UPSTOX_BUDGET_PER_SEC / _PER_MIN / _PER_30MIN, UPSTOX_BUDGET_BULK_FRACTION.
"""
from __future__ import annotations

import bisect
import contextlib
import logging
import os
import threading
import time
from collections import Counter
from contextvars import ContextVar
from typing import Optional

from utils.upstox_budget_shared import SharedLedger

logger = logging.getLogger(__name__)

UPSTOX_LIMITS = {1: 50, 60: 500, 1800: 2000}   # documented caps, per user
HEADROOM = 0.85                                # stay at 85% of every cap
BULK_FRACTION = 0.70                           # bulk traffic may use 70% of what is left


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


_priority: ContextVar[str] = ContextVar("upstox_priority", default="bulk")


@contextlib.contextmanager
def critical():
    """Calls made inside this block (same thread) use the critical priority."""
    token = _priority.set("critical")
    try:
        yield
    finally:
        _priority.reset(token)


def current_priority() -> str:
    return _priority.get()


_tracker: ContextVar[Optional[dict]] = ContextVar("upstox_tracker", default=None)


def _track(kind: str, tag: str) -> None:
    t = _tracker.get()
    if t is not None:
        t[kind][tag or "-"] += 1


class UpstoxBudget:
    def __init__(self, shared: Optional[SharedLedger] = None):
        self._shared = shared
        self._lock = threading.Lock()
        self._ts: list[float] = []          # timestamps of granted calls, ascending
        self._tags: list[str] = []          # tag of each granted call (parallel to _ts)
        self._cooldown_until = 0.0
        self._cooldown_s = 0.0
        self._last_429 = 0.0
        self._bulk_block_until = 0.0
        self._denied = Counter()
        self._n429 = 0
        self._last_log = time.monotonic()
        self._configure()

    def _configure(self):
        h = HEADROOM
        self.caps = {
            1: _env_float("UPSTOX_BUDGET_PER_SEC", UPSTOX_LIMITS[1] * h * 0.5),   # 50/s is a burst cap; sustain far less
            60: _env_float("UPSTOX_BUDGET_PER_MIN", UPSTOX_LIMITS[60] * h),
            1800: _env_float("UPSTOX_BUDGET_PER_30MIN", UPSTOX_LIMITS[1800] * h),
        }
        self.bulk_fraction = _env_float("UPSTOX_BUDGET_BULK_FRACTION", BULK_FRACTION)

    # ── internals (call with the lock held) ──────────────────────────────
    def _prune(self, now: float):
        i = bisect.bisect_left(self._ts, now - 1800.0)
        if i:
            del self._ts[:i]
            del self._tags[:i]

    def _needed_wait(self, now: float, priority: str) -> float:
        """Seconds until one more call fits every window (0 = fits now)."""
        wait = max(0.0, self._cooldown_until - now)
        for window, limit in self._limits(priority).items():
            start = bisect.bisect_left(self._ts, now - window)
            in_window = len(self._ts) - start
            if in_window >= limit:
                # the call that frees a slot is the (in_window - limit + 1)-th oldest in the window
                oldest = self._ts[start + (in_window - limit)]
                wait = max(wait, oldest + window - now)
        return wait

    def _limits(self, priority: str) -> dict:
        frac = 1.0 if priority == "critical" else self.bulk_fraction
        return {window: max(1, int(cap * frac)) for window, cap in self.caps.items()}

    def _grant(self, now: float, tag: str):
        bisect.insort(self._ts, now)
        self._tags.insert(bisect.bisect_right(self._ts, now) - 1, tag or "-")
        _track("granted", tag)
        self._maybe_log(now)

    # ── public API ───────────────────────────────────────────────────────
    @contextlib.contextmanager
    def track(self):
        """Count, by tag, what the budget actually did for calls made inside this block (same thread):
        granted, refused (never sent), rate_limited (real 429s) and retries (sent without a new slot)."""
        counts = {k: Counter() for k in ("granted", "refused", "rate_limited", "retries")}
        token = _tracker.set(counts)
        try:
            yield counts
        finally:
            _tracker.reset(token)

    def note_retry(self, tag: str = ""):
        """A request re-sent on a slot already granted (telemetry only; windows are unchanged)."""
        _track("retries", tag)

    def acquire(self, tag: str = "", priority: Optional[str] = None, max_wait: Optional[float] = None) -> bool:
        """Reserve one request. Blocks up to `max_wait` seconds (default 15 critical / 6 bulk); returns False
        if it could not be granted in time (the caller must NOT send the request)."""
        priority = priority or current_priority()
        if max_wait is None:
            max_wait = 15.0 if priority == "critical" else 6.0
        deadline = time.monotonic() + max_wait
        while True:
            with self._lock:
                now = time.monotonic()
                self._prune(now)
                if priority != "critical" and now < self._bulk_block_until:
                    self._denied[tag or "-"] += 1
                    _track("refused", tag)
                    return False
                wait = self._needed_wait(now, priority)
                shared = self._shared if self._shared is not None and self._shared.available() else None
                if wait <= 0.0 and shared is None:
                    self._grant(now, tag)
                    return True
            if wait <= 0.0:
                # ask the cross-process ledger outside the local lock (it is a database round trip)
                wait = shared.reserve(tag, self._limits(priority))
                if wait is None:
                    continue                                  # ledger down: decide on local windows
                if wait <= 0.0:
                    with self._lock:
                        self._grant(time.monotonic(), tag)
                    return True
            with self._lock:
                now = time.monotonic()
                if now + wait > deadline:
                    if priority != "critical":
                        # refuse the rest of this bulk burst immediately instead of queueing behind it
                        self._bulk_block_until = now + min(wait, 60.0)
                    self._denied[tag or "-"] += 1
                    _track("refused", tag)
                    self._maybe_log(now)
                    return False
            time.sleep(min(wait, 0.5))

    def note_429(self, tag: str = ""):
        """A real 429 came back: pause everyone, with doubling length."""
        with self._lock:
            now = time.monotonic()
            self._n429 += 1
            _track("rate_limited", tag)
            if now - self._last_429 > 120.0:
                self._cooldown_s = 0.0
            self._last_429 = now
            self._cooldown_s = min(60.0, max(5.0, self._cooldown_s * 2.0))
            self._cooldown_until = max(self._cooldown_until, now + self._cooldown_s)
            logger.warning("[upstox_budget] 429 on %s -> all Upstox calls paused %.0fs", tag or "-", self._cooldown_s)
        if self._shared is not None:
            self._shared.note_429()                           # the other processes pause too

    def usage(self) -> dict:
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            out = {}
            for window in (1, 60, 1800):
                start = bisect.bisect_left(self._ts, now - window)
                out[window] = len(self._ts) - start
            by_tag = Counter(self._tags[bisect.bisect_left(self._ts, now - 60):])
            return {"counts": out, "last_60s_by_tag": dict(by_tag), "denied": dict(self._denied), "n429": self._n429}

    def _maybe_log(self, now: float):
        if now - self._last_log < 60.0:
            return
        self._last_log = now
        start60 = bisect.bisect_left(self._ts, now - 60)
        start30 = bisect.bisect_left(self._ts, now - 1800)
        by_tag = Counter(self._tags[start60:])
        logger.info("[upstox_budget] last 60s: %d/%d (by tag %s) | last 30m: %d/%d | 429s so far: %d | "
                    "refused (not sent): %s",
                    len(self._ts) - start60, int(self.caps[60]), dict(by_tag.most_common(6)),
                    len(self._ts) - start30, int(self.caps[1800]), self._n429, dict(self._denied) or "none")
        self._denied.clear()


BUDGET = UpstoxBudget(shared=SharedLedger())
