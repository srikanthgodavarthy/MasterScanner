"""
Index Scalp -- 1-minute FAST REVERSAL detector, in SHADOW MODE ONLY. utils/index_scalp_shadow.py logs what it sees;
nothing here (and nothing that reads it) may create a trade, block one or change what the 5-minute engine shows.

A sharp move against a prior one (displacement across EMA9 after a large prior move, futures VWAP recovery, volume
burst) starts a WATCH; a further close within confirm_bars CONFIRMS it. Bullish and bearish are one rule. Completed
bars of today only; state is cached per instrument and day, only new bars are processed, and it is rebuilt when the
bars disagree with what was processed. Futures are matched by exact timestamp, refused on wrong basis or poor
coverage, and requested only when a bar passed the index-only rules. NOT BACKTESTED.
"""
from __future__ import annotations

import logging
import math
import threading
import time as _time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd

from utils import index_scalp as sc

BULL, BEAR, NEUTRAL = "BULLISH", "BEARISH", "NEUTRAL"
MINUTE = timedelta(minutes=1)
logger = logging.getLogger(__name__)
FUTURES_GRACE = timedelta(minutes=3)   # wait this long for a lagging futures bar before judging without it
_REFETCH_S = 10.0                      # an expected bar not published yet: ask again no sooner than this
_SETTLE = timedelta(seconds=5)         # a bar is cached only this long after it ends, never while forming
_LAST_BAR = time(15, 29)


@dataclass(frozen=True)
class ReversalSettings:
    atr_period: int = 14
    ema: int = 9
    burst_bars: int = 4
    displacement_atr: float = 2.5
    prior_bars: int = 30
    prior_move_atr: float = 4.0
    vwap_recovery: float = 0.5
    volume_mult: float = 1.5
    volume_base_bars: int = 20
    confirm_bars: int = 3
    fail_bars: int = 2
    valid_minutes: int = 5          # a confirmed reversal is offered this long, then it is stale
    max_signals_per_day: int = 99      # shadow: keep every confirmation; apply a cap during analysis
    hold_during_watch: bool = True      # the confirmed direction cannot lapse while the opposite one is watched
    min_coverage: float = 0.80          # futures bars present / index bars (session so far, and volume baseline)
    max_basis_pct: float = 2.5          # futures further than this from the index = wrong contract


DEFAULT = ReversalSettings()


def completed_today(df: Optional[pd.DataFrame], now: datetime) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.sort_index()
    return df[(pd.DatetimeIndex(df.index).date == now.date()) & (df.index + MINUTE <= now)]


class _Wait(Exception):
    """The futures bar this decision needs is not published yet."""


class _Restart(Exception):
    """Futures already used were revised or backfilled: replay the day."""


def _futures_view(fut: pd.DataFrame) -> dict:
    """{bar_start: (close, volume, vwap)} from completed futures bars."""
    if fut is None or fut.empty:
        return {}
    vwap = sc.session_vwap_series(fut)
    if vwap is None:
        return {}
    return dict(zip(fut.index, zip(fut["close"].astype(float), fut["volume"].astype(float), vwap)))


def _merge(old: Optional[pd.DataFrame], new: pd.DataFrame) -> pd.DataFrame:
    """Newer values win; a short response never drops bars already held."""
    if old is None or old.empty:
        return new.sort_index()
    both = pd.concat([old, new])
    return both[~both.index.duplicated(keep="last")].sort_index()


class Session:
    """One instrument's day. update() processes only bars not seen before."""

    def __init__(self, R: ReversalSettings = DEFAULT):
        self.R = R
        self.lock = threading.Lock()
        self.raw: Optional[pd.DataFrame] = None     # futures bars held; survives a replay of the day
        self.fut: dict = {}
        self.watch = None                           # (direction, since, valid_until): survives data gaps
        self.reset()

    def reset(self) -> None:
        self.ts, self.high, self.low, self.close, self.ema, self.atr = [], [], [], [], [], []
        self._tr = deque(maxlen=self.R.atr_period)
        self.regime, self.pending, self.held, self.wrong, self.last, self.signals = NEUTRAL, None, None, 0, None, 0
        self.candidate = False
        self._done = 0
        self._judged_missing = False                # some decision was made without a futures bar

    def _take_futures(self, new: Optional[pd.DataFrame]) -> None:
        if new is None or new.empty:
            return
        old, merged = self.raw, _merge(self.raw, new)
        self.raw, self.fut = merged, _futures_view(merged)
        if not self._done:
            return
        cols = ["high", "low", "close", "volume"]
        added = merged.index if old is None else merged.index.difference(old.index)
        revised = old is not None and not np.array_equal(merged.loc[old.index, cols].to_numpy(float),
                                                         old[cols].to_numpy(float), equal_nan=True)
        filled_gap = old is not None and bool((added < old.index[-1]).any())
        late = self._judged_missing and bool((added <= self.ts[self._done - 1]).any())
        if revised or filled_gap or late:
            raise _Restart

    def _append(self, ts, h: float, l: float, c: float) -> None:
        prev = self.close[-1] if self.close else None
        self._tr.append(h - l if prev is None else max(h - l, abs(h - prev), abs(l - prev)))
        alpha = 2.0 / (self.R.ema + 1)
        self.ema.append(c if prev is None else alpha * c + (1 - alpha) * self.ema[-1])
        enough = len(self._tr) >= max(3, self.R.atr_period // 2)
        self.atr.append(sum(self._tr) / len(self._tr) if enough else math.nan)
        self.ts.append(ts)
        self.high.append(h)
        self.low.append(l)
        self.close.append(c)

    def _diverged(self, index, h, l, c) -> bool:
        n = len(self.ts)
        return n > len(index) or (n > 0 and not (
            index[:n].equals(pd.DatetimeIndex(self.ts)) and np.array_equal(h[:n], self.high)
            and np.array_equal(l[:n], self.low) and np.array_equal(c[:n], self.close)))

    def update(self, td: pd.DataFrame, futures: Callable[[], Optional[pd.DataFrame]], now: datetime) -> dict:
        """td: today's completed 1m index bars. futures(): completed futures bars, called only when needed."""
        R = self.R
        h, l, c = (td[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
        if self._diverged(td.index, h, l, c):
            self.reset()
        if len(td) >= R.atr_period + R.burst_bars + 2:
            for i in range(len(self.ts), len(td)):
                self._append(td.index[i], float(h[i]), float(l[i]), float(c[i]))
            fetched = [False]                                   # at most one request per update
            i = self._done
            while i < len(self.ts):
                try:
                    self._step(i, futures, now, fetched)
                except _Wait:
                    break
                except _Restart:
                    self.reset()
                    for k in range(len(td)):
                        self._append(td.index[k], float(h[k]), float(l[k]), float(c[k]))
                    i = 0
                    continue
                i += 1
                self._done = i
        if self.pending:
            sign, at, _ = self.pending
            since = self.ts[at] + MINUTE
            self.watch = (sc.CE if sign > 0 else sc.PE, since, since + MINUTE * (R.confirm_bars + 1))
        elif self.ts and self._done == len(self.ts):
            self.watch = None                                   # read right through: no candidate
        return self._result(now)

    def live_watch(self, now: datetime) -> Optional[tuple]:
        return self.watch if self.watch and now <= self.watch[2] else None

    def _future(self, i: int, futures, now: datetime, fetched: list):
        ts = self.ts[i]
        if ts not in self.fut and not fetched[0]:
            fetched[0] = True
            self._take_futures(futures())
        if ts not in self.fut:
            if now - (ts + MINUTE) <= FUTURES_GRACE:
                raise _Wait
            self._judged_missing = True
        return self.fut.get(ts)

    def _step(self, i: int, futures, now: datetime, fetched: list) -> None:
        """Advance by one bar. State is assigned only at the end, so a _Wait leaves it untouched."""
        R, close, ema = self.R, self.close, self.ema
        pending, held, wrong, last, signals = self.pending, self.held, self.wrong, self.last, self.signals
        candidate = self.candidate

        def covered(first, last_i):
            have = sum(1 for t in self.ts[first:last_i] if t in self.fut)
            return have >= R.min_coverage * (last_i - first)

        def aligned(k):
            """The futures bar stamped like index bar k, or None when absent or implausible."""
            bar = self._future(k, futures, now, fetched)
            if bar is None or abs(bar[0] / close[k] - 1.0) * 100.0 > R.max_basis_pct:
                return None
            return bar

        def vwap_ok(j, low_i, sign):
            at_low, here = aligned(low_i), aligned(j)
            if here is None or at_low is None or not covered(0, j + 1):
                return False
            gap = sign * (here[2] - here[0])                              # > 0: still on the wrong side
            if gap <= 0:
                return True
            gap_low = sign * (at_low[2] - at_low[0])
            return bool(gap_low > 0 and 1 - gap / gap_low >= R.vwap_recovery)

        def volume_ok(j):
            base = j - R.burst_bars
            burst = [aligned(k) for k in range(base + 1, j + 1)]
            if any(b is None or not b[1] > 0 for b in burst):
                return False
            first = max(0, base - R.volume_base_bars + 1)
            quiet = [self.fut[t][1] for t in self.ts[first:base + 1] if t in self.fut and self.fut[t][1] > 0]
            if len(quiet) < R.min_coverage * (base + 1 - first):
                return False
            return sum(b[1] for b in burst) / len(burst) >= R.volume_mult * sum(quiet) / len(quiet)

        def setup(j, sign):
            """Position of the burst's extreme when bar j is a candidate, else None."""
            base = j - R.burst_bars
            if base < R.atr_period:
                return None
            a = self.atr[base]
            if not a > 0 or sign * (close[j] - close[base]) < R.displacement_atr * a:
                return None
            if not (sign * (close[j] - ema[j]) > 0 and sign * (ema[j] - ema[j - 1]) > 0
                    and any(sign * (close[k] - ema[k]) <= 0 for k in range(base, j))):
                return None
            worst, best = (self.low, self.high) if sign > 0 else (self.high, self.low)
            pick = min if sign > 0 else max
            low_i = pick(range(base, j + 1), key=worst.__getitem__)
            prior = best[max(0, low_i - R.prior_bars):low_i + 1]
            peak = max(prior) if sign > 0 else min(prior)
            return low_i if sign * (peak - worst[low_i]) >= R.prior_move_atr * a else None

        frozen = R.hold_during_watch and held is not None and pending is not None and pending[0] != held[0]
        if held and not frozen:                                  # does the confirmed regime still stand?
            sign, extreme = held
            wrong = wrong + 1 if sign * (close[i] - ema[i]) < 0 else 0
            if wrong >= R.fail_bars or sign * (close[i] - extreme) < 0:
                held, wrong = None, 0
        if pending:
            sign, at, low_i = pending
            if sign * (close[i] - ema[i]) <= 0 or i - at > R.confirm_bars:
                pending = None                                   # candidate failed
            elif (sign * (close[i] - close[at]) > 0 and sign * (ema[i] - ema[i - 1]) > 0
                  and vwap_ok(i, low_i, sign)):
                pending, wrong, signals = None, 0, signals + 1
                held = (sign, self.low[low_i] if sign > 0 else self.high[low_i])
                if signals <= R.max_signals_per_day:
                    last = (sign, i)
        if not pending:
            for sign in (1, -1):
                if held and held[0] == sign:
                    continue
                low_i = setup(i, sign)
                if low_i is None:
                    continue
                candidate = True
                if vwap_ok(i, low_i, sign) and volume_ok(i):
                    pending = (sign, i, low_i)
        if pending:
            regime = "BEARISH_TO_BULLISH_WATCH" if pending[0] > 0 else "BULLISH_TO_BEARISH_WATCH"
        elif held:
            regime = BULL if held[0] > 0 else BEAR
        else:
            side = close[i] - ema[i]
            slope = ema[i] - ema[i - 1] if i else 0.0
            regime = BULL if side > 0 and slope > 0 else BEAR if side < 0 and slope < 0 else NEUTRAL
        self.regime, self.pending, self.held, self.wrong = regime, pending, held, wrong
        self.last, self.signals, self.candidate = last, signals, candidate

    def _result(self, now: datetime) -> dict:
        side = {1: sc.CE, -1: sc.PE}
        watch = self.live_watch(now)
        out = {"regime": self.regime, "signal": None, "candidate": self.candidate,
               "held": side[self.held[0]] if self.held else None,
               "watch": watch[0] if watch else None,
               "watch_since": watch[1] if watch else None}
        if self.last and self.held and self.held[0] == self.last[0]:
            sign, i = self.last
            confirmed = self.ts[i] + MINUTE
            if now - confirmed <= timedelta(minutes=self.R.valid_minutes):
                out["signal"] = {"direction": side[sign], "since": self.ts[i], "close": self.close[-1],
                                 "confirmed_at": confirmed, "extreme": self.held[1], "number": self.signals,
                                 "atr_1m": self.atr[i],
                                 "stretch": abs(self.close[-1] - self.ema[-1]),
                                 "note": f"⚡ fast reversal confirmed {confirmed:%H:%M}"}
        return out


def scan(idx_1m: pd.DataFrame, fut_1m: Optional[pd.DataFrame], now: datetime,
         R: ReversalSettings = DEFAULT) -> dict:
    """One-off read from scratch: {"regime", "signal", "candidate", "held", "watch", "watch_since"}."""
    return Session(R).update(completed_today(idx_1m, now), lambda: completed_today(fut_1m, now), now)


# ── caches (per process) ──────────────────────────────────────────
_BARS: dict = {}            # instrument key -> (date, frame, monotonic fetch time)
_SESSIONS: dict = {}        # (index key, date, settings) -> Session
_GUARD = threading.Lock()
_LOCKS: dict = {}


def reset_caches() -> None:
    with _GUARD:
        _BARS.clear()
        _SESSIONS.clear()


def cached_bars(key: str, now: datetime, fetch: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """1m bars for one instrument, fetched once per latest completed candle. Only bars that had ended (plus _SETTLE)
    when fetched are kept, so a forming candle is never served later as a finished one. New responses are merged
    over the held bars; a failed fetch keeps them (apply() still refuses them once stale)."""
    cutoff = now - _SETTLE
    expected = min(cutoff.replace(second=0, microsecond=0) - MINUTE, datetime.combine(now.date(), _LAST_BAR))
    with _GUARD:
        lock = _LOCKS.setdefault(key, threading.Lock())
    with lock:
        day, frame, at = _BARS.get(key, (None, None, -math.inf))
        if day != now.date():
            frame, at = None, -math.inf
        have = frame is not None and not frame.empty
        if have and expected in frame.index:
            return frame
        if _time.monotonic() - at < _REFETCH_S:
            return frame if have else pd.DataFrame()
        fresh = fetch()
        if fresh is not None and not fresh.empty:
            fresh = fresh[fresh.index + MINUTE <= cutoff]
            if not fresh.empty:
                frame = _merge(frame, fresh)
        _BARS[key] = (now.date(), frame, _time.monotonic())
        return frame if frame is not None else pd.DataFrame()


def _session(key: Optional[str], day, R: ReversalSettings) -> Session:
    if key is None:
        return Session(R)
    with _GUARD:
        for old in [k for k in _SESSIONS if k[1] != day]:
            del _SESSIONS[old]
        return _SESSIONS.setdefault((key, day, R), Session(R))
