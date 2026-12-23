"""
history_store.py — cached OHLCV history with live-tail fetching.

SOURCE-AWARE CACHING (2026-07-16)
----------------------------------
get_history() now takes a `source` parameter ("yfinance", default, or
"upstox"). This is NOT just a different fetch function swapped in under
the same cache — yfinance closes are auto_adjust=True (retroactively
adjusted for dividends/splits) and Upstox closes are NOT adjusted, so
the same symbol/date has two legitimately different "correct" close
prices depending on source. Mixing them in one cache file would silently
corrupt the tail-merge (old adjusted bars + new unadjusted bars, sorted
into one continuous-looking series). To prevent that, every cache
key — local parquet, meta sidecar, Supabase blob — is namespaced by
source. yfinance keeps its original unsuffixed filenames (no migration
needed for existing caches); upstox gets a `__upstox` suffix.

The periodic full-refresh mechanism (_FULL_REFRESH_DAYS, see REFRESH
NOTE below) applies to BOTH sources by deliberate choice, even though
Upstox's unadjusted bars don't have yfinance's specific drift-from-
retroactive-adjustment problem — it's kept as a general staleness/
correctness safety net rather than assuming Upstox's cached bars can
never need re-verification for any other reason (feed corrections,
exchange restatements, etc.).

PROBLEM THIS SOLVES (2026-07-15)
--------------------------------
scanner_engine.fetch_batch_ohlcv() and backtest_engine.fetch_all_bt_data()
both re-download the FULL lookback window (1y for the scanner, 3y for
backtests) from Yahoo on every single run, for every symbol, every time.
For a 500-symbol backtest that's 500 x 3 years of daily bars pulled fresh
every run — most of that data never changes.

ARCHITECTURE
------------
Two-tier cache, keyed by symbol:
  1. LOCAL   — Parquet file per symbol in CACHE_DIR. Fast, but Streamlit
               Community Cloud's disk is EPHEMERAL: it resets on redeploy
               and on wake-from-sleep after inactivity. Local-only would
               mean "fast within a session, full refetch after every
               restart" — better than nothing, not the actual goal.
  2. SUPABASE STORAGE — same Parquet bytes, uploaded to a bucket. Survives
               restarts. On a local cache miss, we check here before
               falling back to a real network fetch.

On every call we do the least work possible per symbol:
  - No cache anywhere            -> full fetch (years lookback)
  - Cache exists, due for refresh -> full fetch (see REFRESH NOTE below)
  - Cache exists, fresh           -> fetch ONLY bars from (last_cached_date
                                     + 1) to today ("live tail"), then
                                     merge + dedupe against the cached data

REFRESH NOTE — why tail-only isn't enough forever
--------------------------------------------------
Every fetch in this codebase uses yf.download(auto_adjust=True), which
retroactively re-adjusts HISTORICAL closes when a stock has a split or
dividend. A pure tail-only cache never re-pulls old bars, so it would
silently drift stale the moment any cached symbol has a corporate action.
To self-correct, each symbol is fully refetched (not just tailed) every
_FULL_REFRESH_DAYS regardless of how fresh the tail merge would otherwise
be. This is a deliberate correctness/cost tradeoff, not an oversight —
if you see stale-looking adjusted prices, check whether this interval
needs to be shorter for your holding universe.

Supabase Storage setup:
  None needed — get_history() auto-creates the "history-cache" bucket on
  first use if it doesn't exist yet (see _ensure_bucket()). This requires
  SUPABASE_KEY in st.secrets to be the service_role key, not the anon key,
  since bucket creation is an admin-level Storage operation. If it's the
  anon key, auto-create will fail with a permissions error (logged, not
  raised) and the cache falls back to local-only for that process — create
  the bucket manually in the dashboard in that case (Storage -> New bucket
  -> name it exactly "history-cache").
"""

from __future__ import annotations

import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeoutError
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from utils.scanner_engine import _strip_tz, yf_download_with_retry
from utils import upstox_client

logger = logging.getLogger(__name__)


# ─── BOUNDED BACKGROUND EXECUTOR [Architecture review H2 fix, 2026-07-25] ───
# ThreadPoolExecutor's internal work queue is unbounded by default. This
# module's _flush_executor (below) receives one fire-and-forget submit()
# per live_scanner batch (~10x per 5-minute cycle — see
# scheduler/scan_worker.py's _run_live_scanner_loop) with nothing waiting
# on the result, so if disk/Supabase Storage writes ever fall behind the
# submission rate (a slow disk, a burst of manual "Run Scan" clicks, etc),
# queued tasks — and the DataFrames each one closes over — accumulate in
# memory without limit. utils/inprocess_scheduler.py's own module
# docstring already names this the LEADING SUSPECT behind this app's
# OOM-pattern crashes ("connection reset by peer"); the fix applied so far
# (pulling live_scanner out of the in-process background threads) treats
# the symptom, not this root cause — anything that still calls
# update_live_cache() (including the manual "Run Scan" button path) can
# still trigger it.
#
# _BoundedThreadPoolExecutor caps how many tasks may be queued/in-flight
# at once via a semaphore. Once full, submit_or_drop() DROPS the new task
# rather than queuing it — safe specifically for this module's use case,
# since every caller is a fire-and-forget cache write whose own docstring
# already states losing one is safe (see update_live_cache(): "worst case
# is re-fetching that symbol's tail next boot, not a corrupted cache").
# Dropping bounds memory; blocking would stall the scan loop that's
# calling this, which is worse for a background cache write that nothing
# is waiting on.
class _BoundedThreadPoolExecutor:
    def __init__(self, max_workers: int, max_queue: int, thread_name_prefix: str):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_name_prefix)
        self._capacity = max_workers + max_queue
        self._sem = threading.Semaphore(self._capacity)
        self._dropped_count = 0
        self._dropped_lock = threading.Lock()
        # [Ring-buffer fix, 2026-07-27] Explicit in-flight counter, separate
        # from the semaphore. threading.Semaphore doesn't expose its
        # current count via public API (only CPython's private _value),
        # and utils.scan_health_monitor needs a real, documented way to
        # read "how full is this queue right now" rather than only
        # learning about saturation after the fact via dropped-task logs.
        self._in_flight = 0
        self._in_flight_lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    def backlog(self) -> int:
        """Current number of tasks queued or running."""
        with self._in_flight_lock:
            return self._in_flight

    def backlog_pct(self) -> float:
        """Current backlog as a fraction (0.0-1.0) of total capacity."""
        return self.backlog() / self._capacity if self._capacity else 0.0

    def submit_or_drop(self, fn, *args, **kwargs) -> bool:
        """Returns True if the task was accepted, False if it was
        dropped because the queue was already at capacity."""
        if not self._sem.acquire(blocking=False):
            with self._dropped_lock:
                self._dropped_count += 1
                n = self._dropped_count
            logger.warning(
                "history_store: background flush queue is at capacity "
                "(%d tasks already queued/in-flight) — DROPPING this flush "
                "task instead of growing the queue unboundedly (%d dropped "
                "total this process). This is expected/safe under sustained "
                "load per this module's design (see the H2-fix comment "
                "above); if it happens routinely rather than only during "
                "bursts, that's a signal disk/Storage writes are "
                "chronically slower than the submission rate and the "
                "underlying cause is worth investigating.",
                self._capacity, n,
            )
            return False

        with self._in_flight_lock:
            self._in_flight += 1

        def _wrapped():
            try:
                fn(*args, **kwargs)
            finally:
                self._sem.release()
                with self._in_flight_lock:
                    self._in_flight -= 1

        self._executor.submit(_wrapped)
        return True

# ─── SUPABASE CALL TIMEOUT ──────────────────────────────────────────────────
# utils/supabase_client.get_client() creates the Supabase client with no
# timeout configured anywhere (create_client(url, key), no ClientOptions).
# yf_download_with_retry() got an explicit 30s-timeout + retry wrapper after
# a prior incident where an unbounded Yahoo call hung a run indefinitely with
# no exception (see scanner_engine.py). Supabase Storage calls had no such
# protection, and get_history() below makes several of them SEQUENTIALLY on
# the main thread, per symbol, before Phase 1's progress callback ever fires
# — so a single stuck connection here is invisible on the progress bar until
# it's way too late, and looks exactly like "stuck at N%" with 1 worker.
# This wraps each Storage call in its own thread with a hard deadline; a call
# that blows the deadline is abandoned (fail-soft, like yfinance) rather than
# left to hang the whole run.
_SB_TIMEOUT = 15   # seconds per Supabase Storage call
_sb_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sb-storage")
# [Blunt RAM fix, 2026-08-03] was 4 -- see utils/upstox_client.py's
# _MAX_WORKERS comment for the reasoning.


def _with_timeout(fn, *args, timeout: float = _SB_TIMEOUT, **kwargs):
    """Run fn(*args, **kwargs) with a hard wall-clock deadline. Raises
    TimeoutError (uncaught here — callers already wrap Storage calls in
    their own try/except) if the deadline is exceeded."""
    fut = _sb_executor.submit(fn, *args, **kwargs)
    try:
        return fut.result(timeout=timeout)
    except _FutureTimeoutError:
        raise TimeoutError(f"Supabase Storage call exceeded {timeout}s")

# ─── CONFIG ─────────────────────────────────────────────────────────────────

CACHE_DIR = Path(".ms_history_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_BUCKET = "history-cache"
_SUPABASE_ENABLED  = False  # see _supabase_storage() docstring — timing out consistently
_FULL_REFRESH_DAYS = 7      # see REFRESH NOTE above
_RAW_BATCH_SIZE    = 50     # symbols per yf.download() call — matches the
                            # existing _BT_BATCH_SIZE convention

_REQUIRED_COLS = ["open", "high", "low", "close", "volume"]


# ─── LOCAL TIER ─────────────────────────────────────────────────────────────

_VALID_SOURCES = ("yfinance", "upstox")


def _source_suffix(source: str) -> str:
    # yfinance keeps the original unsuffixed naming so existing caches on
    # disk / in Supabase keep working with zero migration. Only non-default
    # sources get a suffix.
    return "" if source == "yfinance" else f"__{source}"


def _local_parquet_path(symbol: str, source: str = "yfinance") -> Path:
    return CACHE_DIR / f"{symbol}{_source_suffix(source)}.parquet"


def _local_meta_path(symbol: str, source: str = "yfinance") -> Path:
    return CACHE_DIR / f"{symbol}{_source_suffix(source)}.meta.json"


def _local_load(symbol: str, source: str = "yfinance") -> Optional[pd.DataFrame]:
    p = _local_parquet_path(symbol, source)
    if not p.exists():
        return None
    try:
        return pd.read_parquet(p)
    except Exception as exc:
        logger.warning("history_store: local parquet read failed for %s (%s): %s", symbol, source, exc)
        return None


def _local_save(symbol: str, df: pd.DataFrame, source: str = "yfinance") -> None:
    try:
        df.to_parquet(_local_parquet_path(symbol, source))
    except Exception as exc:
        logger.warning("history_store: local parquet write failed for %s (%s): %s", symbol, source, exc)


def _meta_load(symbol: str, source: str = "yfinance") -> dict:
    p = _local_meta_path(symbol, source)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _meta_save(symbol: str, meta: dict, source: str = "yfinance") -> None:
    try:
        _local_meta_path(symbol, source).write_text(json.dumps(meta))
    except Exception as exc:
        logger.warning("history_store: meta write failed for %s (%s): %s", symbol, source, exc)


# ─── SUPABASE STORAGE TIER (best-effort — never blocks or raises) ──────────

_bucket_status: Optional[bool] = None   # None=not checked yet, True=ready, False=gave up this process


def _ensure_bucket(client) -> bool:
    """
    Checks the history-cache bucket exists; creates it if not. Runs at most
    once per process — a permission failure won't be retried on every
    symbol's upload, it just falls back to local-only for the rest of the run.
    """
    global _bucket_status
    if _bucket_status is not None:
        return _bucket_status

    try:
        _with_timeout(client.storage.get_bucket, HISTORY_BUCKET)
        _bucket_status = True
        return True
    except Exception:
        pass  # doesn't exist (or transient, including a timeout) — try creating it next

    try:
        _with_timeout(client.storage.create_bucket, HISTORY_BUCKET, options={"public": False})
        logger.info("history_store: auto-created Supabase Storage bucket '%s'", HISTORY_BUCKET)
        _bucket_status = True
        return True
    except Exception as exc:
        msg = str(exc)
        if "already exists" in msg.lower() or "duplicate" in msg.lower():
            _bucket_status = True
            return True
        # Most likely cause: SUPABASE_KEY in st.secrets is the anon key.
        # Creating a bucket is an admin-level Storage operation and needs
        # the service_role key — the anon key will 403 here even though it
        # works fine for the table reads/writes elsewhere in this app.
        logger.warning(
            "history_store: could not auto-create Supabase Storage bucket '%s' (%s). "
            "If this looks like a permissions error, SUPABASE_KEY in st.secrets is "
            "probably the anon key — bucket creation needs the service_role key. "
            "Falling back to local-only cache for this process; create the bucket "
            "manually in the Supabase dashboard to restore durability.",
            HISTORY_BUCKET, exc,
        )
        _bucket_status = False
        return False


def _supabase_storage():
    """
    Returns the storage bucket handle, or None if unavailable for any reason.

    2026-07-16: DISABLED. Every Storage call was hitting the 15s timeout
    consistently (not just occasionally) for this project, making the
    "cache" strictly slower than a plain network fetch — the round trip to
    Supabase timed out AND a fetch still had to happen. Short-circuiting
    here keeps the local parquet tier (same-session caching, no network)
    fully working while removing Supabase from the path entirely — no
    calls, no timeouts, no log spam. Flip _SUPABASE_ENABLED back on if the
    project's connectivity gets sorted out.
    """
    if not _SUPABASE_ENABLED:
        return None
    try:
        from utils.supabase_client import get_client
        client = get_client()
        if client is None:
            return None
        if not _ensure_bucket(client):
            return None
        return client.storage.from_(HISTORY_BUCKET)
    except Exception as exc:
        logger.warning("history_store: Supabase Storage unavailable: %s", exc)
        return None


def _supabase_load(symbol: str, source: str = "yfinance") -> Optional[pd.DataFrame]:
    bucket = _supabase_storage()
    if bucket is None:
        return None
    try:
        raw = _with_timeout(bucket.download, f"{symbol}{_source_suffix(source)}.parquet")
        return pd.read_parquet(io.BytesIO(raw))
    except TimeoutError as exc:
        logger.warning("history_store: Supabase download timed out for %s (%s): %s", symbol, source, exc)
        return None
    except Exception:
        # Expected/common case: object doesn't exist yet for this symbol.
        return None


def _supabase_save(symbol: str, df: pd.DataFrame, source: str = "yfinance") -> None:
    bucket = _supabase_storage()
    if bucket is None:
        return
    try:
        buf = io.BytesIO()
        df.to_parquet(buf)
        _with_timeout(
            bucket.upload,
            f"{symbol}{_source_suffix(source)}.parquet",
            buf.getvalue(),
            {"content-type": "application/octet-stream", "upsert": "true"},
        )
    except Exception as exc:
        # Durability is a nice-to-have, not a hard dependency — never let
        # a Storage hiccup (including a timeout) take down the actual data path.
        logger.warning("history_store: Supabase Storage upload failed for %s (%s): %s", symbol, source, exc)


def _supabase_meta_load(symbol: str, source: str = "yfinance") -> dict:
    """
    Companion to _supabase_load(): the ".meta.json" sidecar (currently just
    last_full_refresh) uploaded next to "<symbol>.parquet". Needed because
    local meta lives on Streamlit Community Cloud's EPHEMERAL disk (see
    module docstring) — if only the local meta is consulted, a disk reset
    makes every symbol look stale even when Supabase has fresh data, which
    forces a full re-fetch of the ENTIRE universe on every wake/redeploy.
    That full re-fetch routinely exceeds the host's request timeout or gets
    rate-limited by Yahoo partway through, and yf_download_with_retry fails
    soft (returns an empty frame) rather than raising — so symbols that
    didn't finish simply never make it into the result dict. The backtest
    then runs to completion over whatever partial subset succeeded, with no
    exception anywhere: exactly the "finishes but with wrong/empty results"
    failure mode. Falling back to Supabase-stored meta here fixes it.
    """
    bucket = _supabase_storage()
    if bucket is None:
        return {}
    try:
        raw = _with_timeout(bucket.download, f"{symbol}{_source_suffix(source)}.meta.json")
        return json.loads(raw)
    except TimeoutError as exc:
        logger.warning("history_store: Supabase meta download timed out for %s (%s): %s", symbol, source, exc)
        return {}
    except Exception:
        return {}


def _supabase_meta_save(symbol: str, meta: dict, source: str = "yfinance") -> None:
    bucket = _supabase_storage()
    if bucket is None:
        return
    try:
        _with_timeout(
            bucket.upload,
            f"{symbol}{_source_suffix(source)}.meta.json",
            json.dumps(meta).encode("utf-8"),
            {"content-type": "application/json", "upsert": "true"},
        )
    except Exception as exc:
        logger.warning("history_store: Supabase meta upload failed for %s (%s): %s", symbol, source, exc)


# ─── RAW NETWORK FETCH (date-range based; replaces period/years fetch) ─────

def _raw_fetch_yfinance(symbols: list, start: date, end: date) -> dict:
    result: dict = {}
    for i in range(0, len(symbols), _RAW_BATCH_SIZE):
        chunk = symbols[i: i + _RAW_BATCH_SIZE]
        tickers = [f"{s}.NS" for s in chunk]
        raw = yf_download_with_retry(
            tickers,
            start=start.strftime("%Y-%m-%d"),
            end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if raw.empty:
            logger.error(
                "history_store: yf.download() returned an empty frame for this "
                "%d-symbol chunk (first: %s) — see yf_download_with_retry()'s own "
                "warning/error log (if any) just above for why", len(chunk), chunk[0],
            )
            continue
        is_multi = isinstance(raw.columns, pd.MultiIndex)
        chunk_failures = 0
        for sym, ticker in zip(chunk, tickers):
            try:
                df = raw[ticker] if is_multi else raw
                df = df.dropna(how="all")
                if df.empty:
                    continue
                df.index = _strip_tz(pd.to_datetime(df.index))
                df.columns = [c.lower() for c in df.columns]
                result[sym] = df[_REQUIRED_COLS]
            except Exception as exc:
                chunk_failures += 1
                if chunk_failures == 1:
                    # [2026-08-04 diagnostic] This used to be a bare `except
                    # Exception: continue` — every symbol in a batch could
                    # fail extraction identically and SILENTLY (0 rows
                    # merged, no warning/error anywhere) if yf.download()'s
                    # actual response shape stopped matching what this code
                    # assumes (e.g. a yfinance version changing its
                    # group_by="ticker" MultiIndex level order/keys — see
                    # yf_download_with_retry()'s own docstring for the
                    # yfinance/curl_cffi issue-tracker history this app has
                    # already hit once). Logging only the FIRST failure per
                    # chunk (not all ~50) keeps this from flooding the log
                    # the way a real structural break would if every symbol
                    # logged individually.
                    logger.error(
                        "history_store: yfinance extraction failed for %s (chunk of %d) — "
                        "%s: %s | raw.columns=%s%s",
                        sym, len(chunk), type(exc).__name__, exc,
                        list(raw.columns[:6]),
                        " (+more)" if len(raw.columns) > 6 else "",
                    )
        if chunk_failures:
            logger.error(
                "history_store: %d/%d symbol(s) in this chunk failed extraction "
                "(see first-failure detail above)", chunk_failures, len(chunk),
            )
    return result


def _raw_fetch_upstox(symbols: list, start: date, end: date) -> dict:
    # No _RAW_BATCH_SIZE chunking here — unlike yf.download(), Upstox's
    # historical-candle endpoint is one instrument per request regardless
    # of batch size, so fetch_batch_ohlcv_range_upstox() already handles
    # concurrency + throttling internally across the full symbol list.
    return upstox_client.fetch_batch_ohlcv_range_upstox(symbols, start, end)


def _raw_fetch(symbols: list, start: date, end: date, source: str = "yfinance") -> dict:
    """
    One-shot batch fetch over an explicit date range. Returns {symbol: df}
    for symbols with any data in range. Dispatches to the source-specific
    fetcher — see module docstring's SOURCE-AWARE CACHING note for why
    yfinance and Upstox results must never be mixed into the same cache
    entry.
    """
    if source == "upstox":
        return _raw_fetch_upstox(symbols, start, end)
    return _raw_fetch_yfinance(symbols, start, end)


# ─── PUBLIC ENTRY POINT ─────────────────────────────────────────────────────

def get_history(
    symbols: list,
    years: float = 1.0,
    min_bars: int = 0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    source: str = "yfinance",
) -> dict:
    """
    Returns {symbol: DataFrame} using the local+Supabase cache, doing only
    the minimum network fetch needed per symbol (nothing / tail / full).

    years:    lookback window for symbols needing a full fetch (first time
              seen, or due for periodic refresh).
    min_bars: symbols whose final merged history has fewer rows than this
              are dropped from the result (mirrors the old "not enough
              history" skip behaviour in fetch_batch_ohlcv / _fetch_bt_batch).
    progress_cb(done, total): fired after each network batch (full or tail).
    source:   "yfinance" (default, adjusted closes) or "upstox" (unadjusted
              closes). Each source has its own cache namespace — see module
              docstring's SOURCE-AWARE CACHING note. Calling with a
              different `source` for a symbol you've already cached under
              another source does NOT reuse or contaminate that cache; it's
              treated as a first-time fetch for that (symbol, source) pair.
    """
    if source not in _VALID_SOURCES:
        raise ValueError(f"source must be one of {_VALID_SOURCES}, got {source!r}")

    seen = set()
    unique = [s for s in symbols if not (s in seen or seen.add(s))]

    today = date.today()
    full_start = today - timedelta(days=int(years * 365) + 10)

    result: dict = {}
    need_full: list = []
    need_tail: dict = {}   # symbol -> tail_start date

    for sym in unique:
        df = _local_load(sym, source)
        recovered_from_supabase = False
        if df is None:
            df = _supabase_load(sym, source)
            if df is not None:
                _local_save(sym, df, source)
                recovered_from_supabase = True

        meta = _meta_load(sym, source)
        if not meta and recovered_from_supabase:
            # Local meta is gone (ephemeral disk was reset) but the data
            # itself just came back from Supabase — check Supabase's meta
            # sidecar before concluding "stale". Without this, every symbol
            # looks stale after any redeploy/sleep-wake, forcing a full
            # re-fetch of the whole universe (see _supabase_meta_load()).
            meta = _supabase_meta_load(sym, source)
            if meta:
                _meta_save(sym, meta, source)   # repopulate local cache
        last_full = meta.get("last_full_refresh")
        # 2026-07-15 BUG: staleness was purely time-based (last_full_refresh
        # within _FULL_REFRESH_DAYS), with no check that the cached RANGE
        # actually covers the `years` being requested NOW. The scanner calls
        # this with years=1, the backtest with years=3, sharing the same
        # per-symbol cache. If the scanner populated/refreshed a symbol
        # recently, the backtest's request for 3 years saw it as "fresh"
        # and only tail-fetched — permanently capping that symbol at ~1
        # year of history regardless of what the backtest asked for. This
        # produced backtests where qualifying trades only ever appeared in
        # roughly the last year, no matter how low the score threshold was
        # dropped, because there was no older data to score in the first
        # place. Fix: treat the cache as stale if its earliest cached bar
        # doesn't reach back to (approximately) full_start, independent of
        # how recently it was refreshed.
        range_insufficient = (
            df is not None
            and not df.empty
            and df.index.min().date() > full_start + timedelta(days=15)
        )
        stale = (
            df is None
            or not last_full
            or range_insufficient
            or (today - datetime.strptime(last_full, "%Y-%m-%d").date()).days >= _FULL_REFRESH_DAYS
        )

        if stale:
            need_full.append(sym)
        else:
            result[sym] = df
            last_date = df.index.max().date()
            # [2026-10-13] Re-fetch the LAST cached day when it is before
            # today, instead of starting the day after it.
            # _raw_fetch_yfinance() requests data through end+1 day, so a
            # tail fetch made during a session returns (and this function
            # persists to disk + Supabase) that day's still-forming bar. The
            # old `last_date + 1` start then never looked at that day again:
            # its partial close stayed in the cache as history until the next
            # full refresh (_FULL_REFRESH_DAYS, 7 days) and became tomorrow's
            # prev_close, so %Chg (and ATR/EMA/volume-ratio inputs) were
            # wrong -- seen on PVRINOX (+4.94% shown while down ~1.2%).
            # Overlapping rows are replaced (keep="last" below). When
            # last_date == today nothing is re-fetched, as before: today's bar
            # belongs to the live patch (update_live_cache()), and tomorrow's
            # sync heals it. No extra network calls vs. before: a symbol is
            # only selected here when last_date < today, which already
            # triggered a tail fetch.
            tail_start = last_date if last_date < today else last_date + timedelta(days=1)
            if tail_start <= today:
                need_tail[sym] = tail_start

    total_batches = (
        (len(need_full) + _RAW_BATCH_SIZE - 1) // _RAW_BATCH_SIZE
        + (len(need_tail) + _RAW_BATCH_SIZE - 1) // _RAW_BATCH_SIZE
    )
    done_batches = 0

    # --- full fetches ---
    for i in range(0, len(need_full), _RAW_BATCH_SIZE):
        chunk = need_full[i: i + _RAW_BATCH_SIZE]
        fetched = _raw_fetch(chunk, full_start, today, source)
        for sym, df in fetched.items():
            _meta = {"last_full_refresh": today.strftime("%Y-%m-%d"), "source": source}
            _local_save(sym, df, source)
            _meta_save(sym, _meta, source)
            _supabase_save(sym, df, source)
            _supabase_meta_save(sym, _meta, source)
            result[sym] = df
        done_batches += 1
        if progress_cb:
            try:
                progress_cb(done_batches, max(total_batches, 1))
            except Exception:
                pass

    # --- tail-only fetches (fetch once from the earliest needed tail_start,
    #     then trim per symbol to only append rows after ITS OWN last_date) ---
    if need_tail:
        tail_symbols = list(need_tail.keys())
        earliest_tail_start = min(need_tail.values())
        for i in range(0, len(tail_symbols), _RAW_BATCH_SIZE):
            chunk = tail_symbols[i: i + _RAW_BATCH_SIZE]
            fetched = _raw_fetch(chunk, earliest_tail_start, today, source)
            for sym in chunk:
                new_rows = fetched.get(sym)
                base_df = result.get(sym)
                if new_rows is not None and not new_rows.empty and base_df is not None:
                    merged = pd.concat([base_df, new_rows])
                    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                elif base_df is not None:
                    merged = base_df
                else:
                    continue
                _local_save(sym, merged, source)
                _supabase_save(sym, merged, source)
                result[sym] = merged
            done_batches += 1
            if progress_cb:
                try:
                    progress_cb(done_batches, max(total_batches, 1))
                except Exception:
                    pass

    if min_bars:
        result = {sym: df for sym, df in result.items() if len(df) >= min_bars}

    return result


# ─── LIVE (RAM) CACHE FOR THE SCANNER — 2026-07-16 ─────────────────────────
# PROBLEM THIS SOLVES
# --------------------
# The scanner calls scanner_engine.fetch_batch_ohlcv(), which is an
# st.cache_data(ttl=60) wrapper over get_history(). Within the 60s TTL
# window that's free — but every cache MISS (every ~60s during market
# hours, every symbol-set change, every process restart) re-runs
# get_history()'s full per-symbol routine for the WHOLE universe:
# _local_load() + _meta_load() (parquet + json open, every symbol) +
# staleness decision, even though on a typical intraday miss zero symbols
# actually need a network re-fetch (get_history()'s own tail/full logic
# already only fetches what's stale — the cost here is the disk I/O and
# staleness bookkeeping happening for all 500 symbols on every miss, not
# unnecessary network calls).
#
# get_live_history_cached() is a RAM-resident wrapper IN FRONT OF
# get_history() — it does not reimplement or bypass get_history()'s
# local/Supabase tiers or its full-vs-tail-vs-nothing network decision.
# get_history() remains the single owner of "does this symbol's cached
# EOD history need a network fetch", used identically by the backtester
# (direct call, never touches this cache) and the scanner (via this
# wrapper). This function only decides "does the scanner's RAM copy need
# to be resynced from get_history() at all", which is a coarser, cheaper
# question answered once per process per calendar day in the common case
# — not once per scan.
#
# Today's live/intraday bar is a SEPARATE concern (see update_live_cache()
# below) and is intentionally not handled here: whether a symbol has
# today's bar yet has nothing to do with EOD cache staleness, and folding
# live-quote logic into this file would make it own something it has no
# business owning (Upstox/yfinance live-quote fallback semantics live in
# scanner_engine.py, which already has that logic).
_live_cache: dict = {}   # {source: {"data": {symbol: DataFrame}, "loaded_date": date}}
_LIVE_CACHE_LOCK = threading.Lock()

# [Live-price staleness fix] Today's-bar presence (checked via
# get_live_history_cached's "loaded_date"/index-date logic) only tells you
# a symbol has SOME bar dated today — not when that bar's price was last
# actually refreshed from a live quote. Once a symbol got its first
# live-patched bar of the day, scanner_engine._missing_today_bar() stopped
# re-selecting it for the rest of the session, so CMP/LTP froze at
# whatever price came in on that first patch (e.g. near market open).
# This tracks a wall-clock timestamp per (source, symbol) for the last
# time update_live_cache() actually wrote a live-patched bar, so staleness
# can be judged by "how long ago" instead of just "is there a bar for
# today at all".
_live_fetch_ts: dict = {}   # {source: {symbol: epoch_seconds}}


def get_live_fetch_age(source: str, symbols) -> dict:
    """
    Returns {symbol: seconds_since_last_live_patch} for symbols that have
    been live-patched at least once this process. A symbol absent from
    the result has never been live-patched (still needs an initial fetch,
    handled the existing way via the today's-bar-missing check).
    """
    now = time.time()
    with _LIVE_CACHE_LOCK:
        ts_map = _live_fetch_ts.get(source, {})
        return {s: now - ts_map[s] for s in symbols if s in ts_map}
_flush_executor = _BoundedThreadPoolExecutor(
    max_workers=2, max_queue=20, thread_name_prefix="history-flush",
)   # [Architecture review H2 fix] max_queue=20 ~= 2 full live_scanner
    # cycles' worth of batches (10 batches/cycle) of slack before
    # dropping — enough to absorb a normal burst without ever growing
    # unboundedly.

# [Ring-buffer fix, 2026-07-27] RING_BUFFER_MAX_BARS bounds every symbol's
# RAM-resident DataFrame to a fixed number of most-recent rows. Without
# this, update_live_cache() appends one new row per symbol per trading
# day for as long as the process stays alive (Streamlit Cloud processes
# routinely run for weeks), so the live cache grew without bound — the
# leading suspect, alongside unbounded flush-queue growth (see the H2
# fix above, already bounded), behind the OOM-pattern crashes that got
# live_scanner excluded from utils.inprocess_scheduler's background
# threads (2026-07-24). 280 covers the longest lookback any scoring
# stage actually needs — utils/structural_levels.py's 252-trading-day
# window — with ~28 bars of slack for holidays/weekends inside that
# span, so trimming to this cap changes memory behaviour only, never
# indicator output. Applied uniformly regardless of `years` requested,
# since the live scanner (the only caller of get_live_history_cached /
# update_live_cache) never legitimately needs more than this; the
# backtester and other years=3/5 callers go through get_history()
# directly and are untouched by this cap.
RING_BUFFER_MAX_BARS = 280


def flush_queue_backlog_pct() -> float:
    """Public accessor for utils.scan_health_monitor — current background
    parquet-flush queue depth as a fraction (0.0-1.0) of its capacity,
    without other modules reaching into the private _flush_executor."""
    return _flush_executor.backlog_pct()


def _trim_to_ring_buffer(df):
    """Keep only the most recent RING_BUFFER_MAX_BARS rows of `df`."""
    if df is None:
        return df

    if len(df) <= RING_BUFFER_MAX_BARS:
        return df

    # Must copy: iloc row slices can retain the full underlying NumPy buffers.
    return df.iloc[-RING_BUFFER_MAX_BARS:].copy()


def get_live_history_cached(
    symbols: list,
    years: float = 1.0,
    min_bars: int = 0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    source: str = "yfinance",
    force_refresh: bool = False,
) -> dict:
    """
    In-memory front end for get_history(), scoped to the live scanner.

    Keeps one {symbol: DataFrame} dict per source in RAM for the life of
    the process. get_history() (i.e. disk I/O) is only touched when:
      - this is the first call for `source` this process, or
      - the calendar date has rolled over since the RAM cache was last
        synced (a new trading day may need a full get_history() pass —
        note this is independent of, and does not change, get_history()'s
        own _FULL_REFRESH_DAYS logic), or
      - `symbols` includes symbols not yet held in RAM (e.g. universe
        grew), in which case ONLY the missing symbols are fetched, or
      - force_refresh=True.
    Otherwise this returns straight from RAM with zero disk I/O.

    Every DataFrame held here (and patched by update_live_cache()) is
    trimmed to RING_BUFFER_MAX_BARS most-recent rows — see that
    constant's comment for why and for the lookback it's sized against.

    Does not include today's live/intraday bar — see update_live_cache().
    """
    if source not in _VALID_SOURCES:
        raise ValueError(f"source must be one of {_VALID_SOURCES}, got {source!r}")
    if not symbols:
        return {}

    today = date.today()
    unique = set(symbols)

    with _LIVE_CACHE_LOCK:
        state = _live_cache.get(source)
        stale_by_day = state is None or state["loaded_date"] != today
        needs_sync = force_refresh or stale_by_day or not unique.issubset(state["data"].keys())
        if not needs_sync:
            return {s: state["data"][s] for s in symbols if s in state["data"]}
        to_fetch = list(symbols) if (force_refresh or stale_by_day) else \
            [s for s in symbols if s not in state["data"]]

    # get_history() runs OUTSIDE the lock — it can be slow (network fetch
    # for stale/new symbols) and must not block other threads/sessions
    # from reading the existing RAM cache while it runs.
    fetched = get_history(to_fetch, years=years, min_bars=0,
                           progress_cb=progress_cb, source=source)

    fetched = {s: _trim_to_ring_buffer(df) for s, df in fetched.items()}

    with _LIVE_CACHE_LOCK:
        state = _live_cache.get(source)
        if state is None or state["loaded_date"] != today:
            state = {"data": {}, "loaded_date": today}
            _live_cache[source] = state
        state["data"].update(fetched)
        result = {s: state["data"][s] for s in symbols if s in state["data"]}

    if min_bars:
        pre_filter_keys = set(result.keys())
        result = {s: df for s, df in result.items() if len(df) >= min_bars}
        thin = pre_filter_keys - result.keys()
        if thin:
            # [2026-08-25 diagnostic] Previously silent — a symbol landing
            # here (present in the RAM/disk cache but with fewer than
            # min_bars rows) simply vanished from the scanner's `all_data`
            # for the rest of run_scanner(), no log line anywhere. Logging
            # it here is what makes "why is symbol X missing from the Live
            # Scanner / NSE Top Gainers" answerable from the deploy log
            # instead of requiring a manual _local_load()/_meta_load() probe.
            logger.warning(
                "history_store: %d symbol(s) dropped by min_bars=%d filter "
                "(cached history too short — check for a stuck/failing tail "
                "fetch or a genuinely new listing): %s",
                len(thin), min_bars, sorted(thin),
            )
    missing = set(symbols) - result.keys()
    if missing:
        # Symbols requested but absent from `result` even before the
        # min_bars filter — get_history() returned nothing for them at all
        # (see history_store: extraction-failure / empty-frame ERROR logs
        # from _raw_fetch_yfinance for the specific reason, if any fired).
        logger.warning(
            "history_store: %d symbol(s) requested but not returned by "
            "get_live_history_cached at all (source=%s): %s",
            len(missing), source, sorted(missing),
        )
    return result


def cached_symbols(source: str) -> set:
    """Symbols already held in RAM for `source` today. Never loads anything."""
    with _LIVE_CACHE_LOCK:
        state = _live_cache.get(source)
        if state is None or state["loaded_date"] != date.today():
            return set()
        return set(state["data"])


def update_live_cache(source: str, patched: dict, dirty_symbols) -> None:
    """
    Writes today's live-patched bars (from
    scanner_engine._patch_live_prices()) back into the RAM cache, and
    schedules a background, fire-and-forget parquet write for only the
    symbols that actually changed.

    `patched` is the caller's full {symbol: DataFrame} for this scan
    (already live-patched) — it's merged onto the existing RAM state
    (not used to replace it outright), so a scan over a subset of the
    universe never evicts symbols this call didn't touch. `dirty_symbols`
    scopes the parquet write to the symbols whose today's-bar actually
    changed, so a flush doesn't rewrite all 500 files after every scan.

    The user never waits on this — it runs after results are already
    scored, on a background thread. If the process dies before a flush
    completes, the worst case is re-fetching that symbol's tail next
    boot, not a corrupted cache: _local_save() only ever writes a
    complete DataFrame, never a partial one.

    [Architecture review H2 fix, 2026-07-25] The flush is submitted via
    _BoundedThreadPoolExecutor.submit_or_drop(), which DROPS this flush
    (logged, non-fatal — see _BoundedThreadPoolExecutor's docstring)
    rather than queuing it if the background queue is already at
    capacity, instead of the previous unbounded ThreadPoolExecutor
    queue that could grow without limit under sustained load.
    """
    if source not in _VALID_SOURCES or not patched:
        return

    today = date.today()
    with _LIVE_CACHE_LOCK:
        state = _live_cache.get(source)
        if state is None or state["loaded_date"] != today:
            merged = dict(patched)
        else:
            merged = dict(state["data"])
            merged.update(patched)
        # Ring-buffer trim — see RING_BUFFER_MAX_BARS above. This is the
        # path that grows by one row/symbol/day for the life of the
        # process, so it's the one that actually needs trimming on every
        # call, not just at daily resync.
        merged = {s: _trim_to_ring_buffer(df) for s, df in merged.items()}
        _live_cache[source] = {"data": merged, "loaded_date": today}

    dirty = set(dirty_symbols) & set(patched.keys())
    if not dirty:
        return

    # Stamp every symbol whose bar actually changed this call — this is
    # what get_live_fetch_age() reads to judge staleness by elapsed time
    # instead of by calendar date. Reset alongside the RAM cache's own
    # daily rollover so a new day starts with a clean slate.
    # Stale timestamps from a prior day are harmless: a symbol without
    # today's bar yet is still caught by _missing_today_bar()'s date
    # check before get_live_fetch_age() is ever consulted for it, so an
    # old timestamp just gets overwritten on that symbol's first patch
    # of the new day — no explicit reset needed here.
    now = time.time()
    with _LIVE_CACHE_LOCK:
        ts_map = _live_fetch_ts.setdefault(source, {})
        for sym in dirty:
            ts_map[sym] = now

    def _flush():
        for sym in dirty:
            try:
                _local_save(sym, patched[sym], source)
            except Exception as exc:
                logger.warning(
                    "history_store: background flush failed for %s (%s): %s",
                    sym, source, exc,
                )

    _flush_executor.submit_or_drop(_flush)
