"""
upstox_client.py — shared Upstox auth, instrument resolution, and OHLCV fetch.

WHY THIS EXISTS
----------------
app.py's "Upstox Pilot Check" expander proves the access token works and can
resolve a symbol -> instrument_key -> LTP. It's a standalone sanity check —
nothing else in the app calls it. scanner_engine.fetch_ohlcv() / fetch_batch_ohlcv()
and history_store.get_history() are still 100% yfinance.

This module is the actual data-fetch path: fetch_ohlcv_upstox() returns the
SAME shape as scanner_engine.fetch_ohlcv() — a DataFrame indexed by date with
lowercase [open, high, low, close, volume] columns — so it can be dropped in
anywhere fetch_ohlcv() is currently called, or passed into history_store as
an alternate source, without touching any downstream indicator/scoring code.

WHAT THIS DOES NOT SOLVE YET
------------------------------
Token lifecycle. An Upstox access_token expires at 3:30 AM every day
regardless of when it was issued. This module reads whatever token is
currently in st.secrets/.env at call time — it does not refresh it. Until
there's a scheduled re-auth step, this is a "refresh the token every
morning" data source, not an unattended-cron-safe one. is_token_expired()
below at least lets callers *detect* that case instead of silently getting
empty DataFrames back.

RATE LIMITS
-----------
Unlike yf.download(), Upstox's historical-candle endpoint is one instrument
per request — there is no multi-symbol batch call. fetch_batch_ohlcv_upstox()
throttles + retries per symbol; tune _MAX_WORKERS / _MIN_SPACING_S if you hit
429s at your Upstox plan's rate limit.

The market-quote endpoints (LTP/OHLC/full quotes) are different: Upstox
supports up to 500 instrument_keys per request as a comma-separated list.
fetch_batch_today_ohlc_upstox() uses that batched form (2026-07-16), not
the throttled per-symbol pattern — see _fetch_quotes_batch() below.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import streamlit as st

logger = logging.getLogger(__name__)

BASE_URL = "https://api.upstox.com"
_INSTRUMENT_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.csv.gz"

# 2026-09 [SENSEX-futures fix]: Upstox publishes instrument files PER
# EXCHANGE, not one universal file — NSE.csv.gz never has, and never will
# have, a BSE-listed row in it. SENSEX derivatives (both futures AND
# options) trade on BSE's F&O segment (exchange code "BFO", per Upstox's
# own exchange appendix), which is bundled inside the BSE file, not NSE's.
# _index_futures_contracts() below was searching NSE.csv.gz for a SENSEX
# FUTIDX row under every name variant we could think of
# (_INDEX_FUTURES_NAME_CANDIDATES) and always came up empty — not because
# the name guess was wrong, but because the row was never in that file to
# begin with. Confirmed against Upstox's docs (upstox.com/developer/
# api-documentation/instruments): there is no separate per-segment BFO
# file; BSE.json.gz is the one that carries it.
#
# JSON, not CSV: Upstox's docs also flag the CSV instrument files as
# deprecated in favour of JSON ("Use Instruments data in JSON format
# instead of CSV... The CSV format for instruments files is being
# deprecated."). NSE.csv.gz above is left as-is (it's still live and
# everything else in this module depends on its exact column names), but
# this new BSE loader is added directly in JSON to avoid immediately
# inheriting a format Upstox has already announced is going away.
_BSE_INSTRUMENT_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz"

# period strings this app passes around, mapped to a lookback in days.
# Extend if a caller starts using a period not listed here (mirrors
# scanner_engine._PERIOD_TO_YEARS).
_PERIOD_TO_DAYS = {"3mo": 95, "6mo": 190, "1y": 375, "2y": 740, "5y": 1850}

# ── throttling ───────────────────────────────────────────────────────────
# Upstox's standard (non-order) APIs — which covers historical-candle and
# market-quote, both used here — are documented at 25 req/s, 250/min per
# user/API (https://upstox.com/developer/api-documentation/rate-limiting/;
# corroborated by Upstox community threads reporting the same 25/s,
# 250/min figures for non-websocket usage). We stay well under that
# ceiling rather than right up against it, since:
#   (a) app.py's "Upstox Pilot Check" and pages/data_source_check.py can
#       run concurrently with a scanner batch and share the same 25/s
#       per-user budget — not per-process — so headroom matters more
#       than squeezing out max throughput;
#   (b) 429 backoff cost (_RETRY_BASE_S * 2^attempt) is much more
#       expensive than the marginal time saved by racing closer to 25/s.
# 12 workers at a 50ms floor between request *starts* caps sustained
# throughput at 20/s — 80% of the documented limit — while previously
# 6 workers / 120ms floor capped it at just over 8/s, far below what the
# account is actually allowed. If you're on a plan with different limits,
# adjust these two numbers; nothing else needs to change.
_MAX_WORKERS      = 6      # concurrent historical-candle / quote requests
# [Blunt RAM fix, 2026-08-03] was 12 -- halved to cut peak concurrent
# fetch-buffer memory (each worker thread holds its own in-flight
# response/DataFrame until it returns). See utils/memory_profiler.py's
# 2026-08-03 RSS reading: 886MB actual vs ~150MB accounted-for by
# Python's own GC-tracked objects -- the gap points at native buffers
# (numpy arrays, HTTP response bodies) held by concurrently-running
# threads, which this pool size directly controls.
_MIN_SPACING_S     = 0.05   # floor between request *starts*, process-wide (~20 req/s)
_MAX_RETRIES       = 3
_RETRY_BASE_S      = 1.5

from utils.upstox_budget import BUDGET as _BUDGET   # noqa: E402  (shared per-minute / per-30-min budget)

_spacing_lock = threading.Lock()
_last_call_ts = [0.0]


def _wait_for_spacing(tag: str = "http") -> bool:
    """Space request STARTS (~20/s) and reserve a slot in the shared per-minute / per-30-minute budget
    (utils.upstox_budget). Returns False when the budget refused the call: the caller must NOT send it."""
    with _spacing_lock:
        elapsed = time.monotonic() - _last_call_ts[0]
        if elapsed < _MIN_SPACING_S:
            time.sleep(_MIN_SPACING_S - elapsed)
        _last_call_ts[0] = time.monotonic()
    return _BUDGET.acquire(tag)


# ══════════════════════════════════════════════════════════════════
#  AUTH
# ══════════════════════════════════════════════════════════════════

def get_upstox_token() -> str | None:
    """Looks in st.secrets first (Streamlit Cloud), then falls back to
    an environment variable / local .env (UPSTOX_ACCESS_TOKEN)."""
    try:
        token = st.secrets.get("UPSTOX_ACCESS_TOKEN")
        if token:
            return token
    except Exception:
        pass
    import os
    return os.environ.get("UPSTOX_ACCESS_TOKEN")


_TOKEN_META_PATH = Path(".ms_history_cache") / "upstox_token.meta.json"


def _load_token_first_seen(token: str) -> datetime:
    """Returns the timestamp this exact token value was first observed,
    persisting it on first sight. This is the only way to approximate
    "when was this token issued" without decoding the JWT — Upstox
    access tokens are opaque bearer strings with no local introspection.
    If the token string changes (user pasted a fresh one), the first-seen
    clock resets, which is exactly what we want."""
    now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)
    try:
        _TOKEN_META_PATH.parent.mkdir(parents=True, exist_ok=True)
        if _TOKEN_META_PATH.exists():
            meta = json.loads(_TOKEN_META_PATH.read_text())
            if meta.get("token") == token and meta.get("first_seen"):
                return datetime.fromisoformat(meta["first_seen"])
        # New/unknown token — record now as its first-seen time.
        _TOKEN_META_PATH.write_text(json.dumps({
            "token": token,
            "first_seen": now_ist.isoformat(),
        }))
    except Exception:
        logger.debug("Could not persist Upstox token metadata", exc_info=True)
    return now_ist


def is_token_expired() -> bool:
    """Upstox access tokens expire 3:30 AM IST the day *after* they're
    checked out — regardless of generation time. There's no expiry claim
    to introspect locally without decoding the JWT payload, so we
    approximate issuance time as "the first time this app process saw
    this exact token string" (persisted in _TOKEN_META_PATH) and compare
    against the next 3:30 AM IST boundary after that.

    NOTE: the previous implementation computed `now > cutoff and
    now.hour >= 4`, where `cutoff` was always *today's* 3:30 AM. Since
    `now > today's 3:30 AM` is true for essentially the entire day
    (00:00-03:29 excepted), that condition was true almost around the
    clock — meaning a token refreshed at 9 AM was immediately treated as
    "expired" for the rest of the day, and every Upstox batch fetch
    call (fetch_batch_ohlcv_upstox / fetch_batch_ohlcv_range_upstox)
    short-circuited to an empty dict. That's the root cause of "upstox
    empty" showing up for every symbol regardless of token validity.
    """
    token = get_upstox_token()
    if not token:
        return True

    now_ist = datetime.utcnow() + timedelta(hours=5, minutes=30)
    first_seen = _load_token_first_seen(token)

    # Next 3:30 AM IST strictly after first_seen.
    expiry = first_seen.replace(hour=3, minute=30, second=0, microsecond=0)
    if expiry <= first_seen:
        expiry += timedelta(days=1)

    # Best-effort only: a 401 from the API is still the authoritative
    # signal — this is advisory, meant to avoid burning retries against
    # a token we're fairly confident is dead.
    return now_ist >= expiry


def _auth_headers() -> dict | None:
    token = get_upstox_token()
    if not token:
        return None
    return {"Accept": "application/json", "Authorization": f"Bearer {token}"}


# ══════════════════════════════════════════════════════════════════
#  INSTRUMENT RESOLUTION
# ══════════════════════════════════════════════════════════════════

_master_generation = 0      # bumped on every instrument-master download (NSE or BSE)


def _note_master_download() -> None:
    global _master_generation
    _master_generation += 1


@st.cache_data(ttl=86400, show_spinner=False)
def load_nse_instrument_master() -> pd.DataFrame:
    """Downloads Upstox's NSE instrument master (refreshed daily by
    Upstox) so plain stock names like 'RELIANCE' can be resolved to the
    instrument_key Upstox's API actually requires
    (e.g. NSE_EQ|INE002A01018).

    2026-07-20: added row-count/instrument_type-distribution logging —
    this file has been reported blank/truncated by Upstox before (their
    own community forum has multiple such reports), and the CSV format
    is being deprecated by Upstox in favour of JSON, so a silently
    near-empty or malformed download here is a real, recurring failure
    mode. Previously there was zero visibility into this: fo_eligible_
    symbols() (and everything downstream of it — the entire Stage 0
    Universe) would just silently work with whatever came back, with no
    signal that the source data itself had collapsed to a handful of
    rows until the funnel's final output looked wrong two stages later.
    """
    resp = requests.get(_INSTRUMENT_MASTER_URL, timeout=15)
    resp.raise_for_status()
    with gzip.open(io.BytesIO(resp.content)) as f:
        df = pd.read_csv(f)
    df.columns = [c.strip().lower() for c in df.columns]

    type_col = next((c for c in ("instrument_type", "instrumenttype") if c in df.columns), None)
    logger.info("[InstrumentMaster] downloaded %d rows, %d bytes gzipped, columns=%s",
                len(df), len(resp.content), list(df.columns))
    if type_col is not None:
        counts = df[type_col].astype(str).str.upper().value_counts()
        logger.info("[InstrumentMaster] instrument_type distribution (top 10): %s",
                    counts.head(10).to_dict())
    else:
        logger.warning("[InstrumentMaster] no instrument_type/instrumenttype column found at all — "
                        "columns were: %s", list(df.columns))
    if len(df) < 1000:
        logger.warning("[InstrumentMaster] only %d rows — Upstox's NSE.csv.gz has been reported "
                        "blank/truncated before; expected tens of thousands of rows for the full "
                        "NSE instrument set. Downstream universes (fo_eligible_symbols(), "
                        "resolve_instrument_key()) will be built from this same undersized data.", len(df))
    _note_master_download()
    return df


@st.cache_data(ttl=86400, show_spinner=False)
def load_bse_instrument_master() -> pd.DataFrame:
    """Downloads Upstox's BSE instrument master — the BSE counterpart to
    load_nse_instrument_master() above, added specifically so
    _index_futures_contracts() can find SENSEX's FUTIDX (and, if ever
    needed, OPTIDX) rows, which live here and NOT in the NSE file (see
    the _BSE_INSTRUMENT_MASTER_URL comment for why). Deliberately its own
    separate cached function rather than a parameter on the NSE loader:
    the two files are unrelated downloads with unrelated refresh/failure
    modes, and every other caller of load_nse_instrument_master() only
    ever wants NSE-listed rows (stocks, NIFTY, BANKNIFTY) — merging them
    into one dataframe would make every existing `name`-based lookup in
    this module a little more likely to collide across exchanges for no
    benefit to those callers.

    JSON (not CSV, see module-level comment above) — parsed the same
    defensive way as the NSE loader: lowercase columns, log row count +
    instrument_type distribution, warn on a suspiciously small file.
    """
    resp = requests.get(_BSE_INSTRUMENT_MASTER_URL, timeout=15)
    resp.raise_for_status()
    with gzip.open(io.BytesIO(resp.content)) as f:
        df = pd.read_json(f)
    df.columns = [c.strip().lower() for c in df.columns]

    type_col = next((c for c in ("instrument_type", "instrumenttype") if c in df.columns), None)
    logger.info("[BSEInstrumentMaster] downloaded %d rows, %d bytes gzipped, columns=%s",
                len(df), len(resp.content), list(df.columns))
    if type_col is not None:
        counts = df[type_col].astype(str).str.upper().value_counts()
        logger.info("[BSEInstrumentMaster] instrument_type distribution (top 10): %s",
                    counts.head(10).to_dict())
    else:
        logger.warning("[BSEInstrumentMaster] no instrument_type/instrumenttype column found at all — "
                        "columns were: %s", list(df.columns))
    if len(df) < 100:
        logger.warning("[BSEInstrumentMaster] only %d rows — unexpectedly small for a full BSE "
                        "instrument set. SENSEX futures/options resolution will be built from this "
                        "same undersized data.", len(df))
    _note_master_download()
    return df


# 2026-07-20: Upstox's NSE instrument master labels the equity segment
# 'EQUITY' (confirmed via [InstrumentMaster] instrument_type distribution
# logging), not 'EQ'. Both _symbol_to_instrument_key_map() and
# fo_eligible_symbols() previously hardcoded the literal string "EQ",
# which matched zero rows — silently disabling the EQ-priority filter in
# the former (mostly harmless there, since tradingsymbol rarely collides
# across instrument types) and causing fo_eligible_symbols() to fall back
# to the entire 88k-row unfiltered file in the latter (fatal there, since
# it joins on `name`, which DOES collide — every option contract for a
# stock shares its underlying's `name`). Matching against both labels
# keeps this working if Upstox ever reverts to the shorter form.
_EQUITY_TYPE_LABELS = {"EQ", "EQUITY"}


@st.cache_resource(ttl=86400, show_spinner=False)
def _symbol_to_instrument_key_map() -> dict:
    """Builds the full symbol -> instrument_key lookup once per day
    instead of re-filtering the instrument master on every call —
    resolve_instrument_key() gets called once per symbol per scan, and
    a 500-row .str.upper() == filter x 500 symbols adds up.

    Uses st.cache_resource (not st.cache_data) deliberately: this is a
    read-only lookup table hit from resolve_instrument_key() at
    multiple call sites, many inside per-symbol worker functions
    submitted to ThreadPoolExecutor pools (fetch_stock_atm_option,
    single-symbol quote/candle fetchers, the Stage 3 ATM-option batch,
    etc.). With st.cache_data, every .get() call triggers Streamlit's
    mandatory deep-copy-on-access safety behavior — during a
    500-symbol batch with up to _MAX_WORKERS/_OC_MAX_WORKERS threads
    running concurrently, that's up to 500 full deep-copies of an
    ~88k-entry dict, several happening at once. The copies are freed
    almost immediately after each .get(), so they show up as a
    transient allocation spike (and glibc-arena fragmentation
    malloc_trim has to reclaim) rather than as live memory a profiler
    would catch. st.cache_resource returns the same object reference
    to every caller instead of copying, which is safe here because
    nothing downstream mutates the returned dict."""
    df = load_nse_instrument_master()
    symbol_col = next((c for c in ("tradingsymbol", "trading_symbol", "symbol") if c in df.columns), None)
    type_col   = next((c for c in ("instrument_type", "instrumenttype") if c in df.columns), None)
    if symbol_col is None:
        return {}
    if type_col in df.columns:
        eq = df[df[type_col].astype(str).str.upper().isin(_EQUITY_TYPE_LABELS)]
        # keep non-EQ rows too, but EQ wins ties via the update order below
        base = df
    else:
        eq = df
        base = df
    mapping = {}
    for _, row in base.iterrows():
        sym = str(row[symbol_col]).strip().upper()
        mapping.setdefault(sym, row["instrument_key"])
    for _, row in eq.iterrows():
        sym = str(row[symbol_col]).strip().upper()
        mapping[sym] = row["instrument_key"]   # EQ overrides any prior non-EQ match
    return mapping


def resolve_instrument_key(trading_symbol: str) -> str | None:
    return _symbol_to_instrument_key_map().get(trading_symbol.strip().upper())


# ══════════════════════════════════════════════════════════════════
#  HISTORICAL CANDLES
# ══════════════════════════════════════════════════════════════════

def _parse_candles_response(resp: requests.Response, instrument_key: str,
                             keep_time: bool) -> pd.DataFrame:
    """Shared candle-JSON -> DataFrame parser for both the historical and
    intraday endpoints (same response shape). `keep_time=False` (the
    original daily-bar behaviour) collapses the index to a naive date via
    .normalize() — harmless for one-bar-per-day data. `keep_time=True`
    keeps the full HH:MM timestamp, which is REQUIRED for any unit=
    "minutes"/"hours" caller (intraday 9/21 EMA etc.) — .normalize() would
    otherwise collapse every bar in a session onto the same midnight
    timestamp and silently destroy the series.
    """
    candles = resp.json().get("data", {}).get("candles", [])
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(
        candles,
        columns=["timestamp", "open", "high", "low", "close", "volume", "open_interest"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()
    df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    if not keep_time:
        df.index = df.index.normalize()
    df.index.name = None
    return df[["open", "high", "low", "close", "volume"]]


def _fetch_candles(instrument_key: str, from_date: date, to_date: date,
                    unit: str = "days", interval: str = "1",
                    keep_time: bool = False) -> pd.DataFrame:
    """
    One instrument, one request, via the v3 historical-candle endpoint:
      GET /v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date}/{from_date}
    unit in {"minutes","hours","days","weeks","months"}. days/weeks/months
    are available back to Jan 2000 — no lookback ceiling issue for the 1y/3y
    windows this app uses. minutes/hours are only available back to Jan
    2022 (Upstox v3 limit) — fine for a few days of EMA warm-up, not for
    a 1y backtest. Fail-soft: returns an empty DataFrame rather than
    raising, matching fetch_ohlcv()'s existing contract.

    keep_time: pass True for any intraday (unit="minutes"/"hours") call —
    see _parse_candles_response()'s docstring for why. Defaults to False
    so every existing daily-bar caller is untouched.
    """
    headers = _auth_headers()
    if headers is None:
        return pd.DataFrame()

    url = f"{BASE_URL}/v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date.isoformat()}/{from_date.isoformat()}"

    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        if not _wait_for_spacing("candle"):
            logger.info("Upstox request budget full -- candle fetch for %s skipped (not sent)", instrument_key)
            return pd.DataFrame()
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 429:
                _BUDGET.note_429("candle")   # global pause: every caller waits, no lockstep retries
                backoff = _RETRY_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                logger.warning("Upstox rate-limited on %s, retrying in %.1fs", instrument_key, backoff)
                time.sleep(backoff)
                continue
            if resp.status_code == 401:
                logger.warning("Upstox 401 on %s — token expired or invalid", instrument_key)
                return pd.DataFrame()
            resp.raise_for_status()
            return _parse_candles_response(resp, instrument_key, keep_time)
        except Exception as exc:
            last_exc = exc
            time.sleep(_RETRY_BASE_S * attempt)

    logger.warning("Upstox historical-candle failed for %s after %d attempts: %s",
                    instrument_key, _MAX_RETRIES, last_exc)
    return pd.DataFrame()


def _fetch_intraday_candles(instrument_key: str, unit: str = "minutes",
                             interval: str = "5") -> pd.DataFrame:
    """
    Today's (in-progress trading day) candles via the SEPARATE v3 intraday
    endpoint — this is NOT the same endpoint as _fetch_candles():
      GET /v3/historical-candle/intraday/{instrument_key}/{unit}/{interval}
    No date range params — Upstox scopes this to "current trading day"
    server-side. Returns completed bars plus the currently-forming bar.
    Always keep_time=True (see _parse_candles_response()) since this is
    inherently intraday data. Fail-soft: empty DataFrame outside market
    hours / on any error, same contract as _fetch_candles().
    """
    headers = _auth_headers()
    if headers is None:
        return pd.DataFrame()

    url = f"{BASE_URL}/v3/historical-candle/intraday/{instrument_key}/{unit}/{interval}"

    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        if not _wait_for_spacing("intraday"):
            return pd.DataFrame()
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 429:
                _BUDGET.note_429("intraday")
                backoff = _RETRY_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                logger.warning("Upstox rate-limited on intraday %s, retrying in %.1fs", instrument_key, backoff)
                time.sleep(backoff)
                continue
            if resp.status_code == 401:
                logger.warning("Upstox 401 on intraday %s — token expired or invalid", instrument_key)
                return pd.DataFrame()
            resp.raise_for_status()
            return _parse_candles_response(resp, instrument_key, keep_time=True)
        except Exception as exc:
            last_exc = exc
            time.sleep(_RETRY_BASE_S * attempt)

    logger.warning("Upstox intraday-candle failed for %s after %d attempts: %s",
                    instrument_key, _MAX_RETRIES, last_exc)
    return pd.DataFrame()


@st.cache_data(ttl=1800, max_entries=40, show_spinner=False)
def fetch_ohlcv_upstox(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """
    Drop-in counterpart to scanner_engine.fetch_ohlcv(symbol, period, interval)
    — same signature shape, same return contract (empty DataFrame if fewer
    than 60 bars or on any failure), same [open,high,low,close,volume]
    lowercase columns indexed by naive date. Only daily ("1d") is wired up;
    extend the unit/interval mapping below if intraday scanning is needed.

    2026-07-22: TTL raised from 60s to 30min. This is exclusively the
    DAILY-bars path (raises below for anything else) and is the single
    largest request count in the whole DORE F&O funnel — Stage 1 calls it
    for the full ~200-250 symbol Stage-0 universe via
    fetch_batch_ohlcv_upstox(). A 60s TTL against a panel that
    auto-refreshes every 120s (utils.dore_fo_screener via pages.dashboard's
    _DASH_AUTOREFRESH_SECS) meant every refresh was always past the TTL,
    so the ENTIRE 200-250-symbol daily-candle history got re-fetched from
    Upstox from scratch on every cycle — even though only today's
    still-forming candle actually changes intraday; the other ~5 months of
    bars are immutable. True intraday freshness for execution timing is
    Stage 2's job (fetch_batch_intraday_5m_upstox, its own separate 60s
    cache) — Stage 1's daily trend read was never the part that needed
    minute-level freshness.
    """
    if interval != "1d":
        raise NotImplementedError("fetch_ohlcv_upstox currently only supports interval='1d'")

    instrument_key = resolve_instrument_key(symbol)
    if instrument_key is None:
        # 2026-07-20: was a silent empty-DataFrame return with zero logging —
        # if resolve_instrument_key() can't match most of a symbol list (e.g.
        # a "name" vs "tradingsymbol" column mismatch for multi-word/hyphenated
        # company names — see fetch_batch_ohlcv_upstox()'s summary log for the
        # aggregate count), every one of those symbols silently vanishes from
        # the daily pool with no trace. Logging each miss here is the only way
        # to tell "no instrument_key match" apart from "fetch failed".
        logger.warning("[fetch_ohlcv_upstox] could not resolve instrument_key for %r — "
                        "check whether this symbol string matches the instrument master's "
                        "tradingsymbol column", symbol)
        return pd.DataFrame()

    days_back = _PERIOD_TO_DAYS.get(period, 375)
    to_date = date.today()
    from_date = to_date - timedelta(days=days_back)

    df = _fetch_candles(instrument_key, from_date, to_date, unit="days", interval="1")
    if df.empty or len(df) < 60:
        return pd.DataFrame()
    return df


@st.cache_data(ttl=1800, max_entries=10, show_spinner=False)
def fetch_index_ohlcv_upstox(index: str, period: str = "1y") -> pd.DataFrame:
    """
    Index counterpart to fetch_ohlcv_upstox() — historical daily OHLCV for
    "NIFTY", "BANKNIFTY", or "SENSEX" via Upstox, keyed off
    _INDEX_INSTRUMENT_KEYS instead of resolve_instrument_key() (which only
    covers NSE-listed equities, not indices). Used by Market Intelligence
    (DORE's own indicator computation on the index) and, when the Scanner
    Data Source setting is "upstox", by the scanner's Nifty benchmark
    fetch (utils.scanner_engine.fetch_nifty/fetch_nifty_ohlcv) so the
    Relative Strength / regime benchmark comes from the same provider as
    the stock data it's being compared against.

    Same return contract as fetch_ohlcv_upstox(): empty DataFrame if fewer
    than 60 bars or on any failure — callers should fall back to another
    source rather than treat this as fatal.
    """
    instrument_key = _INDEX_INSTRUMENT_KEYS.get(index.upper())
    if instrument_key is None:
        return pd.DataFrame()

    days_back = _PERIOD_TO_DAYS.get(period, 375)
    to_date   = date.today()
    from_date = to_date - timedelta(days=days_back)

    df = _fetch_candles(instrument_key, from_date, to_date, unit="days", interval="1")
    if df.empty or len(df) < 60:
        return pd.DataFrame()
    return df


# ══════════════════════════════════════════════════════════════════
#  INTRADAY 5-MINUTE OHLCV + 9/21 EMA (index only — NIFTY/SENSEX/BANKNIFTY)
# ══════════════════════════════════════════════════════════════════
#
# For DORE's Stage 3b "riding vs chopping" read, which wants the classic
# fast-scalping 9/21 EMA pair on a 5-minute chart of the underlying INDEX
# (not the option premium — premium bounces on IV/theta/delta noise, not
# clean trend structure; not the futures contract — avoids basis/roll
# handling near expiry for no benefit here).
#
# Two separate Upstox endpoints are needed and stitched together:
#   - _fetch_candles(..., unit="minutes") for prior-day WARM-UP bars
#     (EMA21 needs several multiples of its period to settle — a bare
#     today's-session-so-far series gives a noisy/meaningless EMA for the
#     first ~hour of every day).
#   - _fetch_intraday_candles(...) for TODAY's session (completed bars +
#     the currently-forming one) — historical-candle does not include the
#     live/in-progress day at all, that's what this second endpoint is for.
# The EMA itself is a continuous rolling series across day boundaries
# (the standard charting-platform convention) — NOT reset at each day's
# open, which would just recreate the same noisy-first-hour problem daily.

_INTRADAY_EMA_WARMUP_DAYS = 5   # trading-day lookback for EMA9/21 warm-up
                                 # history — ~5 sessions * ~75 5m bars/session
                                 # = ~375 bars, comfortably enough for a
                                 # 9/21-period EMA to have converged.


def _fetch_intraday_5m_by_key(instrument_key: str) -> pd.DataFrame:
    """Instrument-key-generic core: warm-up history + today's session,
    stitched into one continuous 5-minute series. Works for an index
    instrument_key (_INDEX_INSTRUMENT_KEYS) or a stock instrument_key
    (resolve_instrument_key()) identically — see
    fetch_index_intraday_5m_upstox() / fetch_stock_intraday_5m_upstox()
    for the thin symbol-resolving wrappers callers should actually use.
    """
    to_date = date.today() - timedelta(days=1)   # historical-candle excludes today by design
    from_date = to_date - timedelta(days=_INTRADAY_EMA_WARMUP_DAYS * 3)  # *3 to clear weekends/holidays

    warmup_df = _fetch_candles(instrument_key, from_date, to_date,
                                unit="minutes", interval="5", keep_time=True)
    today_df = _fetch_intraday_candles(instrument_key, unit="minutes", interval="5")

    if warmup_df.empty and today_df.empty:
        return pd.DataFrame()

    combined = pd.concat([warmup_df, today_df])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


def _ema9_21_from_df(df: pd.DataFrame) -> Optional[dict]:
    """Shared EMA9/21-from-5m-series computation — used by both the
    index and stock EMA fetchers below."""
    if df.empty or len(df) < 21:
        return None
    ema9_series = df["close"].ewm(span=9, adjust=False).mean()
    ema21_series = df["close"].ewm(span=21, adjust=False).mean()
    return {
        "price": float(df["close"].iloc[-1]),
        "ema9":  float(ema9_series.iloc[-1]),
        "ema21": float(ema21_series.iloc[-1]),
    }


def fetch_index_intraday_5m_upstox(index: str) -> pd.DataFrame:
    """5-minute OHLCV for "NIFTY"/"BANKNIFTY"/"SENSEX", warm-up history +
    today's session stitched into one continuous series, indexed by full
    (date+time) timestamp. Empty DataFrame outside market hours (no
    intraday data yet) or on any failure — callers should treat that as
    "no fresh intraday read available" rather than fatal, same fail-soft
    contract as the rest of this module.
    """
    instrument_key = _INDEX_INSTRUMENT_KEYS.get(index.upper())
    if instrument_key is None:
        return pd.DataFrame()
    return _fetch_intraday_5m_by_key(instrument_key)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_index_ema9_21(index: str) -> Optional[dict]:
    """Latest 9-period / 21-period EMA (5-minute chart) for an index,
    plus the price they were computed on — e.g.
      {"price": 24123.4, "ema9": 24110.2, "ema21": 24095.8}
    None if there's no intraday data available (market closed, token
    expired, endpoint failure) — caller should leave DOREInput's
    ema9/ema21 at their neutral defaults in that case rather than treat
    this as fatal. Cached 60s: a 5-minute bar doesn't need sub-minute
    freshness, and this keeps a busy dashboard from re-fetching the full
    warm-up window on every rerun.
    """
    return _ema9_21_from_df(fetch_index_intraday_5m_upstox(index))


# ── STOCK-LEVEL (500-stock universe) — GATED, not a blanket fetch ────
#
# 2026-07-20: same 9/21 EMA read as above, but for individual stocks.
# DELIBERATELY NOT exposed as "fetch for all 500" — the historical-candle
# endpoint is single-instrument-per-request with no batch variant (Upstox's
# own docs are explicit: "comma-separated values or multiple identifiers
# are not supported"), so 500 names * 2 calls each (warm-up + today) is
# ~1,000 single-instrument requests against a documented 25 req/s / 250-
# per-minute account-wide ceiling — shared with everything else the app
# does. See utils.dore_engine.select_symbols_for_intraday_ema() for the
# gate this is meant to be called AFTER (only names whose Stage 1 Market
# Bias already cleared NEUTRAL using data already sitting in memory from
# the day's scan — zero extra network calls to compute that gate).

def fetch_stock_intraday_5m_upstox(symbol: str) -> pd.DataFrame:
    """Stock counterpart to fetch_index_intraday_5m_upstox() — same
    contract, keyed off resolve_instrument_key() instead of
    _INDEX_INSTRUMENT_KEYS. Not cached itself; fetch_batch_ema9_21_upstox()
    below is the intended entry point for the stock path (single-symbol
    calls are only useful for ad-hoc debugging)."""
    instrument_key = resolve_instrument_key(symbol)
    if instrument_key is None:
        return pd.DataFrame()
    return _fetch_intraday_5m_by_key(instrument_key)


def fetch_batch_ema9_21_upstox(symbols: list, progress_cb=None) -> dict:
    """Concurrent EMA9/21 fetch for a (already-gated, short) list of
    stock symbols — mirrors fetch_batch_ohlcv_upstox()'s ThreadPoolExecutor
    + per-request throttle pattern, since there's no multi-symbol
    historical-candle call to batch these into one request.

    Caller is responsible for gating `symbols` down from the full 500
    first — see select_symbols_for_intraday_ema() in dore_engine.py. This
    function does not gate or cap the list itself; passing all 500 in
    here will genuinely fire ~1,000 requests and likely trip Upstox's
    rate limit despite the built-in throttle/backoff.

    Returns {symbol: {"price", "ema9", "ema21"}} for whatever came back —
    symbols with no intraday data (market closed, illiquid/no recent
    bars, fetch failure) are simply omitted, matching fetch_batch_
    ohlcv_upstox()'s fail-soft-per-symbol contract.
    """
    if not symbols:
        return {}
    if is_token_expired():
        logger.warning("Upstox token likely expired (past 3:30 AM IST) — skipping intraday EMA batch fetch")
        return {}

    result: dict = {}
    done = 0
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        futures = {
            pool.submit(lambda s: _ema9_21_from_df(fetch_stock_intraday_5m_upstox(s)), sym): sym
            for sym in symbols
        }
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                ema = fut.result()
                if ema is not None:
                    result[sym] = ema
            except Exception as exc:
                logger.warning("Upstox intraday EMA9/21 fetch failed for %s: %s", sym, exc)
            done += 1
            if progress_cb:
                progress_cb(done, len(symbols))
    return result


def fetch_batch_intraday_5m_upstox(symbols: list, progress_cb=None) -> dict:
    """Concurrent full 5-minute OHLCV fetch for a MIXED list of index
    and/or stock symbols — same ThreadPoolExecutor + throttle pattern as
    fetch_batch_ema9_21_upstox(), but returns the whole DataFrame per
    symbol rather than just the EMA9/21 numbers, for callers that need
    more than the EMA read (VWAP/ORB/NR7/volume expansion etc. — see
    utils.dore_fo_screener.execution_features_from_intraday_5m()).

    2026-07-20: added specifically to fix utils.dore_fo_screener.
    stage2_execution_qualification(), which was fetching intraday data
    ONE SYMBOL AT A TIME in a sequential for-loop despite claiming to be
    "batched" — 50-70 symbols * 2 calls each, sequential, burns through
    Upstox's 25 req/s / 250-per-min ceiling fast enough that most calls
    after the first handful can start 429-ing, which silently collapses
    the Stage 2 survivor count (a failed fetch -> {} execution features
    -> NOT_READY). This function fixes that by fetching concurrently
    instead, same as the rest of this module's batch fetchers.

    Index membership is resolved via _INDEX_INSTRUMENT_KEYS rather than
    importing dore_fo_screener's _INDICES tuple, to avoid a circular
    import (dore_fo_screener already imports from this module).

    Returns {symbol: DataFrame} — symbols with no intraday data (market
    closed, fetch failure, illiquid/no recent bars) are simply omitted,
    same fail-soft-per-symbol contract as every other batch fetcher here.
    """
    if not symbols:
        return {}
    if is_token_expired():
        logger.warning("Upstox token likely expired (past 3:30 AM IST) — skipping intraday batch fetch")
        return {}

    def _fetch_one(sym: str) -> pd.DataFrame:
        if sym.upper() in _INDEX_INSTRUMENT_KEYS:
            return fetch_index_intraday_5m_upstox(sym)
        return fetch_stock_intraday_5m_upstox(sym)

    result: dict = {}
    done = 0
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        futures = {pool.submit(_fetch_one, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                df = fut.result()
                if df is not None and not df.empty:
                    result[sym] = df
            except Exception as exc:
                logger.warning("Upstox intraday 5m batch fetch failed for %s: %s", sym, exc)
            done += 1
            if progress_cb:
                progress_cb(done, len(symbols))
    return result


def fetch_ohlcv_range_upstox(symbol: str, start: date, end: date) -> pd.DataFrame:
    """
    Date-range counterpart to fetch_ohlcv_upstox(), for callers (history_store)
    that manage their own caching and need an explicit [start, end] window
    rather than a period string. No st.cache_data here on purpose —
    history_store already caches at the parquet/Supabase layer; caching
    again here would just add a second, harder-to-invalidate cache in front
    of it.
    """
    instrument_key = resolve_instrument_key(symbol)
    if instrument_key is None:
        return pd.DataFrame()
    return _fetch_candles(instrument_key, start, end, unit="days", interval="1")


def fetch_batch_ohlcv_range_upstox(symbols: list, start: date, end: date,
                                    progress_cb=None) -> dict:
    """
    Date-range counterpart to fetch_batch_ohlcv_upstox() — same concurrent
    per-symbol throttled fetch (no multi-symbol historical-candle call
    exists), but takes an explicit window instead of a period string.
    Returns {symbol: df} for symbols with any data in range, matching
    history_store._raw_fetch()'s contract.
    """
    if not symbols:
        return {}
    if is_token_expired():
        logger.warning("Upstox token likely expired (past 3:30 AM IST) — skipping range fetch")
        return {}

    result: dict = {}
    done = 0
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        futures = {
            pool.submit(fetch_ohlcv_range_upstox, sym, start, end): sym
            for sym in symbols
        }
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                df = fut.result()
                if not df.empty:
                    result[sym] = df
            except Exception as exc:
                logger.warning("Upstox range fetch failed for %s: %s", sym, exc)
            done += 1
            if progress_cb:
                progress_cb(done, len(symbols))
    return result


def fetch_batch_ohlcv_upstox(symbols: list, period: str = "1y", interval: str = "1d",
                              progress_cb=None) -> dict:
    """
    Concurrent per-symbol fetch (there's no multi-symbol historical-candle
    call). Mirrors fetch_batch_ohlcv()'s dict-of-DataFrames return shape so
    it can substitute for it, or be handed to history_store as the
    underlying source for _raw_fetch.
    """
    if not symbols:
        return {}
    if is_token_expired():
        logger.warning("Upstox token likely expired (past 3:30 AM IST) — skipping fetch")
        return {}

    # 2026-07-20: split out up front so the summary log below can tell
    # "couldn't resolve to an instrument_key" apart from "resolved fine but
    # the candle fetch itself failed" — these have completely different
    # fixes (a symbol-string/column-mismatch problem vs a network/rate-limit
    # one) and were previously indistinguishable from the caller's side,
    # both just showing up as "missing from the result dict".
    unresolved = [s for s in symbols if resolve_instrument_key(s) is None]
    if unresolved:
        logger.warning("[fetch_batch_ohlcv_upstox] %d/%d symbols have NO instrument_key match "
                        "at all (name/tradingsymbol mismatch?) — examples: %s",
                        len(unresolved), len(symbols), unresolved[:10])

    result: dict = {}
    done = 0
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        futures = {
            pool.submit(fetch_ohlcv_upstox, sym, period, interval): sym
            for sym in symbols
        }
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                df = fut.result()
                if not df.empty:
                    result[sym] = df
            except Exception as exc:
                logger.warning("Upstox fetch failed for %s: %s", sym, exc)
            done += 1
            if progress_cb:
                progress_cb(done, len(symbols))
    logger.info("[fetch_batch_ohlcv_upstox] %d/%d symbols returned usable daily OHLCV "
                "(%d had no instrument_key match, %d resolved but the candle fetch itself failed/was too short)",
                len(result), len(symbols), len(unresolved),
                len(symbols) - len(result) - len(unresolved))
    return result


# ══════════════════════════════════════════════════════════════════
#  QUOTES (today's live/partial bar — historical-candle only has
#  completed days)
# ══════════════════════════════════════════════════════════════════

def fetch_ltp(symbol: str) -> float | None:
    headers = _auth_headers()
    instrument_key = resolve_instrument_key(symbol)
    if headers is None or instrument_key is None:
        return None
    resp = requests.get(f"{BASE_URL}/v3/market-quote/ltp", headers=headers,
                         params={"instrument_key": instrument_key}, timeout=10)
    if resp.status_code != 200:
        return None
    data = resp.json().get("data", {})
    if not data:
        return None
    return next(iter(data.values())).get("last_price")


def fetch_today_ohlc(symbol: str) -> dict | None:
    """Today's (possibly partial) OHLC via the full quotes endpoint —
    use this to patch the last row the same way scanner_engine's
    _patch_live_prices() does for the yfinance path. LTP alone only
    gives close, not the day's open/high/low."""
    headers = _auth_headers()
    instrument_key = resolve_instrument_key(symbol)
    if headers is None or instrument_key is None:
        return None

    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        if not _wait_for_spacing("quote"):
            return None
        try:
            resp = requests.get(f"{BASE_URL}/v2/market-quote/quotes", headers=headers,
                                 params={"instrument_key": instrument_key}, timeout=10)
            if resp.status_code == 429:
                _BUDGET.note_429("quote")
                backoff = _RETRY_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                logger.warning("Upstox rate-limited on quote for %s, retrying in %.1fs", symbol, backoff)
                time.sleep(backoff)
                continue
            if resp.status_code == 401:
                logger.warning("Upstox 401 on quote for %s — token expired or invalid", symbol)
                return None
            resp.raise_for_status()
            data = resp.json().get("data", {})
            if not data:
                return None
            quote = next(iter(data.values()))
            ohlc = quote.get("ohlc", {})
            if not ohlc:
                return None
            return {
                "date":   date.today(),
                "open":   ohlc.get("open"),
                "high":   ohlc.get("high"),
                "low":    ohlc.get("low"),
                "close":  quote.get("last_price", ohlc.get("close")),
                "volume": quote.get("volume"),
            }
        except Exception as exc:
            last_exc = exc
            time.sleep(_RETRY_BASE_S * attempt)

    logger.warning("Upstox quote fetch failed for %s after %d attempts: %s",
                    symbol, _MAX_RETRIES, last_exc)
    return None


_QUOTE_BATCH_SIZE = 500  # Upstox's documented max instrument_keys per /v2/market-quote/quotes call


def _fetch_quotes_batch(instrument_keys: list[str]) -> dict:
    """
    One HTTP call for up to _QUOTE_BATCH_SIZE instrument_keys via the full
    quotes endpoint — a comma-separated instrument_key list, NOT one
    request per instrument. Confirmed against Upstox's docs: /v2/market-
    quote/quotes (like /ltp and /ohlc) accepts up to 500 instrument_keys
    per call (https://upstox.com/developer/api-documentation/
    get-full-market-quote/). This does NOT apply to the historical-candle
    endpoint, which genuinely is one-instrument-per-request — see
    _fetch_candles() above.

    Returns {instrument_key: quote_dict} for whatever came back; fail-soft
    (empty dict) on any error, matching the rest of this module's contract.
    """
    headers = _auth_headers()
    if headers is None or not instrument_keys:
        return {}

    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        if not _wait_for_spacing("quote_batch"):
            return {}
        try:
            resp = requests.get(
                f"{BASE_URL}/v2/market-quote/quotes",
                headers=headers,
                params={"instrument_key": ",".join(instrument_keys)},
                timeout=15,
            )
            if resp.status_code == 429:
                _BUDGET.note_429("quote_batch")
                backoff = _RETRY_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                logger.warning(
                    "Upstox rate-limited on batch quote (%d instruments), retrying in %.1fs",
                    len(instrument_keys), backoff,
                )
                time.sleep(backoff)
                continue
            if resp.status_code == 401:
                logger.warning("Upstox 401 on batch quote — token expired or invalid")
                return {}
            resp.raise_for_status()
            data = resp.json().get("data", {})
            # Re-key by instrument_token (e.g. "NSE_EQ|INE848E01016") rather
            # than the response dict's own keys (observed as "EXCHANGE:
            # SYMBOL", e.g. "NSE_EQ:NHPC") — instrument_token is already in
            # every quote payload and matches resolve_instrument_key()'s
            # output format exactly, so mapping back to our symbol list is
            # unambiguous regardless of how Upstox formats the outer keys.
            return {
                q["instrument_token"]: q
                for q in data.values()
                if isinstance(q, dict) and q.get("instrument_token")
            }
        except Exception as exc:
            last_exc = exc
            time.sleep(_RETRY_BASE_S * attempt)

    logger.warning("Upstox batch quote failed for %d instruments after %d attempts: %s",
                    len(instrument_keys), _MAX_RETRIES, last_exc)
    return {}


# ══════════════════════════════════════════════════════════════════
#  OPTION CHAIN — OI RESISTANCE (nearest expiry, CE/PE)
# ══════════════════════════════════════════════════════════════════
# Highest-OI strike on the Call side is the level price has struggled to
# close above (an "OI resistance"); highest-OI strike on the Put side is
# the level it's struggled to close below (an "OI support", though traders
# often still say "PE resistance" loosely). We surface both, labelled by
# leg, and let the Market Overview panel decide how to phrase it.

_INDEX_INSTRUMENT_KEYS = {
    "NIFTY":     "NSE_INDEX|Nifty 50",
    "SENSEX":    "BSE_INDEX|SENSEX",
    "BANKNIFTY": "NSE_INDEX|Nifty Bank",
}


@st.cache_data(ttl=15, show_spinner=False)
def fetch_index_quote(index: str = "SENSEX") -> dict | None:
    """
    Real-time LTP + day % change + OHLC for an index ("NIFTY" or "SENSEX")
    via Upstox's full market-quote endpoint (GET /v2/market-quote/quotes) —
    unlike yfinance's ~15-min-delayed index feed, this is live (subject to
    your Upstox plan's data entitlement).

    Uses the response's `net_change` field directly rather than deriving
    the change from `ohlc.close` — for indices, `ohlc.close` is not
    reliably the previous day's close, but `last_price - net_change` is
    guaranteed to be (this mirrors how the NHPC example in Upstox's own
    docs computes it). `open`/`high`/`low` ARE reliable straight off
    `ohlc` though — only `close` has that caveat.

    2026-07-16: previously returned only {"price", "pct_chg"} — the OHLC
    row on the index card always showed "—" for Open/High/Low/Prev. Close
    as a result, even though the same API response already carries them
    in the `ohlc` block. No second call needed, just reading more of what
    was already there.

    Returns {"price", "pct_chg", "open", "high", "low", "prev_close"}, or
    None if the token is missing/expired or the request fails — callers
    should fall back to another source (e.g. yfinance) rather than show
    nothing.
    """
    headers = _auth_headers()
    instrument_key = _INDEX_INSTRUMENT_KEYS.get(index.upper())
    if headers is None or instrument_key is None or is_token_expired():
        return None

    try:
        if not _BUDGET.acquire("index_quote"):
            return None
        resp = requests.get(
            f"{BASE_URL}/v2/market-quote/quotes",
            headers=headers,
            params={"instrument_key": instrument_key},
            timeout=10,
        )
        if resp.status_code == 429:
            _BUDGET.note_429("index_quote")
            return None
        if resp.status_code == 401:
            logger.warning("Upstox 401 on index quote for %s — token expired or invalid", index)
            return None
        resp.raise_for_status()
        data = resp.json().get("data", {})
        if not data:
            return None
        quote      = next(iter(data.values()))
        last_price = quote.get("last_price")
        net_change = quote.get("net_change")
        if last_price is None:
            return None
        prev_close = (last_price - net_change) if net_change is not None else None
        pct_chg    = round(net_change / prev_close * 100, 2) if prev_close else None
        ohlc       = quote.get("ohlc") or {}
        return {
            "price":      float(last_price),
            "pct_chg":    pct_chg,
            "open":       ohlc.get("open"),
            "high":       ohlc.get("high"),
            "low":        ohlc.get("low"),
            "prev_close": prev_close,
        }
    except Exception:
        logger.warning("Upstox index-quote fetch failed for %s", index, exc_info=True)
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_nearest_expiry(index: str = "NIFTY") -> str | None:
    """
    Return the nearest upcoming options expiry ("YYYY-MM-DD") for `index`
    ("NIFTY" or "SENSEX"), via Upstox's option-contracts endpoint:
      GET /v2/option/contract?instrument_key=...
    Returns None if the token is missing/expired or the request fails.
    """
    headers = _auth_headers()
    instrument_key = _INDEX_INSTRUMENT_KEYS.get(index.upper())
    if headers is None or instrument_key is None:
        return None

    try:
        if not _BUDGET.acquire("option_contract"):
            return None
        resp = requests.get(
            f"{BASE_URL}/v2/option/contract",
            headers=headers,
            params={"instrument_key": instrument_key},
            timeout=10,
        )
        if resp.status_code == 429:
            _BUDGET.note_429("option_contract")
            return None
        if resp.status_code == 401:
            logger.warning("Upstox 401 on option-contract for %s — token expired or invalid", index)
            return None
        resp.raise_for_status()
        contracts = resp.json().get("data", [])
        expiries = sorted({c["expiry"] for c in contracts if c.get("expiry")})
        if not expiries:
            return None
        today_str = date.today().isoformat()
        upcoming = [e for e in expiries if e >= today_str]
        return upcoming[0] if upcoming else expiries[-1]
    except Exception:
        logger.warning("Upstox option-contract fetch failed for %s", index, exc_info=True)
        return None


def _get_option_chain_with_retry(instrument_key: str, expiry: str) -> Optional[list]:
    """Cached + rate-limited + retrying GET for /v2/option/chain —
    shared by fetch_oi_resistance() and fetch_stock_atm_option().

    2026-07-20: both previously called requests.get() directly with
    ZERO rate-limit protection (no _wait_for_spacing(), no 429
    backoff/retry) — unlike every candle-fetching function in this
    module. That made Stage 3's per-symbol option-chain fetch (15-25
    stocks, one call each) fragile to a single early 429: the symbol
    was silently dropped, no retry ever attempted.

    2026-07-29: option-chain requests were STILL 429-ing in bursts
    (~18 distinct instrument_keys within 2s of each other) even with
    that fix, because every option-chain call shared the SAME
    process-wide 20 req/s budget (_wait_for_spacing()) as candle/quote
    traffic — a budget sized for small candle/quote payloads, not the
    much heavier option-chain endpoint. Fixed by moving option-chain
    onto its own dedicated, more conservative token bucket
    (utils.option_chain_diagnostics.acquire_option_chain_slot(), 3
    req/s) instead of _wait_for_spacing(), and by adding an explicit,
    instrumented 60s cache in front of the network call (replacing the
    opaque @st.cache_data(ttl=60) this used to carry) so repeat lookups
    for the same (instrument_key, expiry) within a scan cycle — e.g.
    fetch_oi_resistance() and fetch_stock_atm_option() both touching an
    index chain, or two DORE stages polling the same symbol — cost zero
    extra requests. Every attempt, cache hit/miss, rate-limit, and
    failure is recorded via utils.option_chain_diagnostics for the
    scan-level diagnostics report (Stage 3's "Option Chain Diagnostics").

    Returns the parsed chain list (resp.json()["data"]), or None on a
    401 / repeated failure — same fail-soft contract both callers had
    before this refactor.
    """
    from utils.option_chain_diagnostics import (
        acquire_option_chain_slot, get_cached_chain, store_chain,
        record_request, record_rate_limited, record_failed,
    )

    cached = get_cached_chain(instrument_key, expiry)
    if cached is not None:
        return cached

    headers = _auth_headers()
    if headers is None:
        return None
    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        # [2026-09-16 fix, SG-directed review] Was: acquire_option_chain_
        # slot() unconditionally at the top of every attempt, including
        # 429-retries. A 429 IS Upstox's own explicit "slow down" signal,
        # and the exponential backoff below already sleeps in direct
        # response to it — drawing ANOTHER token from our own 3 req/s
        # bucket on top of that backoff double-throttles this one
        # request while also burning a scarce shared slot a DIFFERENT,
        # not-yet-attempted symbol could have used instead. Under real
        # contention (today's log: 11 symbols failed after 3 full
        # attempts, ~40+ 429-retries in one run) this let a handful of
        # already-struggling symbols consume up to 3x their fair share
        # of the shared budget on repeated retries, at the direct
        # expense of fresh symbols never getting a first attempt in.
        # Fix: only acquire a fresh token for the FIRST attempt and for
        # non-429 retries (timeouts/connection errors below, which carry
        # no explicit Upstox-provided wait signal, so our own bucket
        # pacing is still the right conservative default for those).
        if attempt == 1:
            acquire_option_chain_slot()
            if not _BUDGET.acquire("option_chain"):
                logger.info("Upstox request budget full -- option chain %s skipped (not sent)", instrument_key)
                return None
        t0 = time.monotonic()
        try:
            resp = requests.get(
                f"{BASE_URL}/v2/option/chain",
                headers=headers,
                params={"instrument_key": instrument_key, "expiry_date": expiry},
                timeout=15,
            )
            record_request(time.monotonic() - t0)
            if resp.status_code == 429:
                record_rate_limited()
                _BUDGET.note_429("option_chain")
                backoff = _RETRY_BASE_S * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                logger.warning("Upstox rate-limited on option-chain %s, retrying in %.1fs", instrument_key, backoff)
                time.sleep(backoff)
                continue
            if resp.status_code == 401:
                logger.warning("Upstox 401 on option-chain %s — token expired or invalid", instrument_key)
                return None
            resp.raise_for_status()
            chain = resp.json().get("data", [])
            store_chain(instrument_key, expiry, chain)
            return chain
        except Exception as exc:
            record_request(time.monotonic() - t0)
            last_exc = exc
            acquire_option_chain_slot()   # no Upstox-provided wait signal here — keep our own pacing
            time.sleep(_RETRY_BASE_S * attempt)
    record_failed(instrument_key)
    logger.warning("Upstox option-chain failed for %s after %d attempts: %s",
                    instrument_key, _MAX_RETRIES, last_exc)
    return None


# [2026-10-23, SG request: Greeks integration, Phase 1] Per-strike Greeks
# capture. Upstox's option-chain response already carries
# `option_greeks` {delta, gamma, theta, vega, iv, pop} on every leg of
# every strike, in the SAME response both chain parsers below already
# fetch -- before this, only the ATM leg's delta/iv were read (see
# _greeks() inside each parser) and the rest was discarded. No extra
# API call. Rho is NOT in this REST response at all (it only exists in
# Upstox's WebSocket option_greeks feed), so there is nothing to
# capture for it here.
#
# Bounded to strikes within +/-15% of spot: strike_premiums is held in
# memory for every shortlisted symbol every cycle (RAM growth is a known
# concern on this deployment), and DORE's selected strikes sit well
# inside that band (the gamma-zone offset caps top out at single-digit
# % of spot). Far-wing strikes carry the least reliable Greeks anyway.
# When spot is unknown the band can't be applied, so nothing is dropped.
_GREEKS_CAPTURE_MAX_MONEYNESS = 0.15
_GREEK_KEYS = ("delta", "gamma", "theta", "vega", "iv")


def _strike_depth_fields(row: dict) -> dict:
    """Top-of-book size and volume per leg, for execution-quality grading. Absent stays absent."""
    out = {}
    for leg, p in (("call_options", "ce"), ("put_options", "pe")):
        md = (row.get(leg) or {}).get("market_data") or {}
        for src in ("bid_qty", "ask_qty", "volume"):
            if md.get(src) is not None:
                out[f"{p}_{src}"] = md[src]
    return out


def _strike_greeks_fields(row: dict, spot: Optional[float]) -> dict:
    """Flat {ce_delta, ce_gamma, ce_theta, ce_vega, ce_iv, pe_*} for one
    chain row, or {} when the strike is outside the capture band or
    neither leg carries a usable `option_greeks` block. Values pass
    through untouched (None when a field is missing/non-numeric) --
    sanity-checking happens downstream in
    dore_options_engine.GreeksQuote, which has the direction context a
    raw parser doesn't. Keys live INSIDE a strike_premiums row, so the
    ce_iv/pe_iv here are per-strike and do not collide with the
    top-level ATM ce_iv/pe_iv in the returned chain dict."""
    try:
        strike = row.get("strike_price")
        if spot and strike is not None and spot > 0:
            if abs(float(strike) / float(spot) - 1.0) > _GREEKS_CAPTURE_MAX_MONEYNESS:
                return {}
        out: dict = {}
        any_val = False
        for leg, prefix in (("call_options", "ce"), ("put_options", "pe")):
            g = (row.get(leg) or {}).get("option_greeks") or {}
            for k in _GREEK_KEYS:
                v = g.get(k)
                v = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                out[f"{prefix}_{k}"] = v
                any_val = any_val or v is not None
        return out if any_val else {}
    except Exception:
        return {}


def _strike_prev_oi_fields(row: dict, spot: Optional[float]) -> dict:
    """{ce_prev_oi, pe_prev_oi} for one chain row -- the PREVIOUS session's
    open interest, so DORE can read OI build-up/unwinding AT the candidate
    strike (oi vs prev_oi) instead of only the chain-wide PCR. [2026-11-12,
    strike-level OI context.] Same +/-15%-of-spot capture band as the
    Greeks (RAM: this dict is held for every shortlisted symbol). Upstox
    reports prev_oi=0 for a strike with no prior-day OI and for rows it
    couldn't fill, which is "no data", not "zero OI" -- so a non-positive
    value is left out rather than recorded, and downstream treats an
    absent key as unavailable (never as a 100% OI jump)."""
    try:
        strike = row.get("strike_price")
        if spot and strike is not None and spot > 0:
            if abs(float(strike) / float(spot) - 1.0) > _GREEKS_CAPTURE_MAX_MONEYNESS:
                return {}
        out: dict = {}
        for leg, prefix in (("call_options", "ce"), ("put_options", "pe")):
            v = ((row.get(leg) or {}).get("market_data") or {}).get("prev_oi")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                out[f"{prefix}_prev_oi"] = float(v)
        return out
    except Exception:
        return {}


def _derive_strike_interval(chain: list, atm_strike: Optional[float]) -> float:
    """Real listed strike interval for THIS symbol's THIS expiry, read
    straight off the live chain — not guessed from a static per-symbol
    map. A flat map (e.g. {'NIFTY': 50, 'BANKNIFTY': 100}) can only ever
    cover a handful of indices; every individual F&O stock has its own
    interval that depends on its price band, and those bands are set by
    the exchange and do change — so hardcoding them per-stock is exactly
    the class of bug this function exists to avoid (2026-07-22: this is
    what was producing suggested strikes 46-98 points away from spot for
    stocks like BEL/LICHSGFIN/ICICIGI/POLICYBZR, using NIFTY's 50-point
    step against symbols whose real interval is much smaller).

    Takes the median gap between consecutive distinct strikes within a
    small window around the ATM strike (median, not just the nearest
    single gap, to stay robust if the chain has one missing/sparse
    strike near the edge of that window). Returns 0.0 if the chain is
    too thin to tell (caller should fall back to a coarse default, but
    that fallback should be logged as a data-quality issue, not treated
    as normal).
    """
    if not chain or not atm_strike:
        return 0.0
    strikes = sorted({float(r["strike_price"]) for r in chain if r.get("strike_price")})
    if len(strikes) < 3:
        return 0.0
    # Narrow to the ~10 strikes around ATM so a single wide gap far out
    # in the chain (thin liquidity at the wings) can't skew the median.
    idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - atm_strike))
    window = strikes[max(0, idx - 5): idx + 6]
    gaps = [round(b - a, 4) for a, b in zip(window, window[1:]) if b > a]
    if not gaps:
        return 0.0
    gaps.sort()
    return gaps[len(gaps) // 2]  # median gap


@st.cache_data(ttl=300, show_spinner=False)
def fetch_next_expiry(index: str = "NIFTY") -> str | None:
    """
    Return the SECOND-nearest upcoming options expiry ("YYYY-MM-DD") for
    `index` — the contract Stage 5b means by "NEXT_WEEK" in
    stage5b_strike_and_expiry(). Same endpoint/shape as
    fetch_nearest_expiry(); returns None if there's no second expiry
    (or the request fails), same fail-soft contract.
    """
    headers = _auth_headers()
    instrument_key = _INDEX_INSTRUMENT_KEYS.get(index.upper())
    if headers is None or instrument_key is None:
        return None

    try:
        if not _BUDGET.acquire("option_contract"):
            return None
        resp = requests.get(
            f"{BASE_URL}/v2/option/contract",
            headers=headers,
            params={"instrument_key": instrument_key},
            timeout=10,
        )
        if resp.status_code == 429:
            _BUDGET.note_429("option_contract")
            return None
        if resp.status_code == 401:
            logger.warning("Upstox 401 on option-contract for %s — token expired or invalid", index)
            return None
        resp.raise_for_status()
        contracts = resp.json().get("data", [])
        expiries = sorted({c["expiry"] for c in contracts if c.get("expiry")})
        if not expiries:
            return None
        today_str = date.today().isoformat()
        upcoming = [e for e in expiries if e >= today_str]
        return upcoming[1] if len(upcoming) > 1 else None
    except Exception:
        logger.warning("Upstox option-contract fetch failed for %s", index, exc_info=True)
        return None


def fetch_oi_resistance(index: str = "NIFTY", expiry_date: str | None = None) -> dict | None:
    """
    Return the nearest-expiry Call/Put OI resistance levels for `index`
    ("NIFTY", "SENSEX", or "BANKNIFTY") via Upstox's option-chain endpoint:
      GET /v2/option/chain?instrument_key=...&expiry_date=...

    `expiry_date` — 2026-07-30: optional override, "YYYY-MM-DD". When
    omitted (the default — every call site before today), fetches
    fetch_nearest_expiry(index) same as always. Pass fetch_next_expiry(index)
    here to fetch the SECOND-nearest weekly expiry's chain instead — used
    by compute_fo_opportunities() to build DOREInput.strike_chain_next so
    Stage 5b's "NEXT_WEEK" recommendation (stage5b_strike_and_expiry, the
    close-to-expiry capital-protection branch) has a real chain to price
    against, instead of silently reusing the current week's.

    {
      "expiry":     "2026-07-24",
      "ce_strike": 25400.0, "ce_oi": 8123450, "ce_premium": 42.15,  # highest-OI Call strike
      "pe_strike": 24800.0, "pe_oi": 7543210, "pe_premium": 38.60,  # highest-OI Put strike
      "pcr": 1.08,   # total Put OI / total Call OI across the whole chain
      "total_ce_oi": 142883210, "total_pe_oi": 154313500,  # 2026-07-18: added for
                     # utils.oi_snapshot_store's OI-change tracker (DORE Stage 2's
                     # writing/unwinding signal needs a real total to diff against
                     # snapshot-over-snapshot — see that module's docstring).
    }

    Returns None on any failure (missing/expired token, empty chain, etc.)
    — callers should render a "—" placeholder rather than crash the panel.
    """
    headers = _auth_headers()
    instrument_key = _INDEX_INSTRUMENT_KEYS.get(index.upper())
    if headers is None or instrument_key is None or is_token_expired():
        return None

    expiry = expiry_date or fetch_nearest_expiry(index)
    if not expiry:
        return None

    chain = _get_option_chain_with_retry(instrument_key, expiry)
    if not chain:
        return None

    try:
        def _oi(row: dict, leg: str) -> float:
            return ((row.get(leg) or {}).get("market_data") or {}).get("oi", 0) or 0

        def _premium(row: dict, leg: str) -> float:
            return ((row.get(leg) or {}).get("market_data") or {}).get("ltp", 0) or 0

        # 2026-07-21: option premium's own %Chg (LTP vs prior session's
        # close), for the DORE Options table's "Premium %Chg" column —
        # distinct from the underlying's %Chg (Futures tab already has
        # that). Upstox's option-chain market_data block carries
        # close_price alongside ltp; falls soft to None (rendered as "—"
        # downstream) if close_price is missing/zero, same fail-soft
        # convention as ce_delta/pe_delta below.
        def _premium_pct_chg(row: dict, leg: str) -> Optional[float]:
            md = (row.get(leg) or {}).get("market_data") or {}
            ltp, close = md.get("ltp"), md.get("close_price")
            if not ltp or not close:
                return None
            return round((ltp - close) / close * 100, 2)

        def _greeks(row: dict, leg: str) -> tuple[Optional[float], Optional[float]]:
            g = (row.get(leg) or {}).get("option_greeks") or {}
            return g.get("delta"), g.get("iv")

        best_ce = max(chain, key=lambda r: _oi(r, "call_options"))
        best_pe = max(chain, key=lambda r: _oi(r, "put_options"))
        ce_oi   = _oi(best_ce, "call_options")
        pe_oi   = _oi(best_pe, "put_options")
        total_ce_oi = sum(_oi(r, "call_options") for r in chain)
        total_pe_oi = sum(_oi(r, "put_options") for r in chain)

        # 2026-07-18: locate the row nearest the underlying's live spot
        # (Upstox returns `underlying_spot_price` on every chain row) to
        # pull Delta/IV off the actual ATM leg — NOT off best_ce/best_pe
        # above, which are the highest-OI (wall) strikes and usually
        # aren't ATM at all. Falls soft to None on any missing/odd data;
        # DORE treats missing Delta/IV as neutral, never as zero.
        atm_strike_val = ce_delta = pe_delta = ce_iv = pe_iv = None
        try:
            spot = next((r.get("underlying_spot_price") for r in chain if r.get("underlying_spot_price")), None)
            if spot:
                atm_row = min(chain, key=lambda r: abs((r.get("strike_price") or 0) - spot))
                atm_strike_val = atm_row.get("strike_price")
                ce_delta, ce_iv = _greeks(atm_row, "call_options")
                pe_delta, pe_iv = _greeks(atm_row, "put_options")
        except Exception:
            logger.exception("fetch_oi_resistance: ATM Greeks lookup failed for %s (non-fatal)", index)

        # 2026-07-23: same fix as fetch_stock_atm_option() — full
        # per-strike premium map from this SAME chain fetch, no extra
        # API call. ce_premium/pe_premium below stay pinned to the
        # OI-wall strike (by design, DORE's own reference point); the
        # UI's displayed Premium for whatever strike Stage 5 actually
        # recommends should be looked up here instead.
        # Keys rounded to 2dp: suggested_strike is computed downstream as
        # atm_strike + sign*n*step, both sourced from this same chain's
        # floats — plain float arithmetic can drift (e.g. 1750.0000000002),
        # which made exact-float dict lookups miss and silently fall back
        # to the reference strike's premium (see fo_scan.py's premium
        # lookup). Rounding both sides of the lookup to the same precision
        # removes that class of miss.
        _greeks_spot = next((r.get("underlying_spot_price") for r in chain if r.get("underlying_spot_price")), None)
        strike_premiums = {
            round(r.get("strike_price"), 2): {
                "ce_premium": _premium(r, "call_options"),
                "pe_premium": _premium(r, "put_options"),
                "ce_oi": _oi(r, "call_options"),
                "pe_oi": _oi(r, "put_options"),
                # Prior session's close per-leg — used for Premium %Chg
                # against close, not scan-to-scan (see fo_scan.py).
                "ce_close": ((r.get("call_options") or {}).get("market_data") or {}).get("close_price", 0) or 0,
                "pe_close": ((r.get("put_options") or {}).get("market_data") or {}).get("close_price", 0) or 0,
                # [2026-09 fix] bid_price/ask_price are already present in
                # this SAME market_data block Upstox returns (confirmed
                # against Upstox's own /v2/option/chain docs) — were
                # simply never extracted. dore_options_engine.py's
                # PremiumQuote.from_chain_row() has been reading exactly
                # these key names (ce_bid/ce_ask/pe_bid/pe_ask) since it
                # was written; until now they were always absent, so
                # validate_premium() always fell back to its blunt
                # LTP-vs-prior-close heuristic (premium_fallback_max_move_pct,
                # a flat 20%) instead of a real spread/volume check —
                # which was rejecting every near-expiry index candidate on
                # any session with real intraday movement (confirmed live,
                # 2026-09-04: NIFTY/SENSEX/BANKNIFTY all <1% moves, but
                # near-ATM weekly premiums swung 20-48% from gamma, well
                # past the 20% fallback threshold). 0/None when Upstox
                # itself doesn't have a two-sided quote for an illiquid
                # strike — has_real_spread_data's own `> 0` check already
                # handles that fail-soft, no extra guard needed here.
                "ce_bid": ((r.get("call_options") or {}).get("market_data") or {}).get("bid_price", 0) or 0,
                "ce_ask": ((r.get("call_options") or {}).get("market_data") or {}).get("ask_price", 0) or 0,
                "pe_bid": ((r.get("put_options") or {}).get("market_data") or {}).get("bid_price", 0) or 0,
                "pe_ask": ((r.get("put_options") or {}).get("market_data") or {}).get("ask_price", 0) or 0,
                **_strike_depth_fields(r),
                # [2026-10-23, Greeks Phase 1] per-strike delta/gamma/
                # theta/vega/iv for both legs (near-spot band only) --
                # see _strike_greeks_fields()'s docstring. Additive: no
                # existing key above is touched, and DORE treats absent
                # Greeks as "unavailable", never as zero.
                **_strike_greeks_fields(r, _greeks_spot),
                **_strike_prev_oi_fields(r, _greeks_spot),
            }
            for r in chain if r.get("strike_price") is not None
        }

        return {
            "expiry":     expiry,
            "strike_premiums": strike_premiums,
            "ce_strike":  best_ce.get("strike_price"),   # highest-OI Call strike -> OI Resistance
            "ce_oi":      ce_oi,
            "ce_premium": _premium(best_ce, "call_options"),
            "ce_premium_pct_chg": _premium_pct_chg(best_ce, "call_options"),
            "pe_strike":  best_pe.get("strike_price"),   # highest-OI Put strike -> OI Support
            "pe_oi":      pe_oi,
            "pe_premium": _premium(best_pe, "put_options"),
            "pe_premium_pct_chg": _premium_pct_chg(best_pe, "put_options"),
            # PCR = total Put OI / total Call OI across the whole chain (the
            # standard definition) — NOT ce_oi/pe_oi at the two individual
            # max-OI strikes, which would be a different, narrower ratio.
            "pcr":        round(total_pe_oi / total_ce_oi, 3) if total_ce_oi else None,
            # 2026-07-18: chain-wide totals, surfaced for
            # utils.oi_snapshot_store.record_and_diff() (DORE Stage 2's
            # writing/unwinding signal — see that module's docstring for why
            # this needs to be the whole-chain total, not just the two
            # highest-OI strikes above, which OI Resistance/Support use).
            "total_ce_oi": total_ce_oi,
            "total_pe_oi": total_pe_oi,
            # 2026-07-18: ATM leg Greeks/IV for DORE Stage 5b (strike/delta
            # selection) and Stage 4c (IV health) — None if Upstox's plan/
            # endpoint doesn't return option_greeks, which DORE handles as
            # "unavailable, treat as neutral" rather than a false zero.
            "atm_strike": atm_strike_val,
            "strike_interval": _derive_strike_interval(chain, atm_strike_val),
            "ce_delta":   ce_delta,
            "pe_delta":   pe_delta,
            # 2026-09-16: ce_iv/pe_iv individually, alongside (not instead
            # of) the collapsed "iv" average above. DORE's OptionChainSnapshot
            # (utils.dore_options_engine) reads chain.ce_iv/chain.pe_iv
            # directly for indices -- iv_crush_hard_gate and the iv-skew-
            # shift tracking (utils.iv_intraday_store.record_and_diff_skew)
            # both derive their reading from those two fields, not from a
            # pre-averaged "iv" -- so collapsing them here left both silently
            # unreachable for NIFTY/SENSEX/BANKNIFTY (None in, None out),
            # even though this function computes both values right above.
            # Stocks were unaffected: fetch_stock_atm_option() already
            # returns "ce_iv"/"pe_iv" separately (see its own docstring).
            "ce_iv":      ce_iv,
            "pe_iv":      pe_iv,
            "iv":         round((ce_iv + pe_iv) / 2.0, 2) if (ce_iv is not None and pe_iv is not None) else (ce_iv or pe_iv),
        }
    except Exception:
        logger.warning("Upstox option-chain fetch failed for %s", index, exc_info=True)
        return None


def fetch_batch_today_ohlc_upstox(symbols: list) -> dict:
    """
    Today's (possibly partial) OHLC for many symbols via Upstox's batched
    quotes endpoint — up to _QUOTE_BATCH_SIZE instrument_keys per HTTP call
    instead of one request per symbol.

    2026-07-16: rewritten. This used to fan out one request per symbol
    through a throttled ThreadPoolExecutor, mirroring the historical-
    candle endpoint's genuine one-instrument-per-request limit — but the
    quotes/LTP/OHLC endpoints don't share that limit. For a ~500-symbol
    universe that's the difference between ~500 throttled requests (at the
    ~20/s process-wide ceiling, 25s+ in spacing alone, more under any 429
    backoff) and 1 request total. This was the main cost of an "Upstox
    scan" running much slower than a yfinance one — see also
    fetch_batch_ohlcv_upstox() / fetch_batch_ohlcv_range_upstox() above,
    which still fan out one-per-symbol because the historical-candle
    endpoint genuinely has no batch equivalent; only the live-quote patch
    step benefits from this change.

    Returns {symbol: {date, open, high, low, close, volume}}, matching the
    shape scanner_engine._patch_live_prices() expects — same contract as
    before, only the transport changed. Callers (scanner_engine.py)
    require no changes.
    """
    if not symbols:
        return {}
    if is_token_expired():
        logger.warning("Upstox token likely expired — skipping live-price patch")
        return {}

    # symbol -> instrument_key, dropping anything that doesn't resolve
    sym_to_ikey = {}
    for sym in symbols:
        ikey = resolve_instrument_key(sym)
        if ikey:
            sym_to_ikey[sym] = ikey
    if not sym_to_ikey:
        return {}
    ikey_to_sym = {ikey: sym for sym, ikey in sym_to_ikey.items()}

    today = date.today()
    result: dict = {}
    all_ikeys = list(sym_to_ikey.values())
    chunks = [all_ikeys[i:i + _QUOTE_BATCH_SIZE] for i in range(0, len(all_ikeys), _QUOTE_BATCH_SIZE)]

    # A ~500-symbol universe is 1 chunk (2 for the full Nifty 500 once you
    # account for a few unresolved symbols pushing just past 500) — no
    # need for a thread pool when it's 1-2 calls total; sequential keeps
    # the retry/backoff logic in _fetch_quotes_batch() simple.
    for chunk in chunks:
        quotes = _fetch_quotes_batch(chunk)
        for ikey, quote in quotes.items():
            sym = ikey_to_sym.get(ikey)
            if sym is None:
                continue
            ohlc = quote.get("ohlc") or {}
            close = quote.get("last_price", ohlc.get("close"))
            if not ohlc or close is None:
                continue
            result[sym] = {
                "date":   today,
                "open":   ohlc.get("open"),
                "high":   ohlc.get("high"),
                "low":    ohlc.get("low"),
                "close":  close,
                "volume": quote.get("volume"),
                # Time of the last trade (naive IST) or None. Used by
                # utils.auction_close to tell a pre-auction frozen LTP from
                # the closing-auction print.
                "ltt":    _parse_last_trade_time(quote.get("last_trade_time")),
            }
    return result


def _parse_last_trade_time(raw):
    """Upstox last_trade_time -> naive IST datetime, or None when absent or
    unparseable. Accepts epoch milliseconds/seconds (int or numeric str) or an
    ISO string. Never raises."""
    if raw in (None, "", 0, "0"):
        return None
    try:
        from datetime import datetime, timezone, timedelta
        ist = timezone(timedelta(hours=5, minutes=30))
        if isinstance(raw, (int, float)) or str(raw).strip().isdigit():
            v = float(raw)
            if v > 1e11:      # milliseconds
                v /= 1000.0
            return datetime.fromtimestamp(v, tz=ist).replace(tzinfo=None)
        dt = datetime.fromisoformat(str(raw))
        if dt.tzinfo is not None:
            dt = dt.astimezone(ist).replace(tzinfo=None)
        return dt
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
#  STOCK-LEVEL F&O — futures snapshot + ATM option chain
#  (generalizes the index-only OI-resistance/option-chain plumbing
#  above to individual Nifty 500 constituents, for
#  utils.dore_fo_screener's Futures/Options opportunity tabs)
# ══════════════════════════════════════════════════════════════════

def _fo_column(df: pd.DataFrame, *candidates: str) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_fo_instrument_master() -> pd.DataFrame:
    """The same instrument master as load_nse_instrument_master() -- this
    is just a named alias, not a separate download or computation, so it
    intentionally has NO @st.cache_data of its own [Memory audit fix,
    2026-07-31]: it used to be independently cached, which meant every
    call held a second, independent ~20-40MB copy of the exact same
    88k-row DataFrame in memory alongside load_nse_instrument_master()'s
    own cached copy, for zero benefit -- there's no extra work here to
    save by caching it a second time. Column names are defensively
    resolved (see _fo_column) since Upstox's published schema for this
    file has drifted before (trading_symbol vs tradingsymbol, etc.)."""
    return load_nse_instrument_master()


@st.cache_data(ttl=3600, show_spinner=False)
def fo_eligible_symbols() -> set:
    """Underlying stock symbols that currently have listed stock futures
    (instrument_type == FUTSTK) — i.e. the subset of the Nifty 500 (or
    any universe) actually tradeable via futures/options. Only ~180-220
    of the Nifty 500 have derivatives; screening the rest is pointless.

    2026-07-20: previously returned the FUTSTK rows' `name` column
    (the underlying's display name, e.g. "Bajaj Auto") directly, on the
    assumption it doubles as a tradingsymbol. It often doesn't —
    resolve_instrument_key() (used by every OHLCV/EMA fetch from Stage 1
    onward) looks symbols up against the SAME file's `tradingsymbol`
    column instead, so any name/tradingsymbol mismatch (hyphens,
    ampersands, spacing, "LTD" suffixes, casing) meant that stock was
    handed to Stage 0 by name, then silently failed to resolve at
    Stage 1 and vanished from the Daily Candidate Pool with only a
    debug-level "no instrument_key match" log line as a trace — DORE
    never got a chance to evaluate it at all.

    Fixed by translating each FUTSTK row's `name` to its own EQ row's
    `tradingsymbol` (joined on `name`, which IS shared verbatim across
    a company's EQ/FUTSTK/OPTSTK rows in this file) before returning —
    so callers get strings resolve_instrument_key() can actually use.
    """
    df = load_fo_instrument_master()
    type_col = _fo_column(df, "instrument_type", "instrumenttype")
    name_col = _fo_column(df, "name", "underlying_symbol", "asset_symbol")
    symbol_col = _fo_column(df, "tradingsymbol", "trading_symbol", "symbol")
    if type_col is None or name_col is None:
        logger.warning("[fo_eligible_symbols] type_col=%s name_col=%s — returning empty set, "
                        "see load_nse_instrument_master()'s log lines for what columns actually came back",
                        type_col, name_col)
        return set()

    fut = df[df[type_col].astype(str).str.upper() == "FUTSTK"]
    fut_names = set(fut[name_col].astype(str).str.strip().str.upper())

    if symbol_col is None:
        logger.warning("[fo_eligible_symbols] no tradingsymbol column found — falling back to raw "
                        "`name` values, which will likely fail resolve_instrument_key() for some symbols")
        return fut_names

    type_upper = df[type_col].astype(str).str.upper()
    eq_fallback_used = not type_upper.isin(_EQUITY_TYPE_LABELS).any()
    eq = df[type_upper.isin(_EQUITY_TYPE_LABELS)] if not eq_fallback_used else df
    if eq_fallback_used:
        logger.warning("[fo_eligible_symbols] none of %s found in instrument_type — falling back to "
                        "the unfiltered file for the name->tradingsymbol join, which WILL produce "
                        "garbage (option-contract tradingsymbols instead of equity ones) since `name` "
                        "collides across instrument types. instrument_type values seen: %s",
                        sorted(_EQUITY_TYPE_LABELS), sorted(type_upper.unique())[:20])
    name_to_tradingsymbol = {
        str(row[name_col]).strip().upper(): str(row[symbol_col]).strip().upper()
        for _, row in eq.iterrows()
        if pd.notna(row.get(name_col)) and pd.notna(row.get(symbol_col))
    }

    result = set()
    unmatched = []
    for n in fut_names:
        ts = name_to_tradingsymbol.get(n)
        if ts:
            result.add(ts)
        else:
            unmatched.append(n)

    logger.info("[fo_eligible_symbols] %d FUTSTK rows -> %d unique underlying names -> %d "
                "translated to a real tradingsymbol (expected ~180-220)",
                len(fut), len(fut_names), len(result))
    if unmatched:
        logger.warning("[fo_eligible_symbols] %d/%d underlying names had NO matching EQ tradingsymbol "
                        "in this same file — dropped rather than passed through untranslated "
                        "(they would only have failed later at Stage 1 anyway): %s",
                        len(unmatched), len(fut_names), sorted(unmatched)[:15])
    return result


@st.cache_data(ttl=86400, show_spinner=False)
def _tradingsymbol_to_underlying_name_map() -> dict:
    """Reverse of the join fo_eligible_symbols() already does (name ->
    tradingsymbol) — this is tradingsymbol -> name.

    2026-07-21: added because every OPTSTK/FUTSTK filter downstream of
    Stage 0 (fetch_stock_atm_option, _stock_futures_contracts,
    fetch_futures_snapshot_batch) was matching `name_col == symbol`
    directly, where `symbol` is a tradingsymbol like "RELIANCE" — the
    exact name/tradingsymbol mismatch fo_eligible_symbols() was patched
    for on 2026-07-20, just never propagated past Stage 0. Since
    Upstox's F&O rows (FUTSTK/OPTSTK) are keyed by `name` (the
    underlying's display name, e.g. "RELIANCE INDUSTRIES"), not by
    tradingsymbol, that comparison silently matched zero rows for any
    stock whose display name isn't identical to its ticker — which is
    almost every stock except a handful of PSU-style tickers (BHEL,
    ONGC, NTPC, ...) where name happens to equal the tradingsymbol. That
    is why DORE's Stage 3 (compute_fo_opportunities ->
    fetch_batch_stock_atm_options_upstox -> fetch_stock_atm_option) was
    collapsing a 15-25 symbol Live Candidate Pool down to ~1 name (BHEL)
    even after Stage 0-2's concurrency/retry fixes: those fixes made the
    *pool* healthy again, but Stage 3's own name-matching was still
    broken underneath.

    Built once per day from the same EQ rows fo_eligible_symbols() uses
    for its name->tradingsymbol join, just inverted.
    """
    df = load_fo_instrument_master()
    type_col = _fo_column(df, "instrument_type", "instrumenttype")
    name_col = _fo_column(df, "name", "underlying_symbol", "asset_symbol")
    symbol_col = _fo_column(df, "tradingsymbol", "trading_symbol", "symbol")
    if type_col is None or name_col is None or symbol_col is None:
        return {}
    type_upper = df[type_col].astype(str).str.upper()
    eq_fallback_used = not type_upper.isin(_EQUITY_TYPE_LABELS).any()
    eq = df[type_upper.isin(_EQUITY_TYPE_LABELS)] if not eq_fallback_used else df
    mapping = {}
    for _, row in eq.iterrows():
        ts, nm = row.get(symbol_col), row.get(name_col)
        if pd.notna(ts) and pd.notna(nm):
            mapping[str(ts).strip().upper()] = str(nm).strip().upper()
    return mapping


def _underlying_name_for_tradingsymbol(symbol: str) -> str:
    """tradingsymbol (e.g. 'RELIANCE') -> the `name` value its FUTSTK/
    OPTSTK rows are actually keyed by in Upstox's instrument master
    (e.g. 'RELIANCE INDUSTRIES'). Falls back to the tradingsymbol itself
    if no EQ row matched, so any symbol this mapping doesn't cover keeps
    the old (sometimes-correct, e.g. BHEL) behaviour rather than
    hard-failing."""
    return _tradingsymbol_to_underlying_name_map().get(symbol.strip().upper(), symbol.strip().upper())


def _stock_futures_contracts(symbol: str) -> pd.DataFrame:
    df = load_fo_instrument_master()
    type_col = _fo_column(df, "instrument_type", "instrumenttype")
    name_col = _fo_column(df, "name", "underlying_symbol", "asset_symbol")
    if type_col is None or name_col is None:
        return pd.DataFrame()
    underlying_name = _underlying_name_for_tradingsymbol(symbol)
    return df[(df[type_col].astype(str).str.upper() == "FUTSTK")
              & (df[name_col].astype(str).str.strip().str.upper() == underlying_name)]


_LEG_TO_CHAIN_KEY = {"CE": "call_options", "PE": "put_options"}


def resolve_option_contract_instrument_key(symbol: str, leg: str, strike: float,
                                            expiry: str) -> Optional[str]:
    """Resolve the EXACT option contract's own instrument_key — distinct
    from resolve_instrument_key()/_INDEX_INSTRUMENT_KEYS, which only ever
    resolve the UNDERLYING's key — by looking up (strike, leg) inside
    that underlying's option chain for `expiry` via
    _get_option_chain_with_retry(), the same 60s-cached, rate-limited
    fetch fetch_stock_atm_option()/fetch_oi_resistance() already use —
    so if Stage 3 touched this same chain earlier in the scan, this adds
    zero extra network calls.

    2026-07-29: added as the missing piece for
    utils.fo_setup_persistence.enrich_fo_opportunities_df()'s
    option_history_provider — every FOSetupPlan was stuck WAITING
    forever (even with premium far past its locked Entry) because
    neither utils.fo_scan nor utils.dore_fo_screener ever supplied one,
    so find_level_cross_candle() never had real candle history to check
    against. See fetch_option_contract_intraday_candles() below, which
    is the actual provider wired into enrich_fo_opportunities_df().

    Returns None (fail-soft) if `leg` isn't CE/PE, the underlying/chain
    can't be resolved, or no row matches `strike` for this expiry.
    """
    leg_row = resolve_option_contract_leg(symbol, leg, strike, expiry)
    return (leg_row or {}).get("instrument_key") or None


def _zone_pcr_from_chain(chain: list, strike: float, spot: Optional[float]) -> Optional[float]:
    """Put OI / call OI over `strike` +/- strike_zone_halfwidth steps of a raw chain. Same measure as
    dore_options_engine.strike_oi_context()["zone_pcr"]. None when it cannot be computed."""
    try:
        from utils.dore_options_engine import DORE_OPTIONS_DEFAULTS
        step = _derive_strike_interval(chain, spot or strike)
        if step <= 0:
            return None
        reach = DORE_OPTIONS_DEFAULTS.strike_zone_halfwidth * step + 1e-6
        pe_sum = ce_sum = 0.0
        for r in chain:
            if abs(float(r.get("strike_price") or 0) - float(strike)) <= reach:
                pe_sum += float(((r.get("put_options") or {}).get("market_data") or {}).get("oi") or 0.0)
                ce_sum += float(((r.get("call_options") or {}).get("market_data") or {}).get("oi") or 0.0)
        return round(pe_sum / ce_sum, 2) if ce_sum > 0 else None
    except Exception:
        return None


def resolve_option_contract_leg(symbol: str, leg: str, strike: float, expiry: str) -> Optional[dict]:
    """The chain's own dict for the exact contract: {"instrument_key",
    "option_greeks", "market_data", ..., "_underlying_spot"}. Same 60s-cached
    chain lookup resolve_option_contract_instrument_key() always used (that
    function now delegates here), so reading Greeks off it costs no extra
    network call. None when the leg/underlying/strike can't be resolved."""
    chain_key = _LEG_TO_CHAIN_KEY.get(str(leg).upper())
    if chain_key is None:
        return None

    symbol = symbol.upper().strip()
    instrument_key = _INDEX_INSTRUMENT_KEYS.get(symbol) or resolve_instrument_key(symbol)
    if instrument_key is None:
        return None

    chain = _get_option_chain_with_retry(instrument_key, expiry)
    if not chain:
        return None

    row = next(
        (r for r in chain if abs(float(r.get("strike_price") or 0) - float(strike)) < 0.01),
        None,
    )
    if row is None:
        return None
    leg_dict = row.get(chain_key)
    if not leg_dict:
        return None
    out = dict(leg_dict)
    out["_underlying_spot"] = row.get("underlying_spot_price")
    out["_zone_pcr"] = _zone_pcr_from_chain(chain, strike, row.get("underlying_spot_price"))
    return out


@st.cache_data(ttl=30, max_entries=8, show_spinner=False)
def fetch_open_plan_option_quotes(plan_keys: tuple) -> dict:
    """
    Live LTP for a small batch of open FOSetupPlan contracts, keyed by
    (symbol, leg, strike, expiry) tuples — `expiry` here MUST be the real
    "YYYY-MM-DD" calendar date (FOSetupPlan.expiry_date), NOT DORE's
    recommended_expiry LABEL (FOSetupPlan.expiry, e.g. "MONTHLY"). This
    value is passed straight through to resolve_option_contract_
    instrument_key() -> Upstox's `expiry_date` query param, which rejects
    a label as an invalid date. Passing the label here silently failed
    resolution for every plan (fo_scan.py's 2026-07-30 bugfix) — see that
    file's top_fo_opportunities() for the caller-side fix.

    2026-07-30: added because utils.fo_scan.top_fo_opportunities() only
    ever showed live LTP/Premium/Entry Drift % for symbols this cycle's
    Stage 1/2/3 discovery funnel happened to re-select — an ACTIVE/T1_HIT
    plan is a real open position, not a fresh "opportunity" candidate,
    so its symbol naturally drops out of that funnel once its BUY signal
    has already played out (Recommendation moves off BUY_*/WATCH_*, or it
    simply misses this cycle's top_n cut). The Reason column correctly
    labelled this "no fresh data this cycle" — but a still-open,
    capital-at-risk position shouldn't go dark just because it stopped
    looking like a new opportunity. This is a *separate*, deliberately
    tiny batched quote call (typically single digits of contracts — one
    per open plan the main funnel didn't already cover this cycle), fully
    decoupled from the discovery funnel and its own rate limiter/cache.

    Each contract's instrument_key is resolved via
    resolve_option_contract_instrument_key() (60s-cached chain lookup,
    zero extra cost if Stage 3 already touched that chain this cycle),
    then batched through the same _fetch_quotes_batch() every other
    live-quote path in this module uses.

    Returns {(symbol, leg, strike, expiry): {"ltp": float, "prev_close":
    float | None}} for whatever resolved and returned data; fail-soft
    (missing key) for anything that couldn't be resolved or quoted —
    callers should render "—" for those exactly as before, never a stale
    or fabricated number.
    """
    if not plan_keys or is_token_expired():
        return {}

    ikey_to_plan_key = {}
    greeks_by_plan_key = {}
    zone_pcr_by_plan_key = {}
    for symbol, leg, strike, expiry in plan_keys:
        leg_row = resolve_option_contract_leg(symbol, leg, strike, expiry)
        ikey = (leg_row or {}).get("instrument_key")
        if ikey:
            ikey_to_plan_key[ikey] = (symbol, leg, strike, expiry)
            zone_pcr_by_plan_key[(symbol, leg, strike, expiry)] = leg_row.get("_zone_pcr")
            g = (leg_row.get("option_greeks") or {})
            # Raw feed values, untouched. They come from the 60s-cached chain,
            # so they can lag the fresh LTP below by up to a minute. Units
            # (vega per IV point, theta per calendar day) are NOT verified
            # here -- scripts/verify_upstox_greeks_units.py is the check.
            greeks_by_plan_key[(symbol, leg, strike, expiry)] = {
                k: (float(g[k]) if isinstance(g.get(k), (int, float)) and not isinstance(g.get(k), bool) else None)
                for k in ("delta", "gamma", "theta", "vega", "iv")
            }
            greeks_by_plan_key[(symbol, leg, strike, expiry)]["chain_spot"] = leg_row.get("_underlying_spot")
    if not ikey_to_plan_key:
        return {}

    quotes = _fetch_quotes_batch(list(ikey_to_plan_key.keys()))
    result = {}
    for ikey, quote in quotes.items():
        plan_key = ikey_to_plan_key.get(ikey)
        if plan_key is None:
            continue
        ltp = quote.get("last_price")
        if ltp is None:
            continue
        # [2026-08-04 bugfix] Was `ohlc.get("close")`. For an OPTION
        # contract's intraday quote, Upstox's ohlc.close tracks the
        # still-forming CURRENT day's candle (commonly mirrors last_price,
        # or 0, until end of day) — it is NOT yesterday's close, unlike
        # what ohlc.close means for an equity/index quote fetched during
        # market hours. That made current_premium == premium_prev_close
        # every tick, so premium_change_pct always rounded to +0.00% (see
        # pages/scanner.py's Active Plans "Current Premium" column).
        # net_change IS genuinely "vs previous close" regardless of
        # instrument type — same pattern already used correctly by this
        # module's index-quote and futures-quote fetchers just above.
        net_change = quote.get("net_change")
        prev_close = (ltp - net_change) if net_change is not None else None
        result[plan_key] = {
            "ltp": float(ltp),
            "prev_close": prev_close,
            "greeks": greeks_by_plan_key.get(plan_key),
            "zone_pcr": zone_pcr_by_plan_key.get(plan_key),
        }
    return result


def fetch_option_contract_intraday_candles(symbol: str, leg: str, strike: float,
                                            expiry: str) -> pd.DataFrame:
    """option_history_provider callable for
    utils.fo_setup_persistence.enrich_fo_opportunities_df() — today's
    intraday 5-minute candles for the EXACT option contract a
    FOSetupPlan is tracking (not the ATM strike, not the underlying),
    so find_level_cross_candle() can pinpoint the real candle where
    premium actually crossed a locked Entry/SL/T1/T2 level instead of
    the plan deferring forever.

    Fail-soft, matching every other candle fetcher in this module:
    returns an empty DataFrame if the contract's instrument_key can't be
    resolved or the candle fetch itself fails — fo_setup_persistence
    already treats a missing/unusable history as "defer to next scan",
    never fabricates a trigger timestamp off it.
    """
    instrument_key = resolve_option_contract_instrument_key(symbol, leg, strike, expiry)
    if instrument_key is None:
        return pd.DataFrame()
    return _fetch_intraday_candles(instrument_key, unit="minutes", interval="5")


_INDEX_FUTURES_NAME_CANDIDATES = {
    # 2026-09: Upstox's FUTIDX `name` values for the three indices Stage 0
    # covers alongside stock futures — DORE_FUTURES_MIGRATION_PLAN.md's
    # universe is NIFTY/SENSEX/BANKNIFTY + F&O-eligible stocks, and
    # resolve_futures_instrument_key() below needs to resolve ALL of them,
    # not just the FUTSTK stock case _stock_futures_contracts() covers.
    # Multiple candidates per index because (same lesson as
    # fo_eligible_symbols()'s name/tradingsymbol mismatches) Upstox's own
    # `name` column for index derivatives isn't always the display name a
    # caller would guess — try each until one has FUTIDX rows.
    "NIFTY":     ["NIFTY", "NIFTY 50"],
    "BANKNIFTY": ["BANKNIFTY", "NIFTY BANK", "BANK NIFTY"],
    "SENSEX":    ["SENSEX"],
}


# Which instrument-master loader each index's FUTIDX rows actually live
# in. NIFTY/BANKNIFTY are NSE-listed (load_fo_instrument_master(), the
# existing NSE file); SENSEX is BSE-listed (load_bse_instrument_master(),
# added above) — see the _BSE_INSTRUMENT_MASTER_URL comment for why this
# split exists. Anything not listed here defaults to the NSE file, same
# as every stock symbol.
_INDEX_FUTURES_SOURCE = {
    "SENSEX": "BSE",
}


# Which literal instrument_type value(s) mean "this row is a futures
# contract" per source file. NSE's file distinguishes FUTSTK (stock)
# from FUTIDX (index); BSE's does NOT — its own instrument_type
# distribution (logged by load_bse_instrument_master(), confirmed live:
# {'CE': 6703, 'PE': 6703, 'F': 6559, 'B': 1827, 'G': 1130, 'X': 1127,
# 'A': 699, 'XT': 449, 'M': 386, 'T': 231}) has a single generic "F" for
# every futures contract regardless of underlying, and its other values
# (B/G/X/A/XT/M/T) are BSE equity-segment GROUP codes (A/B/T/M-group,
# trade-to-trade, SME, etc.) that have nothing to do with derivatives —
# an entirely different vocabulary from NSE's, not just a different file
# location. _index_futures_contracts() below was still hardcoding the
# NSE-only literal "FUTIDX" even after being pointed at the BSE file, so
# it kept matching zero rows there too. "FUT" is included defensively
# alongside "F" in case Upstox varies the exact label (same reasoning as
# _INDEX_FUTURES_NAME_CANDIDATES having multiple name guesses per index).
_INDEX_FUTURES_TYPE_LABELS = {
    "NSE": {"FUTIDX"},
    "BSE": {"F", "FUT"},
}


def _index_futures_contracts(index: str) -> pd.DataFrame:
    """FUTIDX rows for `index` (one of the _INDEX_FUTURES_NAME_CANDIDATES
    keys) — the index counterpart to _stock_futures_contracts(). Picks
    the right source file per _INDEX_FUTURES_SOURCE (NSE vs BSE) AND the
    right futures instrument_type label(s) for that source (see
    _INDEX_FUTURES_TYPE_LABELS — the two files don't share a vocabulary),
    then tries each name candidate in turn and returns the first
    non-empty match; empty DataFrame if none of them hit (fail-soft,
    same contract as the stock-side helper).

    2026-09: previously always read load_fo_instrument_master() (NSE-
    only) regardless of index, which meant no SENSEX name candidate
    could ever match — SENSEX futures are listed on BSE, not NSE, so the
    row simply wasn't in the file being searched. See
    _BSE_INSTRUMENT_MASTER_URL's comment for the full story.

    2026-09 [follow-up]: fixing the file alone wasn't enough — even
    reading the BSE file, this was still filtering on the literal
    "FUTIDX", which is an NSE-only label. See _INDEX_FUTURES_TYPE_LABELS
    above for what BSE actually uses instead.
    """
    source = _INDEX_FUTURES_SOURCE.get(index.upper(), "NSE")
    df = load_bse_instrument_master() if source == "BSE" else load_fo_instrument_master()
    type_col = _fo_column(df, "instrument_type", "instrumenttype")
    name_col = _fo_column(df, "name", "underlying_symbol", "asset_symbol")
    if type_col is None or name_col is None:
        return pd.DataFrame()
    fut_labels = _INDEX_FUTURES_TYPE_LABELS.get(source, {"FUTIDX"})
    is_fut = df[type_col].astype(str).str.upper().isin(fut_labels)
    name_upper = df[name_col].astype(str).str.strip().str.upper()
    for candidate in _INDEX_FUTURES_NAME_CANDIDATES.get(index.upper(), [index.upper()]):
        match = df[is_fut & (name_upper == candidate)]
        if not match.empty:
            return match
    return pd.DataFrame()


def _normalize_expiry_value(raw) -> Optional[str]:
    """Coerce one instrument-master row's `expiry` value to
    "YYYY-MM-DD", the only shape dore_engine._days_to_expiry() accepts
    (it does `datetime.strptime(expiry_str[:10], "%Y-%m-%d")` inside a
    bare except-return-0). Added because BSE.json.gz's schema is
    visibly NOT a copy of NSE.csv.gz's (extra fields like asset_key,
    weekly, cas_eligible — see load_bse_instrument_master()), so its
    `expiry` column's exact type/format hasn't been confirmed against
    live data here, and Upstox's own community forum has reported epoch-
    millisecond `expiry` values in some of their JSON instrument files
    before. Without this, a numeric-epoch expiry would silently produce
    fut_days_to_expiry=0 via that bare except — reintroducing the exact
    "silently falls back to the option's own DTE" bug this whole PR2.5
    line of fixes exists to close, just moved one layer deeper (past a
    resolved SENSEX row instead of a missing one).

    Handles: an already-correct "YYYY-MM-DD" (or longer ISO) string
    unchanged; a numeric epoch in seconds or milliseconds (disambiguated
    by magnitude); anything else logs a one-time warning and returns
    None so the caller's existing None-handling applies rather than
    silently mis-annualizing.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        return s[:10] if len(s) >= 10 else (s or None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        try:
            # Milliseconds if it's a big number (post-2001 dates in ms
            # are ~13 digits; the same date in seconds is ~10 digits).
            seconds = raw / 1000.0 if raw > 10**12 else float(raw)
            return datetime.utcfromtimestamp(seconds).strftime("%Y-%m-%d")
        except Exception:
            logger.warning("[_normalize_expiry_value] numeric expiry %r out of range — "
                            "returning None rather than guessing", raw)
            return None
    logger.warning("[_normalize_expiry_value] unrecognized expiry type %s (%r) — "
                    "returning None rather than guessing", type(raw).__name__, raw)
    return None


# A resolve copies the whole instrument master (twice for an index), and the Index Scalp lane asks every minute.
# {symbol: (key or None, stored at, IST date, master generation)}
_FUT_KEY_CACHE: dict = {}
_FUT_KEY_LOCKS: dict = {}      # one per symbol: concurrent misses resolve once
_FUT_KEY_TTL_S = 3600.0        # backstop: a cached hit never asks the loader, so cannot see its TTL run out
_FUT_KEY_MISS_TTL_S = 300.0    # no contract, or the lookup failed
_clock = time.monotonic


def _cached_futures_key(symbol: str) -> Optional[tuple]:
    """The entry for `symbol` while it is still valid, else None."""
    from utils.time_utils import now_ist
    entry = _FUT_KEY_CACHE.get(symbol)
    if not entry:
        return None
    key, at, day, generation = entry
    ttl = _FUT_KEY_TTL_S if key else _FUT_KEY_MISS_TTL_S
    fresh = _clock() - at < ttl and day == now_ist().date() and generation == _master_generation
    return entry if fresh else None


def resolve_futures_instrument_key(symbol: str) -> Optional[str]:
    """Nearest-expiry futures instrument_key for `symbol` (FUTSTK, or FUTIDX for the indices), cached. None when
    there is no contract or the lookup fails. An entry is dropped when an instrument master is downloaded again,
    when the IST date changes, or after its TTL (a miss is kept only briefly)."""
    from utils.time_utils import now_ist
    name = symbol.upper()
    entry = _cached_futures_key(name)
    if entry:
        return entry[0]
    with _FUT_KEY_LOCKS.setdefault(name, threading.Lock()):
        entry = _cached_futures_key(name)                  # another thread may have just resolved it
        if entry:
            return entry[0]
        # read BEFORE resolving: a download during the lookup then costs one extra lookup, never a stale key
        generation = _master_generation
        try:
            key = _resolve_futures_key(symbol)
        except Exception:                                   # noqa: BLE001 -- remembered as a miss
            logger.warning("[futures_key] lookup failed for %s", name, exc_info=True)
            key = None
        _FUT_KEY_CACHE[name] = (key, _clock(), now_ist().date(), generation)
        return key


def _resolve_futures_key(symbol: str) -> Optional[str]:
    """Nearest-expiry futures instrument_key for `symbol` — FUTSTK for an
    individual stock, FUTIDX for "NIFTY"/"BANKNIFTY"/"SENSEX". None if
    there's no listed futures contract for it (fail-soft, matching every
    other resolver in this module).

    2026-09: extended to also try the index side
    (_index_futures_contracts()) when the stock lookup comes back empty —
    originally FUTSTK-only, but DORE_FUTURES_MIGRATION_PLAN.md's Stage 0
    universe includes the three indices, and Stage 1's new Futures Market
    State needs a futures read for ALL of Stage 0's universe, not just its
    ~180-220 F&O-eligible stocks.
    """
    contracts = _stock_futures_contracts(symbol)
    if contracts.empty:
        contracts = _index_futures_contracts(symbol)
    expiry_col = _fo_column(contracts, "expiry")
    key_col = _fo_column(contracts, "instrument_key")
    if contracts.empty or expiry_col is None or key_col is None:
        return None
    contracts = contracts.sort_values(expiry_col)
    return contracts.iloc[0][key_col]


def resolve_futures_instrument_expiry(symbol: str) -> Optional[str]:
    """The nearest-expiry futures contract's own expiry date (raw
    instrument-master string, same format `resolve_futures_instrument_key()`
    sorts on) for `symbol` — FUTSTK or FUTIDX, same resolution as
    resolve_futures_instrument_key() above. A deliberate near-duplicate of
    that function rather than a shared-then-branch refactor: this keeps
    resolve_futures_instrument_key()'s already-tested (PR1) behavior
    completely untouched, at the cost of the same instrument-master
    lookup running twice when a caller wants both the key and the expiry
    for one symbol — a live 3-call cost for indices, not the ~200-symbol
    universe, so not worth the coupling.

    2026-09 [PR2.5 follow-up]: added because DOREInput.fut_days_to_expiry
    had no producer — stage1_futures_market_state()'s basis annualization
    was silently falling back to the underlying's OPTION days_to_expiry,
    which is systematically wrong whenever a symbol's options and futures
    trade different expiry cadences (e.g. NIFTY's weekly options vs its
    monthly-only futures post the SEBI weekly-expiry consolidation) —
    confirmed live: NIFTY's annualized basis was reading ~48% off a
    ~4-day option DTE fallback, vs BANKNIFTY's ~8.5% off a DTE that
    happened to already be monthly-cadence. None if unresolvable
    (fail-soft, same contract as every other resolver here).
    """
    contracts = _stock_futures_contracts(symbol)
    if contracts.empty:
        contracts = _index_futures_contracts(symbol)
    expiry_col = _fo_column(contracts, "expiry")
    if contracts.empty or expiry_col is None:
        return None
    contracts = contracts.sort_values(expiry_col)
    return _normalize_expiry_value(contracts.iloc[0][expiry_col])


# ══════════════════════════════════════════════════════════════════
#  FUTURES OHLCV — daily + intraday candles for the current nearest-
#  expiry contract (DORE_FUTURES_MIGRATION_PLAN.md PR1)
# ══════════════════════════════════════════════════════════════════
#
# NO ROLL ADJUSTMENT, BY DESIGN. Every fetch below resolves to ONE
# specific instrument_key (the current nearest-expiry contract, via
# resolve_futures_instrument_key()) and asks Upstox's historical-candle
# endpoint for that instrument_key's own candles. Because a monthly
# FUTSTK/FUTIDX contract's instrument_key is unique to that contract,
# Upstox can only return bars that actually exist for it — i.e. from
# that contract's own listing date (the day after the prior month's
# expiry) to today. There is no multi-contract stitching happening here,
# so there is no rollover gap to adjust for: the "gap at every rollover"
# problem the v1 migration plan (§7 Q1) raised only exists if you splice
# consecutive months' candles into one continuous series, which this
# migration explicitly decided against (options-buying, not futures
# trading — no P&L-continuity reason to build that). The tradeoff this
# accepts instead: a freshly-listed contract genuinely only has a few
# days of history until it's ~3-4 weeks old, which is too short for a
# converged EMA21/ADX. That's a real, disclosed limitation — Stage 1
# (PR2) is expected to treat a short history as low-confidence rather
# than compute a distorted score off it, the same "don't silently score
# missing data as neutral" pattern ExecutionResult/PreBreakoutResult
# already use for their own components_used counts. This module does
# NOT enforce a minimum bar count itself (unlike fetch_ohlcv_upstox()'s
# 60-bar floor) — a contract's whole life is often shorter than that
# floor, so imposing it here would make every futures fetch look like a
# failure. Bar-count-adequacy is a Stage 1 scoring decision, not a
# data-layer one.

MIN_BARS_FOR_FUTURES_TREND = 15   # advisory floor for Stage 1 (PR2) to
                                   # gate EMA21/ADX-dependent sub-scores
                                   # on — NOT enforced by the fetchers
                                   # below, see module note above.

_FUTURES_LOOKBACK_DAYS = 45   # calendar days. NOT a `period` string like
                               # fetch_ohlcv_upstox()'s "3mo"/"1y" —
                               # deliberately no such parameter exists on
                               # the futures fetchers below. A "how much
                               # history do you want" knob implies you can
                               # meaningfully ask for more or less; you
                               # can't, once resolve_futures_instrument_key()
                               # has already pinned the request to ONE
                               # specific, short-lived instrument_key — a
                               # monthly contract's entire life (listing to
                               # expiry) is ~28-31 calendar days, so asking
                               # for "3mo" (or any other spot-shaped period)
                               # would silently do nothing except send a
                               # wider-than-necessary from_date. 45 days is
                               # sized to comfortably cover one full monthly
                               # cycle's calendar-day length plus a few
                               # days' buffer for weekends/holidays inside
                               # it — not to imply "up to 45 candles will
                               # come back" (a mid-cycle contract still
                               # returns at most its own ~20-25 trading days).


class _NoFuturesCandles(Exception):
    """Raised inside the cached fetch so st.cache_data does not store an empty result."""


# [2026-12-14] was max_entries=40 for a 157-symbol F&O universe, so ~117 symbols were evicted and
# re-requested every 5-minute scan (the 30-minute TTL was meant to make that one pass in six). Failed
# fetches (empty frame) were also cached for 30 minutes; they are not any more.
@st.cache_data(ttl=1800, max_entries=400, show_spinner=False)
def _fetch_futures_ohlcv_cached(symbol: str, interval: str = "1d") -> pd.DataFrame:
    df = _fetch_futures_ohlcv_uncached(symbol, interval)
    if df is None or df.empty:
        raise _NoFuturesCandles(symbol)
    return df


def fetch_futures_ohlcv_upstox(symbol: str, interval: str = "1d") -> pd.DataFrame:
    """Daily candle history for `symbol`'s current nearest-expiry futures
    contract (FUTSTK for a stock, FUTIDX for "NIFTY"/"BANKNIFTY"/
    "SENSEX") — the futures counterpart to fetch_ohlcv_upstox(), same
    [open,high,low,close,volume] lowercase-column/naive-date-index
    contract, same @st.cache_data pattern, same TTL tier as the daily-
    bars path (30min — a contract's daily bars are as immutable
    intraday as the spot ones fetch_ohlcv_upstox() already caches this
    way).

    NO ROLL ADJUSTMENT — see the module-level note above. UNLIKE
    fetch_ohlcv_upstox(), there is no `period` parameter here: the
    lookback window is the fixed internal `_FUTURES_LOOKBACK_DAYS`
    constant, not a caller-chosen string. A spot-shaped "3mo"/"1y" period
    would be misleading on a futures fetch — resolve_futures_instrument_key()
    has already pinned this call to one specific contract before any date
    range is built, so the amount of history that comes back is bounded
    by that contract's own ~1-month life regardless of what's asked for.
    Only daily ("1d") is wired up, mirroring fetch_ohlcv_upstox()'s own
    interval restriction.

    Empty DataFrame if `symbol` has no listed futures contract or the
    fetch itself fails — NOT gated on a minimum bar count (unlike the
    spot fetcher's 60-bar floor), since a legitimately fresh contract can
    have well under that many bars and still be the only futures read
    available. Callers needing a "is this enough history" gate should
    check len(df) against MIN_BARS_FOR_FUTURES_TREND themselves.
    """
    if interval != "1d":
        raise NotImplementedError("fetch_futures_ohlcv_upstox currently only supports interval='1d'")
    try:
        return _fetch_futures_ohlcv_cached(symbol, interval)
    except _NoFuturesCandles:
        return pd.DataFrame()


def _fetch_futures_ohlcv_uncached(symbol: str, interval: str = "1d") -> pd.DataFrame:
    instrument_key = resolve_futures_instrument_key(symbol)
    if instrument_key is None:
        logger.warning("[fetch_futures_ohlcv_upstox] could not resolve a futures instrument_key "
                        "for %r — no listed FUTSTK/FUTIDX contract found", symbol)
        return pd.DataFrame()

    to_date = date.today()
    from_date = to_date - timedelta(days=_FUTURES_LOOKBACK_DAYS)

    return _fetch_candles(instrument_key, from_date, to_date, unit="days", interval="1")


def fetch_futures_intraday_5m_upstox(symbol: str) -> pd.DataFrame:
    """5-minute OHLCV for `symbol`'s current nearest-expiry futures
    contract, warm-up history + today's session stitched into one
    continuous series — the futures counterpart to
    fetch_stock_intraday_5m_upstox()/fetch_index_intraday_5m_upstox(),
    reusing the exact same _fetch_intraday_5m_by_key() core those two
    already share (it's instrument-key-generic). Feeds Stage 1's
    execution sub-block (fut_vwap/fut_orb_high/fut_orb_low/
    fut_fresh_crossover — see DOREInput's fut_* fields).

    Same fail-soft contract as the spot intraday fetchers: empty
    DataFrame if there's no futures contract for `symbol`, outside
    market hours, or on any failure — NOT cached itself, same reasoning
    as fetch_stock_intraday_5m_upstox() (batch callers should cache at
    the batch level, see fetch_batch_futures_ohlcv_upstox() below).

    Same no-roll-adjustment note as fetch_futures_ohlcv_upstox() applies
    here too, though it matters less in practice — a 5-minute warm-up
    window (_INTRADAY_EMA_WARMUP_DAYS = 5 trading days) rarely spans a
    monthly expiry, and on the rare day it would, this simply returns
    whatever the current contract's instrument_key actually has, same
    fail-soft behavior as a freshly-listed contract's short daily history.
    """
    instrument_key = resolve_futures_instrument_key(symbol)
    if instrument_key is None:
        return pd.DataFrame()
    return _fetch_intraday_5m_by_key(instrument_key)


def fetch_batch_futures_ohlcv_upstox(symbols: list, interval: str = "1d",
                                      progress_cb=None) -> dict:
    """Concurrent per-symbol futures daily-OHLCV fetch — the futures
    counterpart to fetch_batch_ohlcv_upstox(), same ThreadPoolExecutor +
    per-request throttle pattern (there's no multi-symbol historical-
    candle call to batch these into, on the futures side either). Needed
    because Stage 0's screener (utils.dore_fo_screener.py) has to build
    Stage 1's futures trend read for the whole daily candidate pool, not
    one symbol at a time.

    No `period` parameter, matching fetch_futures_ohlcv_upstox() — see
    that function's docstring and the `_FUTURES_LOOKBACK_DAYS` module
    note for why a spot-shaped period string doesn't apply here.

    Returns {symbol: df} for symbols that resolved to a futures
    instrument_key AND returned at least one candle — a symbol is simply
    absent otherwise (no listed contract, fetch failure, or a brand-new
    contract with literally zero candles yet), same fail-soft-per-symbol
    contract as fetch_batch_ohlcv_upstox(). Deliberately NOT filtered on
    MIN_BARS_FOR_FUTURES_TREND here — that's a Stage 1 scoring decision
    (see the module note above `fetch_futures_ohlcv_upstox()`), not a
    reason to drop a symbol from the batch result entirely.
    """
    if not symbols:
        return {}
    if is_token_expired():
        logger.warning("Upstox token likely expired (past 3:30 AM IST) — skipping futures fetch")
        return {}

    unresolved = [s for s in symbols if resolve_futures_instrument_key(s) is None]
    if unresolved:
        logger.warning("[fetch_batch_futures_ohlcv_upstox] %d/%d symbols have NO futures instrument_key "
                        "match (no listed FUTSTK/FUTIDX contract?) — examples: %s",
                        len(unresolved), len(symbols), unresolved[:10])

    result: dict = {}
    done = 0
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        futures = {
            pool.submit(fetch_futures_ohlcv_upstox, sym, interval): sym
            for sym in symbols
        }
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                df = fut.result()
                if not df.empty:
                    result[sym] = df
            except Exception as exc:
                logger.warning("Upstox futures fetch failed for %s: %s", sym, exc)
            done += 1
            if progress_cb:
                progress_cb(done, len(symbols))
    logger.info("[fetch_batch_futures_ohlcv_upstox] %d/%d symbols returned usable futures OHLCV "
                "(%d had no futures instrument_key match, %d resolved but the candle fetch itself "
                "failed/returned zero rows — likely a just-listed contract, see module note above)",
                len(result), len(symbols), len(unresolved),
                len(symbols) - len(result) - len(unresolved))
    return result


@st.cache_data(ttl=60, max_entries=8, show_spinner=False)
def fetch_futures_snapshot_batch(symbols: tuple) -> dict:
    """
    Batch near-month futures LTP/OI/volume/%chg for `symbols` (an
    F&O-eligible subset — see fo_eligible_symbols()). One HTTP call per
    _QUOTE_BATCH_SIZE symbols via the same /v2/market-quote/quotes
    endpoint fetch_batch_today_ohlc_upstox() uses, just on FUTSTK
    instrument_keys instead of NSE_EQ ones.

    Returns {symbol: {"ltp", "oi", "volume", "pct_chg", "expiry"}} — a
    symbol is simply absent if its futures instrument_key couldn't be
    resolved or its quote wasn't in the batch response (fail-soft, same
    contract as the rest of this module).
    """
    headers = _auth_headers()
    if headers is None or not symbols:
        return {}

    df = load_fo_instrument_master()
    type_col = _fo_column(df, "instrument_type", "instrumenttype")
    name_col = _fo_column(df, "name", "underlying_symbol", "asset_symbol")
    expiry_col = _fo_column(df, "expiry")
    key_col = _fo_column(df, "instrument_key")
    if any(c is None for c in (type_col, name_col, expiry_col, key_col)):
        return {}

    # 2026-07-21: was matching FUTSTK rows on `name_col == symbol` where
    # `symbol` is a tradingsymbol (see _tradingsymbol_to_underlying_name_map()'s
    # docstring for why that silently matches almost nothing) — resolve to
    # the underlying's actual `name` first. Separately, the final expiry
    # lookup (`sym_to_expiry.get(sym)`) was ALSO broken independent of that:
    # sym_to_expiry was keyed by `name`, but looked up by tradingsymbol —
    # fixed here by keying everything off instrument_key instead, which is
    # unambiguous and avoids a second name/tradingsymbol indirection entirely.
    fut = df[df[type_col].astype(str).str.upper() == "FUTSTK"].copy()
    fut["_name"] = fut[name_col].astype(str).str.strip().str.upper()
    fut = fut.sort_values(expiry_col)
    near_month = fut.drop_duplicates(subset="_name", keep="first")  # nearest expiry per underlying
    name_to_key = dict(zip(near_month["_name"], near_month[key_col]))
    name_to_expiry = dict(zip(near_month["_name"], near_month[expiry_col]))

    key_to_sym = {}
    key_to_expiry = {}
    for s in symbols:
        underlying_name = _underlying_name_for_tradingsymbol(s)
        k = name_to_key.get(underlying_name)
        if k:
            key_to_sym[k] = s.strip().upper()
            key_to_expiry[k] = name_to_expiry.get(underlying_name)
    if not key_to_sym:
        return {}

    result = {}
    keys = list(key_to_sym.keys())
    for i in range(0, len(keys), _QUOTE_BATCH_SIZE):
        chunk = keys[i:i + _QUOTE_BATCH_SIZE]
        quotes = _fetch_quotes_batch(chunk)
        for ikey, quote in quotes.items():
            sym = key_to_sym.get(ikey)
            if sym is None:
                continue
            last_price = quote.get("last_price")
            net_change = quote.get("net_change")
            if last_price is None:
                continue
            prev_close = (last_price - net_change) if net_change is not None else None
            pct_chg = round(net_change / prev_close * 100, 2) if prev_close else None
            result[sym] = {
                "ltp":      float(last_price),
                "oi":       quote.get("oi", 0) or 0,
                "volume":   quote.get("volume", 0) or 0,
                "pct_chg":  pct_chg,
                "expiry":   key_to_expiry.get(ikey),
            }
    return result


def fetch_single_futures_oi_upstox(symbol: str) -> Optional[float]:
    """OI for a single futures contract, generic across FUTSTK/FUTIDX via
    resolve_futures_instrument_key(). fetch_futures_snapshot_batch() above
    only handles FUTSTK (see its own docstring) — the three indices' own
    OI was never fetched anywhere in the live pipeline before PR3, only
    their expiry (fo_scan.py's index branch built futures_snapshot =
    {"expiry": ...} and nothing else). One instrument_key, one quote —
    not worth a batch endpoint for at most 3 symbols (NIFTY/BANKNIFTY/
    SENSEX), same call-count reasoning already applied to their option
    chain fetch. Returns None on any resolution/fetch failure (fail-soft,
    same contract as every other fetcher in this module).
    """
    key = resolve_futures_instrument_key(symbol)
    if key is None:
        return None
    quotes = _fetch_quotes_batch([key])
    quote = quotes.get(key)
    if quote is None:
        return None
    return float(quote.get("oi", 0) or 0)


@st.cache_data(ttl=60, max_entries=40, show_spinner=False)
def fetch_stock_atm_option(symbol: str) -> Optional[dict]:
    """
    Nearest-expiry ATM Call + Put for a single stock underlying, via the
    same /v2/option/chain endpoint fetch_oi_resistance() uses for
    indices — generalized here to take any equity instrument_key
    (resolve_instrument_key(symbol)) rather than the fixed
    _INDEX_INSTRUMENT_KEYS map.

    Returns {"expiry", "atm_strike", "ce_strike","ce_premium","ce_oi","ce_delta","ce_iv",
             "pe_strike","pe_premium","pe_oi","pe_delta","pe_iv", "pcr"} or None on
    any failure / if the symbol has no listed options.

    2026-07-21: previously matched OPTSTK rows on `name_col == symbol`
    where `symbol` is a tradingsymbol (e.g. "RELIANCE") — but Upstox's
    F&O rows are keyed by `name`, the underlying's display name (e.g.
    "RELIANCE INDUSTRIES"), not tradingsymbol. That silently matched
    zero rows for almost every stock (opt.empty -> return None -> symbol
    dropped), except a handful of PSU-style tickers (BHEL, ONGC, NTPC,
    ...) where name happens to equal the tradingsymbol — which is why
    DORE's Stage 3 kept collapsing a healthy Live Candidate Pool down to
    ~1 name even after the Stage 0-2 concurrency/retry fixes. Fixed by
    resolving to the underlying's real `name` first via
    _underlying_name_for_tradingsymbol() (see its docstring).
    """
    headers = _auth_headers()
    instrument_key = resolve_instrument_key(symbol)
    if headers is None or instrument_key is None or is_token_expired():
        return None

    df = load_fo_instrument_master()
    type_col = _fo_column(df, "instrument_type", "instrumenttype")
    name_col = _fo_column(df, "name", "underlying_symbol", "asset_symbol")
    expiry_col = _fo_column(df, "expiry")
    underlying_name = _underlying_name_for_tradingsymbol(symbol)
    opt = df[(df[type_col].astype(str).str.upper() == "OPTSTK")
             & (df[name_col].astype(str).str.strip().str.upper() == underlying_name)] if (type_col and name_col) else pd.DataFrame()
    if opt.empty or expiry_col is None:
        return None
    from utils.nse_calendar import in_stock_rollover_window, ist_today
    today_ist = ist_today()
    today_str = today_ist.isoformat()
    expiries = sorted({e for e in opt[expiry_col].astype(str) if e >= today_str})
    if not expiries:
        return None
    # [2026-11-18, SG request] Roll to the NEXT MONTH from one trading day before expiry: the
    # broker won't allow a fresh buy on a stock option that close to expiry, so a recommendation
    # on it can never be acted on. Replaces the old rule below (skip only expiry day itself, and
    # only via date.today(), the server's date rather than IST). If no later expiry is listed,
    # the symbol has no recommendable contract -> None, never the un-buyable one.
    # See DoreOptionsSettings.stock_expiry_rollover_sessions.
    try:
        from utils.dore_options_engine import DORE_OPTIONS_DEFAULTS
        _window = int(getattr(DORE_OPTIONS_DEFAULTS, "stock_expiry_rollover_sessions", 1))
    except Exception:
        _window = 1
    tradable = [e for e in expiries if not in_stock_rollover_window(e, _window, today_ist)]
    if not tradable:
        logger.info("fetch_stock_atm_option: %s has no stock expiry outside the T-%d no-buy window "
                    "(nearest %s) — skipping", symbol, _window, expiries[0])
        return None
    expiry = tradable[0]
    # [2026-08-25, superseded by the rollover above] Roll past 0-DTE (today's own expiry) for single-stock
    # options. Unlike the index path (fetch_nearest_expiry/fetch_next_
    # expiry + stage5b's CURRENT_WEEK/NEXT_WEEK gate in dore_engine.py),
    # stocks were never given an equivalent rollover — dore_engine.py:592
    # documents stocks as assumed MONTHLY, so this 0-DTE case only shows
    # up once a month (today) and had no handling. On expiry day itself,
    # same-day OPTSTK premiums decay toward the tick floor for anything
    # that isn't deep ITM regardless of the underlying's ATR, which is
    # what was mass-failing validate_premium()'s "too low vs ATR" check
    # in DORE's rejections (18/25 rejections one cycle, all real chains/
    # OI, none of them a data-availability problem). DORE's own
    # _exit_before_expiry_rule() already mandates exiting 0-2 DTE
    # positions same day, so there's no reason to source a NEW entry
    # from an expiry that would need to be closed within hours anyway —
    # skip straight to the next available OPTSTK expiry instead.
    chain = _get_option_chain_with_retry(instrument_key, expiry)
    if not chain:
        return None

    try:
        def _md(row, leg, field, default=0):
            return ((row.get(leg) or {}).get("market_data") or {}).get(field, default) or default

        # 2026-07-21: see the identical helper in fetch_oi_resistance() —
        # option premium's own %Chg vs prior session's close_price, for
        # the DORE Options table's "Premium %Chg" column.
        def _premium_pct_chg(row, leg) -> Optional[float]:
            ltp, close = _md(row, leg, "ltp", 0), _md(row, leg, "close_price", 0)
            if not ltp or not close:
                return None
            return round((ltp - close) / close * 100, 2)

        def _greeks(row, leg):
            g = (row.get(leg) or {}).get("option_greeks") or {}
            return g.get("delta"), g.get("iv")

        best_ce = max(chain, key=lambda r: _md(r, "call_options", "oi"))
        best_pe = max(chain, key=lambda r: _md(r, "put_options", "oi"))

        # 2026-07-29: spot-dependent ATM lookup used to be a hard gate
        # (`if not spot: return None`) that dropped the ENTIRE row —
        # including ce_wall_strike/pe_wall_strike/total OI/PCR below,
        # none of which need spot at all. That's what was making stocks
        # vanish from the Options table (post-close, or any time
        # Upstox's `underlying_spot_price` field comes back empty for
        # that stock's chain — index chains kept reporting a spot value
        # so SENSEX/NIFTY/BANKNIFTY never hit this). Now matches
        # fetch_oi_resistance()'s fail-soft pattern: missing spot only
        # costs the ATM-specific fields (atm_strike/Greeks/IV/ATM
        # premium), never the whole row. ce_strike/pe_strike/ce_premium/
        # pe_premium fall back to the wall strike (best_ce/best_pe,
        # already computed) when there's no ATM row to pin them to.
        spot = next((r.get("underlying_spot_price") for r in chain if r.get("underlying_spot_price")), None)
        atm_row = None
        ce_delta = pe_delta = ce_iv = pe_iv = None
        if spot:
            try:
                atm_row = min(chain, key=lambda r: abs((r.get("strike_price") or 0) - spot))
                ce_delta, ce_iv = _greeks(atm_row, "call_options")
                pe_delta, pe_iv = _greeks(atm_row, "put_options")
            except Exception:
                logger.exception("fetch_stock_atm_option: ATM Greeks lookup failed for %s (non-fatal)", symbol)
                atm_row = None
        _ref_row = atm_row if atm_row is not None else best_ce   # fallback reference for ce_* below
        _ref_row_pe = atm_row if atm_row is not None else best_pe

        total_ce_oi = sum(_md(r, "call_options", "oi") for r in chain)
        total_pe_oi = sum(_md(r, "put_options", "oi") for r in chain)

        # 2026-07-23: full per-strike premium map, built from the SAME
        # chain fetch above — no extra API call. Fixes a bug where the
        # UI's "Premium" column showed the ATM strike's premium next to
        # whatever strike DORE's Stage 5 ITM-walk (stage5b_strike_and_expiry)
        # actually recommended, which is very often a DIFFERENT strike
        # once itm_steps > 0 (i.e. any "ITM" Strike Type row). Callers
        # should look up the recommended strike's real premium here
        # rather than trust ce_premium/pe_premium below, which stay
        # ATM-only (by design — Stage 3/4 scoring wants a stable ATM
        # reference point, not a moving target).
        # Keys rounded to 2dp — see identical fix/comment in
        # fetch_oi_resistance() above. Also carries ce_close/pe_close
        # (prior session's close) so Premium %Chg can be computed against
        # close, not scan-to-scan.
        strike_premiums = {
            round(r.get("strike_price"), 2): {
                "ce_premium": _md(r, "call_options", "ltp"),
                "pe_premium": _md(r, "put_options", "ltp"),
                "ce_oi": _md(r, "call_options", "oi"),
                "pe_oi": _md(r, "put_options", "oi"),
                "ce_close": _md(r, "call_options", "close_price"),
                "pe_close": _md(r, "put_options", "close_price"),
                # [2026-09 fix] see the identical fix/comment in
                # fetch_oi_resistance() above — bid_price/ask_price are
                # already in this same market_data block, just weren't
                # extracted, which meant validate_premium() always used
                # its blunt LTP-vs-prior-close fallback (20% flat
                # threshold) instead of a real spread check.
                "ce_bid": _md(r, "call_options", "bid_price"),
                "ce_ask": _md(r, "call_options", "ask_price"),
                "pe_bid": _md(r, "put_options", "bid_price"),
                "pe_ask": _md(r, "put_options", "ask_price"),
                **_strike_depth_fields(r),
                # [2026-10-23, Greeks Phase 1] see the identical addition
                # in fetch_oi_resistance() and _strike_greeks_fields().
                **_strike_greeks_fields(r, spot),
                **_strike_prev_oi_fields(r, spot),
            }
            for r in chain if r.get("strike_price") is not None
        }

        return {
            "expiry":      expiry,
            "spot":        float(spot) if spot else 0.0,
            "atm_strike":  atm_row.get("strike_price") if atm_row is not None else None,
            "strike_interval": _derive_strike_interval(chain, (atm_row or best_ce).get("strike_price")),
            "strike_premiums": strike_premiums,
            # Falls back to the OI-wall strike/premium (spot-independent)
            # when there's no live spot to pin an ATM row to — same
            # fail-soft contract as fetch_oi_resistance() for indices.
            # `atm_strike` above stays None in that case so callers can
            # still tell "true ATM" apart from "wall fallback."
            "ce_strike":   _ref_row.get("strike_price"),
            "ce_premium":  _md(_ref_row, "call_options", "ltp"),
            "ce_premium_pct_chg": _premium_pct_chg(_ref_row, "call_options"),
            "ce_oi":       _md(_ref_row, "call_options", "oi"),
            "ce_delta":    ce_delta, "ce_iv": ce_iv,
            "pe_strike":   _ref_row_pe.get("strike_price"),
            "pe_premium":  _md(_ref_row_pe, "put_options", "ltp"),
            "pe_premium_pct_chg": _premium_pct_chg(_ref_row_pe, "put_options"),
            "pe_oi":       _md(_ref_row_pe, "put_options", "oi"),
            "pe_delta":    pe_delta, "pe_iv": pe_iv,
            "pcr":         round(total_pe_oi / total_ce_oi, 3) if total_ce_oi else None,
            # ── Real OI wall (for DORE's Corridor stage) ──────────────
            "ce_wall_strike": best_ce.get("strike_price"),
            "ce_wall_oi":      _md(best_ce, "call_options", "oi"),
            "pe_wall_strike": best_pe.get("strike_price"),
            "pe_wall_oi":      _md(best_pe, "put_options", "oi"),
            "total_ce_oi":     total_ce_oi,
            "total_pe_oi":     total_pe_oi,
        }
    except Exception:
        logger.warning("Upstox stock option-chain fetch failed for %s", symbol, exc_info=True)
        return None


def fetch_batch_stock_atm_options_upstox(symbols: list, progress_cb=None) -> dict:
    """Concurrent ATM Call+Put fetch for a (already-gated, short) list of
    stock symbols — same ThreadPoolExecutor + throttle pattern as
    fetch_batch_intraday_5m_upstox()/fetch_batch_ema9_21_upstox(), since
    /v2/option/chain has no multi-symbol batch variant either.

    2026-07-20: added alongside _get_option_chain_with_retry() to fix
    utils.dore_fo_screener.compute_fo_opportunities() (Stage 3), which
    was calling fetch_stock_atm_option() ONE SYMBOL AT A TIME in a
    sequential for-loop — the same anti-pattern Stage 2 had, just one
    stage later in the funnel, and with the added problem that the
    underlying single-symbol call had zero rate-limit retry protection
    until this refactor. Together those two issues meant Stage 3 could
    still collapse a healthy 15-25-symbol Live Candidate Pool down to
    ~1 successful option-chain fetch even after Stage 2 was fixed.

    Returns {symbol: {...fetch_stock_atm_option()'s dict...}} — symbols
    with no listed options / a failed fetch are simply omitted, same
    fail-soft-per-symbol contract as every other batch fetcher here.
    """
    from utils.option_chain_diagnostics import (
        _OC_MAX_WORKERS, record_symbols_evaluated, record_failed,
    )

    if not symbols:
        return {}
    if is_token_expired():
        logger.warning("Upstox token likely expired (past 3:30 AM IST) — skipping ATM-option batch fetch")
        return {}

    record_symbols_evaluated(len(symbols))

    result: dict = {}
    done = 0
    # 2026-07-29: was using the general _MAX_WORKERS=12 pool sized for
    # candle/quote fetches. Option-chain now has its own smaller worker
    # cap (_OC_MAX_WORKERS, see utils.option_chain_diagnostics) so this
    # batch can't fan out more concurrent /v2/option/chain requests than
    # the dedicated rate limiter is tuned for — the workers would just
    # queue up behind acquire_option_chain_slot() otherwise, but keeping
    # the pool itself smaller avoids holding 12 threads + retries open
    # at once for an endpoint budgeted at 3 req/s.
    with ThreadPoolExecutor(max_workers=_OC_MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_stock_atm_option, sym): sym for sym in symbols}
        for fut in as_completed(futures):
            sym = futures[fut]
            try:
                opt = fut.result()
                if opt is not None:
                    result[sym] = opt
                else:
                    # Fetch returned cleanly but no data (no listed
                    # options / repeated failure already logged +
                    # recorded inside _get_option_chain_with_retry).
                    # Mark explicitly so the caller (DORE Stage 3) can
                    # report OPTION_CHAIN_UNAVAILABLE instead of the
                    # symbol just silently vanishing from the funnel.
                    record_failed(sym)
            except Exception as exc:
                logger.warning("Upstox ATM-option batch fetch failed for %s: %s", sym, exc)
                record_failed(sym)
            done += 1
            if progress_cb:
                progress_cb(done, len(symbols))
    return result
