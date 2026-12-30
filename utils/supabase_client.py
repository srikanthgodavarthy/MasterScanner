"""
Neon/Postgres read/write helpers for Trinity (NSE Nifty 500 scanner).

[MIGRATION NOTE, 2026-08] This module used to wrap supabase-py's
PostgREST client (`client.table("x").select()/.insert()/.upsert()/
.execute()`). Neon is plain Postgres with no REST layer, so every
function below now issues parameterized SQL directly through
utils.db (a psycopg2 connection pool) instead.

Every public function name and signature is UNCHANGED from the
Supabase version — every caller across pages/*.py,
scheduler/scan_worker.py, utils/oi_snapshot_store.py,
utils/scan_state.py, utils/system_state.py etc. needed zero edits.

get_client() is kept as a thin compatibility shim: it returns the Neon
connection pool object (truthy) if NEON_DATABASE_URL is configured, or
None otherwise — the same "is None -> not configured" pattern every
caller in this codebase already checks before doing anything.

SCHEMA_SQL (and every *_MIGRATION_SQL block) at the bottom is UNCHANGED
from the Supabase version — it was always plain Postgres DDL/plpgsql
(none of Supabase's platform-specific magic — RLS policies, storage,
auth — ever leaked into this file's SQL), so it runs as-is against
Neon. Run it once via `psql "$NEON_DATABASE_URL" -f schema.sql` or
Neon's SQL Editor.

Tables
------
scan_snapshots   – one row per stock per scan run (top-50 results)
backtest_results – full trade log from backtests
watchlist        – user-curated watchlist with optional notes
(...and everything else — see SCHEMA_SQL below)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, date, timezone
from typing import Optional

import pandas as pd
import streamlit as st
from psycopg2.extras import Json

from utils import db

logger = logging.getLogger(__name__)


# ─── CLIENT (compatibility shim) ───────────────────────────────────────

def get_client():
    """
    Returns the Neon connection pool if NEON_DATABASE_URL is configured,
    or None otherwise. Kept for backward compatibility with every
    caller in this codebase that already does `if client is None: ...`
    before touching persistence — behaves identically to the old
    Supabase get_client()'s "no secrets configured -> None" contract.
    """
    return db.get_pool()


def _is_available() -> bool:
    return get_client() is not None


# ─── SCAN SNAPSHOTS ───────────────────────────────────────────────────────────

def save_scan_snapshot(df: pd.DataFrame, label: str = "") -> bool:
    """
    Persist the top-50 scanner results to scan_snapshots.

    Parameters
    ----------
    df    : DataFrame returned by run_scanner() — must contain all Score columns.
    label : Optional human label (e.g. timeframe, note).

    Returns True on success, False otherwise.
    """
    if not db.is_available() or df.empty:
        return False

    run_ts = datetime.now(timezone.utc).isoformat()
    top50 = df.head(50)

    rows = []
    for _, row in top50.iterrows():
        rows.append({
            "run_at":    run_ts,
            "label":     label or "",
            "symbol":    str(row.get("Stock", "")),
            "score":     int(row.get("Score", 0)),
            "action":    str(row.get("Action", "")),
            "cci":       int(row.get("CCI", 0)),
            "cci_state": str(row.get("CCI State", "")),
            "cci_sig":   str(row.get("CCI Sig", "")),
            "qual":      str(row.get("Qual", "")),
            "pct_chg":   float(row.get("%Chg", 0.0)),
            "entry":     int(row.get("Entry", 0)),
            "sl":        int(row.get("SL", 0)),
            "t1":        int(row.get("T1", 0)),
            "t2":        int(row.get("T2", 0)),
            "t3":        int(row.get("T3", 0)),
        })

    try:
        db.insert_rows("scan_snapshots", rows)
        return True
    except Exception as exc:
        logger.error("save_scan_snapshot failed: %s", exc)
        return False


@st.cache_data(ttl=30, show_spinner=False)
def load_scan_history(limit: int = 10) -> pd.DataFrame:
    """
    Returns the N most-recent distinct scan run timestamps + their top rows.

    [2026-08-26, SG-flagged slowness review] Was the one uncached DB
    call left in this module's scan-facing path — every other read here
    (load_sector_snapshot_history, etc.) already carries a TTL. Its only
    caller, add_streak_column() in scanner_engine.py, is invoked once
    per manual "Run Scan" click from pages/scanner.py, so this was
    firing a fresh `SELECT * ... LIMIT {limit*50}` (up to 2,500 rows)
    against Neon on every single scan — even back-to-back scans
    seconds apart got no benefit from each other. 30s TTL (not 300s,
    unlike the sector-snapshot read above) because scan_snapshots is
    written to far more frequently and a stale streak read would show
    the wrong recent-tier history; still collapses any burst of clicks
    or reruns within the same half-minute into one DB hit.
    """
    if not db.is_available():
        return pd.DataFrame()

    try:
        rows = db.fetch_all(
            "SELECT * FROM scan_snapshots ORDER BY run_at DESC LIMIT %s",
            (limit * 50,),          # up to 50 stocks per run
        )
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df["run_at"] = pd.to_datetime(df["run_at"])
        return df
    except Exception as exc:
        logger.error("load_scan_history failed: %s", exc)
        return pd.DataFrame()


# ─── FULL SCAN SNAPSHOTS (Dashboard/Scanner split, 2026-07) ────────────────────

def _latest_archived_trading_date() -> Optional[date]:
    """
    Lightweight check — returns just the `trading_date` of the most
    recent scan_daily_archive row (or None if the table is empty /
    Neon unavailable), without pulling its `data` JSON blob.
    """
    if not db.is_available():
        return None
    try:
        row = db.fetch_one(
            "SELECT trading_date FROM scan_daily_archive ORDER BY trading_date DESC LIMIT 1"
        )
        if not row:
            return None
        return pd.to_datetime(row["trading_date"]).date()
    except Exception as exc:
        logger.error("_latest_archived_trading_date failed: %s", exc)
        return None


def _is_unique_violation_error(exc: Exception) -> bool:
    """True if `exc` looks like a Postgres unique-constraint violation
    (SQLSTATE 23505) — i.e. two processes both tried to archive the same
    trading_date and the DB-level UNIQUE constraint correctly let only
    one win. Not an error for archive_daily_scan()'s purposes."""
    try:
        import psycopg2
        if isinstance(exc, psycopg2.errors.UniqueViolation):
            return True
    except Exception:
        pass
    msg = str(exc)
    return "23505" in msg or "duplicate key value violates unique constraint" in msg


def archive_daily_scan(df: pd.DataFrame, metadata: Optional[dict] = None) -> bool:
    """
    Archive the FULL scanner result (all rows, all columns) as a single
    immutable JSON row in scan_daily_archive — ONE ROW PER TRADING DAY.
    See the original module's architecture note (kept in git history) —
    live_scanner_state/dore_live_state are the ONLY operational read
    path; this is a long-term, immutable, daily ARCHIVE.

    Gating is TWO-LAYERED:
      1. Application-level: checks _latest_archived_trading_date()
         before writing at all.
      2. Database-level: trading_date has a UNIQUE constraint, so even
         if two processes both pass check #1 in a race, only one insert
         can ever succeed — the other's unique-violation is caught here
         and treated as "already archived", not a failure.

    Returns True if archived (or already archived for today's trading
    day — not an error), False only on an actual failure.
    """
    from utils.time_utils import today_ist

    if not db.is_available() or df.empty:
        return False

    trading_date = today_ist()
    if _latest_archived_trading_date() == trading_date:
        return True   # already archived today — not a failure, just a no-op

    run_ts = datetime.now(timezone.utc).isoformat()

    try:
        # [2026-08-17] This is THE serialization boundary for the archive
        # table — full universe, every column, one immutable JSON row per
        # trading day (the largest single matrix this module writes out).
        # Downcast float64/int64 columns to their smallest safe dtype
        # here, before the astype(object) upcast below (which would make
        # a downcast a no-op) — see json_sanitize.prepare_output_payload()'s
        # docstring for why this stays scoped to boundaries like this one
        # rather than applied earlier in the scan pipeline.
        from utils.json_sanitize import prepare_output_payload
        safe_df = prepare_output_payload(df)
        safe_df = safe_df.astype(object).where(pd.notnull(safe_df), None)
        records = json.loads(safe_df.to_json(orient="records", date_format="iso"))
    except Exception as exc:
        logger.error("archive_daily_scan: serialization failed: %s", exc)
        return False

    try:
        db.execute(
            """INSERT INTO scan_daily_archive (run_at, trading_date, row_count, metadata, data)
               VALUES (%s, %s, %s, %s, %s)""",
            (run_ts, trading_date.isoformat(), len(records), Json(db.json_safe(metadata or {})), Json(records)),
        )
        logger.info("archive_daily_scan: archived trading day %s (%d rows)", trading_date, len(records))
        return True
    except Exception as exc:
        if _is_unique_violation_error(exc):
            logger.info("archive_daily_scan: trading day %s already archived by another "
                        "process (unique constraint) — not an error.", trading_date)
            return True
        logger.error("archive_daily_scan failed: %s", exc)
        return False


def load_latest_daily_archive() -> tuple[pd.DataFrame, dict, str]:
    """
    Returns (df, metadata, trading_date_str) for the most recently
    archived trading day, or (empty DataFrame, {}, "") if none exists /
    Neon is unavailable.
    """
    if not db.is_available():
        return pd.DataFrame(), {}, ""

    try:
        row = db.fetch_one(
            "SELECT trading_date, metadata, data FROM scan_daily_archive "
            "ORDER BY trading_date DESC LIMIT 1"
        )
        if not row:
            return pd.DataFrame(), {}, ""

        records = row.get("data") or []
        metadata = row.get("metadata") or {}
        trading_date = row.get("trading_date", "")
        df = pd.DataFrame(records)
        return df, metadata, str(trading_date)
    except Exception as exc:
        logger.error("load_latest_daily_archive failed: %s", exc)
        return pd.DataFrame(), {}, ""


# ─── SECTOR ROTATION PERSISTENCE [2026-07-26] ───────────────────────────

def _latest_sector_snapshot_is_fresh(trading_date: date, min_refresh_mins: int) -> bool:
    """
    True if `trading_date` already has a sector_snapshots row written
    within the last `min_refresh_mins` minutes.
    """
    if not db.is_available():
        return False
    try:
        row = db.fetch_one(
            """SELECT scan_date, created_at FROM sector_snapshots
               WHERE scan_date = %s ORDER BY created_at DESC LIMIT 1""",
            (trading_date.isoformat(),),
        )
        if not row:
            return False
        last_written = pd.to_datetime(row["created_at"])
        if last_written.tzinfo is None:
            last_written = last_written.tz_localize("UTC")
        age_mins = (pd.Timestamp.now(tz="UTC") - last_written.tz_convert("UTC")).total_seconds() / 60.0
        return age_mins < min_refresh_mins
    except Exception as exc:
        logger.error("_latest_sector_snapshot_is_fresh failed: %s", exc)
        return False


_SECTOR_SNAPSHOT_MIN_REFRESH_MINS = 15


def save_sector_snapshot(rows: list[dict]) -> bool:
    """
    Upsert one trading day's worth of per-sector rows (the output of
    utils.sector_rotation.build_sector_snapshot_rows()) into
    sector_snapshots. Throttled (not blocked) — see
    _latest_sector_snapshot_is_fresh().
    """
    if not rows:
        return True

    if not db.is_available():
        return False

    try:
        trading_date = pd.to_datetime(rows[0]["scan_date"]).date()
    except Exception:
        trading_date = None

    if trading_date is not None and _latest_sector_snapshot_is_fresh(trading_date, _SECTOR_SNAPSHOT_MIN_REFRESH_MINS):
        return True   # written recently enough — not a failure, just throttled

    try:
        db.upsert_rows("sector_snapshots", rows, conflict_cols=["sector", "scan_date"])
        logger.info("save_sector_snapshot: upserted %d sector row(s) for %s", len(rows), trading_date)
        return True
    except Exception as exc:
        logger.error("save_sector_snapshot failed: %s", exc)
        return False


@st.cache_data(ttl=300, show_spinner=False)
def load_sector_snapshot_history(days: int = 60) -> pd.DataFrame:
    """
    Returns up to `days` trading days of sector_snapshots rows (all
    sectors, all columns) as a DataFrame. Cached 5 minutes.
    """
    if not db.is_available():
        return pd.DataFrame()

    cutoff = (datetime.now(timezone.utc) - pd.Timedelta(days=days)).date().isoformat()

    try:
        rows = db.fetch_all(
            """SELECT sector, scan_date, avg_chg, avg_leadership, opp_score,
                      elite_count, execute_count, watch_count, actionable_count,
                      stock_count, net_inflow_cr
               FROM sector_snapshots WHERE scan_date >= %s""",
            (cutoff,),
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_sector_snapshot_history failed: %s", exc)
        return pd.DataFrame()


# ─── RETENTION [Ops fix, 2026-07-25] ────────────────────────────────────

_SCAN_SNAPSHOTS_KEEP_ROWS = 5000
_SCAN_DAILY_ARCHIVE_KEEP_ROWS = 3650
_SECTOR_SNAPSHOTS_KEEP_ROWS = 50000


def prune_scan_snapshot_tables() -> dict:
    """
    Prunes scan_snapshots, scan_daily_archive, and sector_snapshots down
    to their respective retention windows via the prune_snapshot_table
    Postgres function (see utils/scan_state.py's SCHEMA_SQL).
    Returns {table_name: n_deleted_or_None}.
    """
    if not db.is_available():
        return {"scan_snapshots": None, "scan_daily_archive": None, "sector_snapshots": None}

    results = {}
    for table, keep in (
        ("scan_snapshots", _SCAN_SNAPSHOTS_KEEP_ROWS),
        ("scan_daily_archive", _SCAN_DAILY_ARCHIVE_KEEP_ROWS),
        ("sector_snapshots", _SECTOR_SNAPSHOTS_KEEP_ROWS),
    ):
        try:
            n = db.call_function("prune_snapshot_table", {"p_table": table, "p_keep": keep})
            if n:
                logger.info("prune_scan_snapshot_tables(%s): deleted %s row(s), keeping latest %s",
                            table, n, keep)
            results[table] = n
        except Exception as exc:
            from utils.system_state import _is_missing_function_error, _log_migration_required_once
            if _is_missing_function_error(exc):
                _log_migration_required_once("prune_snapshot_table", "prune_snapshot_table")
            else:
                logger.exception("prune_scan_snapshot_tables(%s) failed (non-fatal — will retry next cycle)", table)
            results[table] = None
    return results


# ─── WATCHLIST ────────────────────────────────────────────────────────────────

def load_watchlist() -> list[dict]:
    """
    Returns the current watchlist as a list of dicts with keys:
    symbol, notes, added_at.
    """
    if not db.is_available():
        return []
    try:
        return db.fetch_all(
            "SELECT symbol, notes, added_at FROM watchlist ORDER BY added_at DESC"
        )
    except Exception as exc:
        logger.error("load_watchlist failed: %s", exc)
        return []


def add_to_watchlist(symbol: str, notes: str = "") -> bool:
    """
    Add a single symbol. Silently ignores duplicates (upsert on symbol).
    """
    if not db.is_available():
        return False
    try:
        db.upsert_rows(
            "watchlist",
            [{
                "symbol":   symbol.upper().strip(),
                "notes":    notes.strip(),
                "added_at": datetime.now(timezone.utc).isoformat(),
            }],
            conflict_cols=["symbol"],
            update_cols=["notes", "added_at"],   # update notes if symbol exists
        )
        return True
    except Exception as exc:
        logger.error("add_to_watchlist failed: %s", exc)
        return False


def remove_from_watchlist(symbol: str) -> bool:
    """Remove a symbol from the watchlist."""
    if not db.is_available():
        return False
    try:
        db.execute("DELETE FROM watchlist WHERE symbol = %s", (symbol.upper().strip(),))
        return True
    except Exception as exc:
        logger.error("remove_from_watchlist failed: %s", exc)
        return False


def save_watchlist(symbols: list[str]) -> bool:
    """
    Replace the entire watchlist with a new list of symbols.
    Called from settings.py when the user edits the watchlist bulk.
    """
    if not db.is_available():
        return False
    try:
        # Clear existing
        db.execute("DELETE FROM watchlist WHERE symbol <> %s", ("",))

        if not symbols:
            return True

        rows = [
            {
                "symbol":   s.upper().strip(),
                "notes":    "",
                "added_at": datetime.now(timezone.utc).isoformat(),
            }
            for s in symbols
            if s.strip()
        ]
        db.insert_rows("watchlist", rows)
        return True
    except Exception as exc:
        logger.error("save_watchlist failed: %s", exc)
        return False


# ─── BACKTEST RESULTS ─────────────────────────────────────────────────────────

def save_backtest_results(trades_df: pd.DataFrame, run_label: str = "",
                           run_ts: str | None = None) -> bool:
    """
    Persist the full (or partial) backtest trade log.
    trades_df must have columns: symbol, entry_date, exit_date,
    entry_price, exit_price, sl, t1, t2, pnl_r, result

    run_ts: pass a shared timestamp (str, UTC isoformat) when calling this
    repeatedly for incremental/checkpoint saves of the SAME run.
    """
    if not db.is_available() or trades_df.empty:
        return False

    run_ts = run_ts or datetime.now(timezone.utc).isoformat()

    def _safe(val):
        if pd.isna(val):
            return None
        if isinstance(val, (pd.Timestamp, datetime, date)):
            return val.isoformat()
        return val

    rows = []
    for _, row in trades_df.iterrows():
        rows.append({
            "run_at":      run_ts,
            "run_label":   run_label,
            "symbol":      str(row.get("symbol", "")),
            "entry_date":  _safe(row.get("entry_date")),
            "exit_date":   _safe(row.get("exit_date")),
            "entry_price": _safe(row.get("entry_price")),
            "exit_price":  _safe(row.get("exit_price")),
            "sl":          _safe(row.get("sl")),
            "t1":          _safe(row.get("t1")),
            "t2":          _safe(row.get("t2")),
            "pnl_r":       _safe(row.get("pnl_r")),
            "result":      str(row.get("result", "")),
        })

    try:
        batch_size = 500
        for i in range(0, len(rows), batch_size):
            db.insert_rows("backtest_results", rows[i:i + batch_size])
        return True
    except Exception as exc:
        logger.error("save_backtest_results failed: %s", exc)
        return False


def load_backtest_runs(limit: int = 5) -> list[dict]:
    """Returns summary of the N most recent backtest runs."""
    if not db.is_available():
        return []
    try:
        return db.fetch_all(
            """SELECT run_at, run_label, symbol, result, pnl_r FROM backtest_results
               ORDER BY run_at DESC LIMIT %s""",
            (limit * 200,),
        )
    except Exception as exc:
        logger.error("load_backtest_runs failed: %s", exc)
        return []


def load_backtest_summary(limit: int = 5) -> pd.DataFrame:
    """Alias for load_backtest_runs, returns a DataFrame."""
    rows = load_backtest_runs(limit=limit)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


# ─── SIGNAL FIRST SEEN ────────────────────────────────────────────────────────

def upsert_first_seen(symbol_categories: list[tuple[str, str]]) -> bool:
    """
    Record the first date a symbol appeared in Elite / Execute.
    Never overwrites an existing first_seen (ON CONFLICT DO NOTHING) —
    the stock keeps its earliest "first seen" date forever.
    """
    if not db.is_available() or not symbol_categories:
        return False

    today = datetime.now(timezone.utc).date().isoformat()
    rows = [
        {"symbol": sym.upper().strip(), "first_seen": today, "category": cat}
        for sym, cat in symbol_categories
        if sym.strip()
    ]
    if not rows:
        return False

    try:
        db.upsert_rows("signal_first_seen", rows, conflict_cols=["symbol"], update_cols=[])
        return True
    except Exception as exc:
        logger.error("upsert_first_seen failed: %s", exc)
        return False


def load_first_seen() -> dict[str, str]:
    """
    Return a dict mapping symbol -> first_seen date string ("YYYY-MM-DD").
    """
    if not db.is_available():
        return {}
    try:
        rows = db.fetch_all("SELECT symbol, first_seen FROM signal_first_seen")
        if not rows:
            return {}
        return {row["symbol"]: str(row["first_seen"]) for row in rows}
    except Exception as exc:
        logger.error("load_first_seen failed: %s", exc)
        return {}


# ─── LIFECYCLE STATES ────────────────────────────────────────────────────────

def save_lifecycle_snapshot(rows: list[dict]) -> bool:
    """
    Persist a batch of lifecycle state rows to the lifecycle_states table.
    Uses upsert on (symbol, scan_date) so re-running a scan on the same
    date updates rather than duplicates.
    """
    if not db.is_available() or not rows:
        return False

    def _safe(v):
        if v is None:
            return None
        if isinstance(v, float) and (v != v):   # NaN check
            return None
        if isinstance(v, (pd.Timestamp, datetime)):
            return v.isoformat()
        return v

    clean = [{k: _safe(v) for k, v in r.items()} for r in rows]

    try:
        batch = 500
        for i in range(0, len(clean), batch):
            db.upsert_rows("lifecycle_states", clean[i:i + batch], conflict_cols=["symbol", "scan_date"])
        return True
    except Exception as exc:
        logger.error("save_lifecycle_snapshot failed: %s", exc)
        return False


def load_lifecycle_latest() -> pd.DataFrame:
    """
    Return the most-recent lifecycle state for every symbol
    (one row per symbol).
    """
    if not db.is_available():
        return pd.DataFrame()

    try:
        rows = db.fetch_all(
            "SELECT * FROM lifecycle_states ORDER BY scan_date DESC LIMIT 5000"
        )
        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df = (
            df.sort_values("scan_date", ascending=False)
            .drop_duplicates(subset=["symbol"], keep="first")
            .reset_index(drop=True)
        )
        return df
    except Exception as exc:
        logger.error("load_lifecycle_latest failed: %s", exc)
        return pd.DataFrame()


def load_lifecycle_history(symbol: str, limit_days: int = 90) -> pd.DataFrame:
    """
    Return all lifecycle_states rows for a single symbol over the last
    ``limit_days`` calendar days, ordered by scan_date ascending.
    """
    if not db.is_available():
        return pd.DataFrame()

    from datetime import timedelta
    cutoff = (datetime.now(timezone.utc) - timedelta(days=limit_days)).date().isoformat()

    try:
        rows = db.fetch_all(
            """SELECT * FROM lifecycle_states WHERE symbol = %s AND scan_date >= %s
               ORDER BY scan_date ASC""",
            (symbol.upper().strip(), cutoff),
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_lifecycle_history failed: %s", exc)
        return pd.DataFrame()


# ─── LIFECYCLE TRANSITIONS ────────────────────────────────────────────────────

def save_lifecycle_transitions(transitions: list[dict]) -> bool:
    """
    Persist detected lifecycle transitions.
    Each dict: symbol, from_stage, to_stage, from_date, to_date, direction.
    """
    if not db.is_available() or not transitions:
        return False
    try:
        batch = 500
        for i in range(0, len(transitions), batch):
            db.insert_rows("lifecycle_transitions", transitions[i:i + batch])
        return True
    except Exception as exc:
        logger.error("save_lifecycle_transitions failed: %s", exc)
        return False


def load_lifecycle_transitions(limit: int = 1000) -> pd.DataFrame:
    """Return the most-recent lifecycle transition events."""
    if not db.is_available():
        return pd.DataFrame()
    try:
        rows = db.fetch_all(
            "SELECT * FROM lifecycle_transitions ORDER BY to_date DESC LIMIT %s", (limit,)
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_lifecycle_transitions failed: %s", exc)
        return pd.DataFrame()


# ─── SETUP PLANS (frozen trade levels) ───────────────────────────────────────

_SETUP_PLAN_TRIGGER_COL = "locked_trigger"
# [2026-12-03] Optional setup_plans columns: a save must keep working when code is deployed before
# its migration has been run (TRIGGER_MIGRATION_SQL / CLOSED_PRICE_MIGRATION_SQL). The column the
# DB error names is dropped from the rows and the write retried.
_SETUP_PLAN_OPTIONAL_COLS = (_SETUP_PLAN_TRIGGER_COL, "closed_price")


def _drop_missing_optional_cols(rows: list, exc: Exception):
    """Return `rows` without the optional setup_plans columns named in `exc`, or None when the
    error names none of them (so the caller re-raises/logs it as a genuine failure)."""
    missing = [c for c in _SETUP_PLAN_OPTIONAL_COLS if c in str(exc)]
    if not missing:
        return None
    logger.warning("setup_plans is missing column(s) %s -- run the matching migration SQL; "
                   "retrying without them", ", ".join(missing))
    return [{k: v for k, v in r.items() if k not in missing} for r in rows]

def upsert_setup_plan(plan_dict: dict) -> bool:
    """
    Persist (insert or update) one SetupPlan to the setup_plans table.
    ``plan_dict`` should be the output of SetupPlan.to_db_dict().
    Uses upsert on setup_id (PRIMARY KEY).
    """
    if not db.is_available() or not plan_dict:
        return False

    def _safe(v):
        if v is None:
            return None
        if isinstance(v, float) and (v != v):
            return None
        return v

    row = {k: _safe(v) for k, v in plan_dict.items()}

    try:
        db.upsert_rows("setup_plans", [row], conflict_cols=["setup_id"])
        return True
    except Exception as exc:
        # [2026-11-04 / 2026-12-03] tolerate not-yet-migrated optional columns (see above).
        for _ in range(len(_SETUP_PLAN_OPTIONAL_COLS)):
            stripped = _drop_missing_optional_cols([row], exc)
            if stripped is None:
                break
            row = stripped[0]
            try:
                db.upsert_rows("setup_plans", [row], conflict_cols=["setup_id"])
                return True
            except Exception as exc2:
                exc = exc2
        logger.error("upsert_setup_plan failed: %s", exc)
        return False


def upsert_setup_plans_batch(plans: list[dict]) -> bool:
    """Persist a batch of SetupPlan dicts. Returns True if all batches succeeded."""
    if not db.is_available() or not plans:
        return False

    def _safe(v):
        if v is None:
            return None
        if isinstance(v, float) and (v != v):
            return None
        return v

    clean = [{k: _safe(v) for k, v in p.items()} for p in plans]

    def _write(rows):
        batch_size = 200
        for i in range(0, len(rows), batch_size):
            db.upsert_rows("setup_plans", rows[i:i + batch_size], conflict_cols=["setup_id"])

    try:
        _write(clean)
        return True
    except Exception as exc:
        # [2026-11-04 / 2026-12-03] tolerate not-yet-migrated optional columns (see above).
        for _ in range(len(_SETUP_PLAN_OPTIONAL_COLS)):
            stripped = _drop_missing_optional_cols(clean, exc)
            if stripped is None:
                break
            clean = stripped
            try:
                _write(clean)
                return True
            except Exception as exc2:
                exc = exc2
        logger.error("upsert_setup_plans_batch failed: %s", exc)
        return False


def _setup_plan_from_row(row: dict) -> "object":
    """Build a SetupPlan from a raw setup_plans row, normalizing any
    pre-v9 status values (FORMING/INVALIDATED) onto the new vocabulary."""
    from utils.setup_persistence import SetupPlan, _normalize_legacy_status

    locked_rec = row.get("locked_recommendation") or row.get("locked_category") or ""
    return SetupPlan(
        setup_id               = row.get("setup_id",               ""),
        symbol                 = row.get("symbol",                 ""),
        first_seen_date        = str(row.get("first_seen_date",    "")),
        first_actionable_date  = str(row.get("first_actionable_date", "")),
        entry_locked            = float(row.get("entry_locked",     0) or 0),
        sl_locked                = float(row.get("sl_locked",        0) or 0),
        t1_locked                = float(row.get("t1_locked",        0) or 0),
        t2_locked                = float(row.get("t2_locked",        0) or 0),
        t3_locked                = float(row.get("t3_locked",        0) or 0),
        locked_recommendation   = locked_rec,
        locked_category          = locked_rec,
        locked_rr                = float(row.get("locked_rr",        0) or 0),
        locked_leadership        = int(row.get("locked_leadership",  0) or 0),
        locked_conviction        = int(row.get("locked_conviction",  0) or 0),
        locked_entry_quality     = int(row.get("locked_entry_quality",0) or 0),
        locked_extension         = int(row.get("locked_extension",   0) or 0),
        locked_pct_chg           = float(row.get("locked_pct_chg",   0) or 0),
        locked_vol_ratio         = float(row.get("locked_vol_ratio", 0) or 0),
        locked_norm_score        = int(float(row.get("locked_norm_score", 0) or 0)),
        locked_trigger           = row.get("locked_trigger") or "",
        contributing_sources     = row.get("contributing_sources") or "",
        conflict_flag            = bool(row.get("conflict_flag") or False),
        conflict_reason          = row.get("conflict_reason") or "",
        source_entries           = row.get("source_entries") or "",
        status                   = _normalize_legacy_status(row.get("status", "WAITING")),
        status_reason            = row.get("status_reason") or row.get("invalidation_reason", "") or "",
        created_at                = str(row.get("created_at", "") or ""),
        activated_at              = str(row.get("activated_at", "") or ""),
        t1_hit_at                  = str(row.get("t1_hit_at", "") or ""),
        closed_at                 = str(row.get("closed_at", "") or ""),
        closed_price              = float(row.get("closed_price", 0) or 0),
        invalidation_reason      = row.get("invalidation_reason",    "") or "",
        invalidated_date          = str(row.get("invalidated_date",   "") or ""),
        source                    = row.get("source") or "LS",
    )


def load_open_setup_plans() -> dict:
    """
    Return every OPEN setup plan (status IN WAITING/ACTIVE/T1_HIT) as a
    dict: {symbol: SetupPlan}.

    [2026-09-08, SG request — single-symbol-persistent Active Setups]
    Explicitly resolves cross-source collisions oldest-plan-wins by
    created_at, rather than the previous accidental last-row-in-result-
    set-wins behaviour (Postgres row order was never guaranteed to
    correlate with created_at, so which plan LS's own lifecycle-advance
    logic operated on for a multi-source symbol was effectively
    non-deterministic before this fix — a real data-integrity gap, not
    just a display one). This is a pure read-side safety net; the
    actual dedup decision (never minting a second plan in the first
    place) lives in enrich_scanner_row()/mint_or_advance_momentum_plan()
    — see those functions' 2026-09-08 comments. This fallback only
    matters for plans that predate that fix, or any edge case where two
    open plans still exist on one symbol.
    """
    if not db.is_available():
        return {}
    try:
        rows = db.fetch_all(
            "SELECT * FROM setup_plans WHERE status = ANY(%s)",
            (["WAITING", "ACTIVE", "T1_HIT"],),
        )
        if not rows:
            return {}
        result: dict = {}
        for row in rows:
            plan = _setup_plan_from_row(row)
            existing = result.get(plan.symbol)
            if existing is None or (plan.created_at or "") < (existing.created_at or ""):
                result[plan.symbol] = plan
        return result
    except Exception as exc:
        logger.error("load_open_setup_plans failed: %s", exc)
        return {}


def load_all_open_setup_plans() -> list:
    """[2026-11-18] EVERY open setup plan (WAITING / ACTIVE / T1_HIT) as a list -- no per-symbol
    collapsing, unlike load_open_setup_plans() (oldest plan per symbol wins). Used by the
    price-independent age sweep so duplicate or orphaned plans can't escape their window."""
    if not db.is_available():
        return []
    try:
        rows = db.fetch_all(
            "SELECT * FROM setup_plans WHERE status = ANY(%s)",
            (["WAITING", "ACTIVE", "T1_HIT"],),
        )
        return [_setup_plan_from_row(r) for r in (rows or [])]
    except Exception as exc:
        logger.error("load_all_open_setup_plans failed: %s", exc)
        return []


def load_open_setup_plans_by_source(source: str) -> dict:
    """
    [2026-09-05, SG request — Momentum bucket] Same shape as
    load_open_setup_plans() above ({symbol: SetupPlan}, OPEN statuses
    only) but scoped to a single source column value (e.g. "MOM"). Exists
    so a MOM plan and an LS/PB plan on the same symbol can be tracked in
    two separate dicts rather than colliding in one symbol-keyed dict —
    load_open_setup_plans() alone cannot represent both being open on
    the same symbol at once.
    """
    if not db.is_available():
        return {}
    try:
        rows = db.fetch_all(
            "SELECT * FROM setup_plans WHERE status = ANY(%s) AND source = %s",
            (["WAITING", "ACTIVE", "T1_HIT"], source),
        )
        if not rows:
            return {}
        result = {}
        for row in rows:
            plan = _setup_plan_from_row(row)
            result[plan.symbol] = plan
        return result
    except Exception as exc:
        logger.error("load_open_setup_plans_by_source(%s) failed: %s", source, exc)
        return {}


def load_active_setup_plans() -> dict:
    """Deprecated name, kept for backward compatibility. Returns every
    OPEN plan (WAITING/ACTIVE/T1_HIT), not just status=='ACTIVE'."""
    return load_open_setup_plans()


def load_all_setup_plans(limit: int = 500) -> "pd.DataFrame":
    """Return all setup plans (any status) as a DataFrame for history/audit views."""
    if not db.is_available():
        return pd.DataFrame()
    try:
        rows = db.fetch_all(
            "SELECT * FROM setup_plans ORDER BY first_actionable_date DESC LIMIT %s", (limit,)
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_all_setup_plans failed: %s", exc)
        return pd.DataFrame()


def load_setup_plan(symbol: str) -> "Optional[object]":
    """Return the most-recent setup plan for a single symbol (any status)."""
    if not db.is_available():
        return None
    try:
        rows = db.fetch_all(
            """SELECT * FROM setup_plans WHERE symbol = %s
               ORDER BY first_actionable_date DESC LIMIT 1""",
            (symbol.upper().strip(),),
        )
        if not rows:
            return None
        return _setup_plan_from_row(rows[0])
    except Exception as exc:
        logger.error("load_setup_plan failed for %s: %s", symbol, exc)
        return None


def close_setup_plan_manually(setup_id: str, reason: str = "Manual exit",
                              price: "float | None" = None) -> bool:
    """
    Persist a manual trade exit from the 'Active Plans' dashboard.
    """
    from utils.setup_persistence import close_plan_manually

    if not db.is_available() or not setup_id:
        return False

    try:
        rows = db.fetch_all("SELECT * FROM setup_plans WHERE setup_id = %s LIMIT 1", (setup_id,))
        if not rows:
            return False
        plan = _setup_plan_from_row(rows[0])
        if not close_plan_manually(plan, reason=reason, price=price):
            return False
        return upsert_setup_plan(plan.to_db_dict())
    except Exception as exc:
        logger.error("close_setup_plan_manually failed for %s: %s", setup_id, exc)
        return False


# ─── F&O SETUP PLANS (frozen option-premium levels — DORE Options tab) ────────

def upsert_fo_setup_plan(plan_dict: dict) -> bool:
    """Persist (insert or update) one FOSetupPlan — plan_dict is the
    output of FOSetupPlan.to_db_dict(). Upserts on setup_id."""
    if not db.is_available() or not plan_dict:
        return False

    def _safe(v):
        if v is None:
            return None
        if isinstance(v, float) and (v != v):
            return None
        return v

    row = {k: _safe(v) for k, v in plan_dict.items()}
    try:
        db.upsert_rows("fo_setup_plans", [row], conflict_cols=["setup_id"])
        return True
    except Exception as exc:
        logger.error("upsert_fo_setup_plan failed: %s", exc)
        return False


def upsert_fo_setup_plans_batch(plans: list[dict]) -> bool:
    """Persist a batch of FOSetupPlan dicts. Returns True if all batches succeeded."""
    if not db.is_available() or not plans:
        return False

    def _safe(v):
        if v is None:
            return None
        if isinstance(v, float) and (v != v):
            return None
        return v

    clean = [{k: _safe(v) for k, v in p.items()} for p in plans]
    try:
        batch_size = 200
        for i in range(0, len(clean), batch_size):
            db.upsert_rows("fo_setup_plans", clean[i:i + batch_size], conflict_cols=["setup_id"])
        return True
    except Exception as exc:
        logger.error("upsert_fo_setup_plans_batch failed: %s", exc)
        return False


def _fo_setup_plan_from_row(row: dict) -> "object":
    from utils.fo_setup_persistence import FOSetupPlan

    return FOSetupPlan(
        setup_id                 = row.get("setup_id", ""),
        symbol                    = row.get("symbol", ""),
        leg                       = row.get("leg", ""),
        strike                    = float(row.get("strike", 0) or 0),
        expiry                    = row.get("expiry", "") or "",
        expiry_date               = row.get("expiry_date", "") or "",
        first_seen_date           = str(row.get("first_seen_date", "")),
        created_date               = str(row.get("created_date", "")),
        entry_locked               = float(row.get("entry_locked", 0) or 0),
        sl_locked                   = float(row.get("sl_locked", 0) or 0),
        t1_locked                   = float(row.get("t1_locked", 0) or 0),
        t2_locked                   = float(row.get("t2_locked", 0) or 0),
        locked_recommendation      = row.get("locked_recommendation", "") or "",
        locked_opportunity_score  = float(row.get("locked_opportunity_score", 0) or 0),
        locked_strike_type         = row.get("locked_strike_type", "") or "",
        status                     = row.get("status", "WAITING") or "WAITING",
        status_reason               = row.get("status_reason", "") or "",
        created_at                  = str(row.get("created_at", "") or ""),
        activated_at                = str(row.get("activated_at", "") or ""),
        activation_price            = float(row.get("activation_price", 0) or 0),
        t1_hit_at                    = str(row.get("t1_hit_at", "") or ""),
        closed_at                   = str(row.get("closed_at", "") or ""),
    )


def load_open_fo_setup_plans() -> dict:
    """Return every OPEN F&O setup plan as {contract_key: FOSetupPlan}."""
    if not db.is_available():
        return {}
    try:
        rows = db.fetch_all(
            "SELECT * FROM fo_setup_plans WHERE status = ANY(%s)",
            (["WAITING", "ACTIVE", "T1_HIT"],),
        )
        if not rows:
            return {}
        result = {}
        for row in rows:
            plan = _fo_setup_plan_from_row(row)
            result[plan.contract_key] = plan
        return result
    except Exception as exc:
        logger.error("load_open_fo_setup_plans failed: %s", exc)
        return {}


def load_all_fo_setup_plans(limit: int = 500) -> pd.DataFrame:
    """All F&O setup plans (any status), for history/audit views."""
    if not db.is_available():
        return pd.DataFrame()
    try:
        rows = db.fetch_all(
            "SELECT * FROM fo_setup_plans ORDER BY created_date DESC LIMIT %s", (limit,)
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_all_fo_setup_plans failed: %s", exc)
        return pd.DataFrame()


def close_fo_setup_plan_manually(setup_id: str, reason: str = "Manual exit") -> bool:
    """Manual exit hook (ACTIVE/T1_HIT -> CLOSED only)."""
    if not db.is_available() or not setup_id:
        return False
    try:
        rows = db.fetch_all("SELECT * FROM fo_setup_plans WHERE setup_id = %s LIMIT 1", (setup_id,))
        if not rows:
            return False
        plan = _fo_setup_plan_from_row(rows[0])
        if plan.status not in ("ACTIVE", "T1_HIT"):
            return False
        from utils.fo_setup_persistence import FOSetupPlanStatus, _now_iso
        plan.status, plan.status_reason = FOSetupPlanStatus.CLOSED, reason
        plan.closed_at = _now_iso()
        return upsert_fo_setup_plan(plan.to_db_dict())
    except Exception as exc:
        logger.error("close_fo_setup_plan_manually failed for %s: %s", setup_id, exc)
        return False


# ─── DORE OPTIONS ENGINE PLANS (locked entry premium — DORE Options tab) ──────

# Observation-only columns that arrive via hand-run migrations; see the
# fallback in upsert_dore_options_plans_batch().
_DORE_OPTIONAL_COLUMNS = (
    "gamma_blast_level_at_mint", "gamma_blast_score_at_mint", "gamma_blast_risk_at_mint",
)
# [2026-10-28] Second group: expected move + Greeks at mint, added by
# DORE_OPTIONS_PLANS_GREEKS_MIGRATION_SQL. Kept as its own group (not merged
# into the tuple above) so a half-migrated database only loses the group
# whose migration hasn't been run, never the other one's data.
_DORE_GREEKS_OPTIONAL_COLUMNS = (
    "expected_move_at_mint", "expected_move_pct_at_mint", "greeks_theta_at_mint",
    "greeks_gamma_at_mint", "greeks_fav_pct_at_mint", "greeks_method_at_mint",
    "greeks_reliable_at_mint", "greeks_theta_verified_at_mint",
)
# [2026-10-28 review] Third group: the stock price the expected move points to,
# added by DORE_OPTIONS_PLANS_EXPECTED_PRICE_MIGRATION_SQL. Its own group so a
# database that has the second migration but not this one keeps persisting
# expected move / theta / gamma.
_DORE_EXPECTED_PRICE_OPTIONAL_COLUMNS = ("expected_price_at_mint",)
# [2026-11-20] Fourth group: the shadow path of plans that never enter (mint premium / levels,
# pre-entry high / low, first touches), added by DORE_OPTIONS_PLANS_SHADOW_MIGRATION_SQL. Its own
# group so a database without it keeps persisting everything else.
_DORE_SHADOW_OPTIONAL_COLUMNS = (
    "mint_premium", "mint_sl", "mint_t1", "mint_t2", "pre_entry_hi", "pre_entry_lo",
    "shadow_sl_at", "shadow_t1_at", "shadow_t2_at",
)
# [2026-12-14] Fifth group: gate inputs frozen at mint, plus entry-time and live position Greeks,
# added by DORE_OPTIONS_PLANS_LIVE_GREEKS_MIGRATION_SQL. Its own group so a database without it
# keeps persisting everything else.
_DORE_LIVE_GREEKS_OPTIONAL_COLUMNS = (
    "greeks_delta_at_mint", "greeks_vega_at_mint", "greeks_iv_at_mint",
    "greeks_be_sigma_at_mint", "greeks_t1_sigma_req_at_mint",
    "delta_at_entry", "gamma_at_entry", "theta_at_entry", "vega_at_entry", "iv_at_entry",
    "greeks_entry_at", "greeks_entry_check",
    "live_delta", "live_gamma", "live_theta", "live_vega", "live_iv", "live_greeks_at",
)
# [2026-12-14] Sixth group: the strike-level PCR frozen at mint (its own group so it can be
# migrated independently of the Greeks columns above).
_DORE_ZONE_PCR_OPTIONAL_COLUMNS = ("zone_pcr_at_mint",)
_DORE_OPTIONAL_COLUMN_GROUPS = (_DORE_OPTIONAL_COLUMNS, _DORE_GREEKS_OPTIONAL_COLUMNS,
                                _DORE_EXPECTED_PRICE_OPTIONAL_COLUMNS, _DORE_SHADOW_OPTIONAL_COLUMNS,
                                _DORE_LIVE_GREEKS_OPTIONAL_COLUMNS, _DORE_ZONE_PCR_OPTIONAL_COLUMNS)


def upsert_dore_options_plans_batch(plans: list[dict]) -> bool:
    """Persist a batch of DoreOptionsPlan dicts (to_db_dict() output).
    Upserts on plan_id. Returns True if all batches succeeded."""
    if not db.is_available() or not plans:
        return False

    def _safe(v):
        if v is None:
            return None
        if isinstance(v, float) and (v != v):
            return None
        return v

    clean = [{k: _safe(v) for k, v in p.items()} for p in plans]

    def _write(rows):
        batch_size = 200
        for i in range(0, len(rows), batch_size):
            db.upsert_rows("dore_options_plans", rows[i:i + batch_size], conflict_cols=["plan_id"])

    try:
        _write(clean)
        return True
    except Exception as exc:
        # [2026-10-26] Columns added by a hand-run migration. If the code is
        # deployed first, every mint would fail on "column ... does not
        # exist" -- retry WITHOUT the optional observation-only columns so
        # plan tracking keeps working, and say so loudly. [2026-10-28] Per
        # migration group: only the group named in the error is dropped.
        dropped: set = set()
        last_exc = exc
        for _ in range(len(_DORE_OPTIONAL_COLUMN_GROUPS)):
            # First line only: the rest of a Postgres error quotes a slice of the SQL,
            # which names neighbouring columns and would drop groups that DO exist.
            head = str(last_exc).split("\n")[0]
            missing = [g for g in _DORE_OPTIONAL_COLUMN_GROUPS
                       if any(c in head for c in g) and not set(g) <= dropped]
            if not missing:
                break
            for g in missing:
                dropped.update(g)
                logger.warning("dore_options_plans is missing optional column(s) %s -- run "
                               "DORE_OPTIONS_PLANS_GAMMA_BLAST_MIGRATION_SQL / "
                               "DORE_OPTIONS_PLANS_GREEKS_MIGRATION_SQL / "
                               "DORE_OPTIONS_PLANS_EXPECTED_PRICE_MIGRATION_SQL / "
                               "DORE_OPTIONS_PLANS_SHADOW_MIGRATION_SQL / "
                               "DORE_OPTIONS_PLANS_LIVE_GREEKS_MIGRATION_SQL; retrying without them",
                               [c for c in g if c in str(last_exc)] or list(g))
            try:
                _write([{k: v for k, v in r.items() if k not in dropped} for r in clean])
                return True
            except Exception as exc2:
                last_exc = exc2
        if dropped:
            logger.error("upsert_dore_options_plans_batch retry failed: %s", last_exc)
        else:
            logger.error("upsert_dore_options_plans_batch failed: %s", exc)
        return False


def _dore_options_plan_from_row(row: dict) -> "object":
    from utils.dore_options_persistence import DoreOptionsPlan

    _entry_locked = row.get("entry_locked")
    return DoreOptionsPlan(
        plan_id             = row.get("plan_id", ""),
        symbol               = row.get("symbol", ""),
        direction            = row.get("direction", ""),
        strike               = float(row.get("strike", 0) or 0),
        expiry               = str(row.get("expiry", "") or ""),
        created_date         = str(row.get("created_date", "")),
        created_at           = str(row.get("created_at", "") or ""),
        # [2026-08-12, two-level lifecycle] entry_locked is nullable now
        # — None means "not yet entered" (TRACKED/WAITING_FOR_ENTRY/
        # ENTRY_READY/IN_ENTRY_ZONE), not 0.0. A legacy row written
        # before this migration always has a real (non-null) value here
        # since the old model locked it at mint time.
        entry_locked         = float(_entry_locked) if _entry_locked is not None else None,
        sl_locked            = row.get("sl_locked"),
        target1_locked       = row.get("target1_locked"),
        target2_locked       = row.get("target2_locked"),
        confidence_at_entry  = float(row.get("confidence_at_entry", 0) or 0),
        entry_underlying     = row.get("entry_underlying"),
        last_premium         = row.get("last_premium"),
        last_seen_at         = str(row.get("last_seen_at", "") or ""),
        # [MFE/MAE tracking] Absent on rows written before this
        # migration; reads back as None/"" for those, same additive-
        # only pattern as every other post-hoc column above.
        mfe_premium          = row.get("mfe_premium"),
        mfe_at               = str(row.get("mfe_at", "") or ""),
        mae_premium          = row.get("mae_premium"),
        mae_at               = str(row.get("mae_at", "") or ""),
        # [2026-08-12] A legacy row's status column literally says
        # 'OPEN' — DoreOptionsPlan.is_active()/is_open() both already
        # treat that value as equivalent to ACTIVE (see
        # DoreOptionsPlanStatus's docstring), so no rewrite is needed
        # here; the value is read through as-is.
        status               = row.get("status", "TRACKED") or "TRACKED",
        closed_at            = str(row.get("closed_at", "") or ""),
        closed_reason        = row.get("closed_reason", "") or "",
        closed_reason_code   = row.get("closed_reason_code", "") or "",
        entry_triggered_at   = str(row.get("entry_triggered_at", "") or ""),
        source               = row.get("source", "") or "",
        t1_hit_at            = str(row.get("t1_hit_at", "") or ""),
        # [Phase 3, §2/§4] CV4/SMC mint-time snapshot round-trip — see
        # DoreOptionsPlan's field comments. Absent on rows written before
        # this migration; reads back as None/"" for those, same as never
        # having been set (additive-only, no behavior change).
        cv4_leadership_at_mint         = row.get("cv4_leadership_at_mint"),
        cv4_conviction_at_mint         = row.get("cv4_conviction_at_mint"),
        cv4_entry_quality_at_mint      = row.get("cv4_entry_quality_at_mint"),
        cv4_composite_at_mint          = row.get("cv4_composite_at_mint"),
        cv4_signal_class_at_mint       = row.get("cv4_signal_class_at_mint", "") or "",
        cv4_smc_evidence_tier_at_mint  = row.get("cv4_smc_evidence_tier_at_mint"),
        cv4_smc_state_at_mint          = row.get("cv4_smc_state_at_mint", "") or "",
        cv4_smc_fvg_retest_at_mint     = row.get("cv4_smc_fvg_retest_at_mint", "") or "",
        # [Structural SMC trade geometry, 2026-08-16, DORE §6/§8/§9] —
        # see DoreOptionsPlan's field comments. Absent on rows written
        # before this migration; reads back as None/"" for those, same
        # additive-only, non-gating pattern as the cv4_*_at_mint block
        # above. structural_invalidation_level round-trips here exactly
        # like sl_locked/target1_locked/target2_locked above — it's what
        # lets a plan reloaded from a fresh Streamlit session (not just
        # the in-process one that minted it) still auto-close on a
        # distal breach.
        structural_entry_reference    = row.get("structural_entry_reference"),
        structural_invalidation_level = row.get("structural_invalidation_level"),
        structural_target_price       = row.get("structural_target_price"),
        structural_target_type        = row.get("structural_target_type", "") or "",
        structural_risk                = row.get("structural_risk"),
        structural_reward              = row.get("structural_reward"),
        structural_risk_reward         = row.get("structural_risk_reward"),
        # [IV + direction-source diagnostics, frozen at mint, 2026-09-10]
        # round-trip — see DoreOptionsPlan's field comments. Absent on
        # rows written before this migration; reads back as None/""/
        # False for those, same additive-only, non-gating pattern as
        # the cv4_*_at_mint block above.
        iv_skew_at_mint                = row.get("iv_skew_at_mint"),
        iv_skew_caution_at_mint        = row.get("iv_skew_caution_at_mint", "") or "",
        iv_rank_at_mint                = row.get("iv_rank_at_mint"),
        iv_percentile_at_mint          = row.get("iv_percentile_at_mint"),
        gamma_blast_level_at_mint      = row.get("gamma_blast_level_at_mint", "") or "",
        gamma_blast_score_at_mint      = row.get("gamma_blast_score_at_mint"),
        gamma_blast_risk_at_mint       = row.get("gamma_blast_risk_at_mint", "") or "",
        direction_source_at_mint       = row.get("direction_source_at_mint", "") or "",
        structural_data_source_at_mint = row.get("structural_data_source_at_mint", "") or "",
        futures_confirmation_used_at_mint      = bool(row.get("futures_confirmation_used_at_mint", False)),
        futures_directional_agreement_at_mint  = row.get("futures_directional_agreement_at_mint"),
        ce_iv_at_mint                   = row.get("ce_iv_at_mint"),
        pe_iv_at_mint                   = row.get("pe_iv_at_mint"),
        expected_move_source_at_mint    = row.get("expected_move_source_at_mint", "ATR") or "ATR",
        pcr_conflict_note_at_mint       = row.get("pcr_conflict_note_at_mint", "") or "",
        pcr_at_mint                     = row.get("pcr_at_mint"),
        zone_pcr_at_mint                = row.get("zone_pcr_at_mint"),
        expected_move_at_mint           = row.get("expected_move_at_mint"),
        expected_move_pct_at_mint       = row.get("expected_move_pct_at_mint"),
        greeks_theta_at_mint            = row.get("greeks_theta_at_mint"),
        greeks_gamma_at_mint            = row.get("greeks_gamma_at_mint"),
        greeks_fav_pct_at_mint          = row.get("greeks_fav_pct_at_mint"),
        greeks_method_at_mint           = row.get("greeks_method_at_mint", "") or "",
        greeks_reliable_at_mint         = row.get("greeks_reliable_at_mint"),
        greeks_theta_verified_at_mint   = row.get("greeks_theta_verified_at_mint"),
        expected_price_at_mint          = row.get("expected_price_at_mint"),
        mint_premium                    = row.get("mint_premium"),
        mint_sl                         = row.get("mint_sl"),
        mint_t1                         = row.get("mint_t1"),
        mint_t2                         = row.get("mint_t2"),
        pre_entry_hi                    = row.get("pre_entry_hi"),
        pre_entry_lo                    = row.get("pre_entry_lo"),
        shadow_sl_at                    = str(row.get("shadow_sl_at") or ""),
        shadow_t1_at                    = str(row.get("shadow_t1_at") or ""),
        shadow_t2_at                    = str(row.get("shadow_t2_at") or ""),
        greeks_delta_at_mint            = row.get("greeks_delta_at_mint"),
        greeks_vega_at_mint             = row.get("greeks_vega_at_mint"),
        greeks_iv_at_mint               = row.get("greeks_iv_at_mint"),
        greeks_be_sigma_at_mint         = row.get("greeks_be_sigma_at_mint"),
        greeks_t1_sigma_req_at_mint     = row.get("greeks_t1_sigma_req_at_mint"),
        delta_at_entry                  = row.get("delta_at_entry"),
        gamma_at_entry                  = row.get("gamma_at_entry"),
        theta_at_entry                  = row.get("theta_at_entry"),
        vega_at_entry                   = row.get("vega_at_entry"),
        iv_at_entry                     = row.get("iv_at_entry"),
        greeks_entry_at                 = str(row.get("greeks_entry_at") or ""),
        greeks_entry_check              = str(row.get("greeks_entry_check") or ""),
        live_delta                      = row.get("live_delta"),
        live_gamma                      = row.get("live_gamma"),
        live_theta                      = row.get("live_theta"),
        live_vega                       = row.get("live_vega"),
        live_iv                         = row.get("live_iv"),
        live_greeks_at                  = str(row.get("live_greeks_at") or ""),
    )


# [Egress fix, 2026-08-18] load_open_dore_options_plans() below is a
# SELECT * over ~113 columns (see _dore_options_plan_from_row) and was
# being called with zero caching from FOUR independent call sites with
# no awareness of each other:
#   - utils/dore_live_state.py       (Stage 2 scheduler, every 60s)
#   - utils/dore_options_scan.py     (Stage 1 scheduler, every cycle —
#                                      and only to read .symbol off each
#                                      plan, discarding the other ~112
#                                      fields immediately)
#   - pages/dashboard.py             (every dashboard render)
#   - pages/scanner.py               (every Active Plans tab render)
# Open plans don't change every tick (locking/closing a plan is a rare
# event relative to a 60s scan cadence), so a short TTL cache here
# collapses all four call sites onto one shared full-row fetch per TTL
# window instead of four independent ones. Plain dict + lock rather than
# st.cache_data: this module is imported from both the Streamlit process
# and the standalone scheduler thread (dore_live_state.py /
# dore_options_scan.py), and st.cache_data is only reliably safe from a
# real Streamlit runtime — see utils.snapshot_cache's module docstring
# for why the equivalent snapshot caching there deliberately avoids
# importing streamlit into anything the scheduler touches.
_OPEN_DORE_PLANS_TTL_S = 30
_open_dore_plans_cache_lock = threading.Lock()
_open_dore_plans_cache: dict = {"ts": 0.0, "plans": {}}


def _load_open_dore_options_plans_uncached() -> dict:
    if not db.is_available():
        return {}
    try:
        rows = db.fetch_all("SELECT * FROM dore_options_plans WHERE status != %s", ("CLOSED",))
        if not rows:
            return {}
        result = {}
        for row in rows:
            plan = _dore_options_plan_from_row(row)
            result[plan.contract_key] = plan
        return result
    except Exception as exc:
        logger.error("load_open_dore_options_plans failed: %s", exc)
        return {}


def invalidate_open_dore_plans_cache() -> None:
    """[2026-10-08] Drop the open-plans TTL caches so a plan closed from the
    UI (Active Plans -> Remove inactive) disappears on the very next render
    instead of lingering up to _OPEN_DORE_PLANS_TTL_S seconds."""
    with _open_dore_plans_cache_lock:
        _open_dore_plans_cache["ts"] = 0.0
        _open_dore_plans_cache["plans"] = {}
    try:
        with _open_dore_plan_symbols_cache_lock:
            _open_dore_plan_symbols_cache["ts"] = 0.0
            _open_dore_plan_symbols_cache["symbols"] = set()
    except NameError:
        pass


def load_open_dore_options_plans() -> dict:
    """Return every currently-open DORE Options plan — ANY non-CLOSED
    lifecycle stage (TRACKED / WAITING_FOR_ENTRY / ENTRY_READY /
    IN_ENTRY_ZONE / ACTIVE, plus the legacy OPEN value) — as
    {contract_key: DoreOptionsPlan}.

    [2026-08-12, two-level lifecycle refactor] Was `WHERE status = 'OPEN'`
    under the old single-step model, where OPEN was the only non-CLOSED
    value that ever existed. Now there are several non-CLOSED statuses,
    so this selects everything EXCEPT CLOSED instead of matching one
    literal value — this is what lets a merely-TRACKED candidate survive
    a temporary scan disappearance exactly like an ACTIVE plan already
    did (see utils.dore_options_persistence's PERSISTENCE REQUIREMENTS).

    [2026-08-18] TTL-cached at _OPEN_DORE_PLANS_TTL_S — see the block
    comment above _OPEN_DORE_PLANS_TTL_S for why. Callers that only need
    symbols, not full plan objects, should use
    load_open_dore_options_plan_symbols() instead — see that function's
    docstring.
    """
    now = time.monotonic()
    with _open_dore_plans_cache_lock:
        if now - _open_dore_plans_cache["ts"] < _OPEN_DORE_PLANS_TTL_S:
            return _open_dore_plans_cache["plans"]

    plans = _load_open_dore_options_plans_uncached()

    with _open_dore_plans_cache_lock:
        _open_dore_plans_cache["ts"] = now
        _open_dore_plans_cache["plans"] = plans
    return plans


# [Egress fix, 2026-08-18] Narrow companion to load_open_dore_options_plans()
# for callers that only need symbols (e.g. dore_options_scan.py's shortlist
# exemption at its "open_plan_symbols" call site), kept on its own TTL/lock
# so a caller that only wants symbols never pays for the full ~113-column
# fetch+parse just to read .symbol off each plan.
_OPEN_DORE_PLAN_SYMBOLS_TTL_S = 30
_open_dore_plan_symbols_cache_lock = threading.Lock()
_open_dore_plan_symbols_cache: dict = {"ts": 0.0, "symbols": set()}


def load_open_dore_options_plan_symbols() -> set:
    """Return the set of symbols with any currently-open (non-CLOSED)
    DORE Options plan — SELECT symbol only, instead of the ~113 columns
    load_open_dore_options_plans() pulls to build full DoreOptionsPlan
    objects. Use this instead of
    `{p.symbol for p in load_open_dore_options_plans().values()}` whenever
    the full plan objects aren't otherwise needed — that pattern was
    pulling the entire row width over the wire for a value it immediately
    discarded.
    """
    now = time.monotonic()
    with _open_dore_plan_symbols_cache_lock:
        if now - _open_dore_plan_symbols_cache["ts"] < _OPEN_DORE_PLAN_SYMBOLS_TTL_S:
            return _open_dore_plan_symbols_cache["symbols"]

    if not db.is_available():
        symbols: set = set()
    else:
        try:
            rows = db.fetch_all(
                "SELECT symbol FROM dore_options_plans WHERE status != %s", ("CLOSED",)
            )
            symbols = {r["symbol"] for r in (rows or []) if r.get("symbol")}
        except Exception as exc:
            logger.error("load_open_dore_options_plan_symbols failed: %s", exc)
            symbols = set()

    with _open_dore_plan_symbols_cache_lock:
        _open_dore_plan_symbols_cache["ts"] = now
        _open_dore_plan_symbols_cache["symbols"] = symbols
    return symbols


# [2026-12-01, SG request: "recently closed should be the ones which closes with T1, T2, SL or
# 2 days timeout"] The exits an ENTERED plan has left. STOP_LOSS / TARGET_2 are the stop and T2;
# TIMEOUT (2 sessions) and EXPIRY (the contract's own expiry) are the time exits; a plan that had
# reached T1 (t1_hit_at set) belongs here whatever closed it -- the same "Closed · T1" rule as
# closed_plan_display_status(). Older thesis / structural / replaced-by-stronger closes that never
# reached T1 are not in this list. Everything stays in the table; only this view is narrowed.
_DORE_CLOSED_EXIT_SQL = (
    "(closed_reason_code IN ('STOP_LOSS', 'TARGET_2', 'TIMEOUT', 'EXPIRY')"
    " OR COALESCE(t1_hit_at::text, '') <> '')"
)


def load_recently_closed_dore_options_plans(limit: int = 15, entered_only: bool = True,
                                            exits_only: bool = False) -> pd.DataFrame:
    """[Sprint 1 — Portfolio Admission UI] Most recently CLOSED DORE
    Options plans, newest first.

    [2026-10-08, SG request] entered_only (default True): only plans that
    actually traded — entry_triggered_at set, or closed by a Stop-loss /
    Target 2 (both only possible once ACTIVE, which also covers older rows
    written before entry_triggered_at existed). Plans that never entered
    ("Stale — never entered", "Expired before entry", superseded/retired
    while still pre-entry) are excluded. Previously ONE stale sweep closed
    13 never-entered plans in the same minute and, with ORDER BY closed_at
    DESC LIMIT 15, pushed every real SL / T2 closure out of the table.
    entered_only=False restores the old all-closures behavior.

    [2026-12-01] exits_only=True further narrows the entered plans to those that closed on an exit
    in _DORE_CLOSED_EXIT_SQL (T1 / T2 / SL / timeout). Off by default so other callers are unchanged;
    the Active Plans tab passes True."""
    if not db.is_available():
        return pd.DataFrame()
    try:
        where = "status = %s"
        if entered_only:
            where += (" AND (entry_triggered_at IS NOT NULL"
                      " OR closed_reason_code IN ('STOP_LOSS', 'TARGET_2'))"
                      " AND COALESCE(closed_reason_code, '') <> 'STALE_NO_ENTRY'")
        if exits_only:
            where += " AND entry_locked IS NOT NULL AND " + _DORE_CLOSED_EXIT_SQL
        rows = db.fetch_all(
            f"SELECT * FROM dore_options_plans WHERE {where} "
            "ORDER BY closed_at DESC LIMIT %s",
            ("CLOSED", limit),
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_recently_closed_dore_options_plans failed: %s", exc)
        return pd.DataFrame()


def load_recently_closed_never_entered_dore_options_plans(limit: int = 30) -> pd.DataFrame:
    """[2026-11-10, SG report: a NIFTY recommendation vanished] CLOSED plans that never
    entered -- exactly the complement of load_recently_closed_dore_options_plans(entered_only=True),
    so every closed plan appears in one of the two tables. These ("Stale -- never entered",
    "Expired before entry", superseded/retired while pre-entry) were deliberately kept out of the
    entered table (2026-10-08: one stale sweep closed 13 plans in a minute and pushed every
    real SL / T2 out), which left a recommendation that never triggered visible NOWHERE once it
    closed. Shown in its own list so it cannot crowd out the traded plans."""
    if not db.is_available():
        return pd.DataFrame()
    try:
        rows = db.fetch_all(
            "SELECT * FROM dore_options_plans WHERE status = %s AND NOT ("
            "(entry_triggered_at IS NOT NULL OR closed_reason_code IN ('STOP_LOSS', 'TARGET_2'))"
            " AND COALESCE(closed_reason_code, '') <> 'STALE_NO_ENTRY') "
            "ORDER BY closed_at DESC LIMIT %s",
            ("CLOSED", limit),
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_recently_closed_never_entered_dore_options_plans failed: %s", exc)
        return pd.DataFrame()


def load_all_dore_options_plans(limit: int = 500) -> pd.DataFrame:
    """All DORE Options locked entries (any status), for history/audit views."""
    if not db.is_available():
        return pd.DataFrame()
    try:
        rows = db.fetch_all(
            "SELECT * FROM dore_options_plans ORDER BY created_date DESC LIMIT %s", (limit,)
        )
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)
    except Exception as exc:
        logger.error("load_all_dore_options_plans failed: %s", exc)
        return pd.DataFrame()


# [2026-11-17, SG request] Was 5 days. With only the last ~week of closed plans on hand,
# nothing could be learned about WHY plans stop out (the 2026-11-17 review had 46 entered
# plans and no history before Nov 10; the durable outcome table keeps only the outcome, no
# features). 90 days keeps every closed plan's at-mint and at-entry columns for analysis.
# Safe to lengthen: plan_id embeds the creation date, so an old closed row can never collide
# with a newer plan on the same contract, and the UI loaders are LIMITed by closed_at DESC.
DORE_CLOSED_PLAN_RETENTION_DAYS = 90


def prune_closed_dore_options_plans(keep_days: int = DORE_CLOSED_PLAN_RETENTION_DAYS) -> Optional[int]:
    """[2026-09-23, SG request] Deletes dore_options_plans rows that are
    CLOSED and whose closed_at is older than `keep_days` (default
    DORE_CLOSED_PLAN_RETENTION_DAYS = 90; it was 5 until 2026-11-17). Every CLOSED
    row gets closed_at set at the moment it closes (see
    utils.dore_options_persistence's close branches), so this is a
    straight age-off — same shape as prune_iv_history()/prune_oi_and_
    premium_history() above, just gated on status='CLOSED' as well as
    the date cutoff so OPEN/ACTIVE/pre-active rows are never touched
    regardless of how old created_date is. Non-CLOSED rows age out (or
    not) via their own lifecycle in utils.dore_options_persistence —
    this function only ever deletes terminal rows.
    load_recently_closed_dore_options_plans()/load_all_dore_options_
    plans() and any outcome-tracking table that already snapshotted a
    closed plan (see _record_dore_final_outcome()) are unaffected —
    this only prunes the live dore_options_plans row itself."""
    if not db.is_available():
        return None
    try:
        from datetime import timezone as _tz, timedelta as _td
        cutoff = (datetime.now(_tz.utc) - _td(days=keep_days)).isoformat()
        n = db.execute(
            "DELETE FROM dore_options_plans WHERE status = %s AND closed_at < %s",
            ("CLOSED", cutoff),
        )
        if n:
            logger.info("prune_closed_dore_options_plans: deleted %s row(s) closed before %s", n, cutoff)
        return n
    except Exception:
        logger.exception("prune_closed_dore_options_plans failed (non-fatal)")
        return None


def load_watchlist_enriched(lc_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Return the watchlist joined with the latest lifecycle state for each symbol.
    """
    wl = load_watchlist()
    if not wl:
        return pd.DataFrame()

    wl_df = pd.DataFrame(wl)
    if lc_df is None:
        lc_df = load_lifecycle_latest()

    if lc_df.empty:
        return wl_df

    lc_cols = [c for c in [
        "symbol", "stage", "leadership", "conviction",
        "entry_quality", "trend_quality", "score", "scan_date",
    ] if c in lc_df.columns]

    merged = wl_df.merge(lc_df[lc_cols], on="symbol", how="left")
    return merged


# ─── PORTFOLIO POSITIONS ──────────────────────────────────────────────────────

def add_to_portfolio(position: dict) -> tuple[bool, str]:
    """
    Insert a new held position ("Bought" action).
    Returns (success, message).
    """
    if not db.is_available():
        msg = "Neon not configured (NEON_DATABASE_URL missing from secrets)."
        logger.warning("add_to_portfolio: %s", msg)
        return False, msg

    def _safe(v):
        if v is None:
            return None
        if hasattr(v, "item"):   # numpy scalar -> python scalar
            return v.item()
        return v

    try:
        row = {
            "symbol":              str(position.get("symbol", "")).upper().strip(),
            "entry_price":         _safe(position.get("entry_price", 0.0)),
            "entry_date":          position.get("entry_date"),
            "qty":                 _safe(position.get("qty", 0)),
            "locked_leadership":   _safe(position.get("locked_leadership", 0.0)),
            "locked_conviction":   _safe(position.get("locked_conviction", 0.0)),
            "entry_rs_rank":       _safe(position.get("entry_rs_rank")),
            "initial_stop":        _safe(position.get("initial_stop")),
            "source_category":     position.get("source_category", ""),
            "notes":               position.get("notes", ""),
            "status":              "OPEN",
            "created_at":          datetime.now(timezone.utc).isoformat(),
        }
        db.insert_rows("portfolio_positions", [row])
        return True, ""
    except Exception as exc:
        logger.error("add_to_portfolio failed: %s", exc)
        return False, str(exc)


def load_portfolio(status: str = "OPEN") -> pd.DataFrame:
    """Load portfolio positions, default OPEN (i.e. currently held)."""
    if not db.is_available():
        return pd.DataFrame()
    if status == "OPEN":
        # Rescale positions for any split/bonus since entry BEFORE anyone reads
        # them (once per day per process; never raises). See utils/corporate_actions.
        try:
            from utils.corporate_actions import sync_portfolio_corporate_actions
            sync_portfolio_corporate_actions()
        except Exception:
            logger.exception("load_portfolio: corporate-action sync failed (non-fatal)")
    try:
        if status:
            rows = db.fetch_all(
                "SELECT * FROM portfolio_positions WHERE status = %s ORDER BY created_at DESC",
                (status,),
            )
        else:
            rows = db.fetch_all("SELECT * FROM portfolio_positions ORDER BY created_at DESC")
        return pd.DataFrame(rows or [])
    except Exception as exc:
        logger.error("load_portfolio failed: %s", exc)
        return pd.DataFrame()


def _pyscalar(v):
    """Unwrap a numpy scalar (int64/float64/bool_ from a pandas DataFrame
    .iloc[]/.loc[] lookup) to its native Python type — psycopg2 doesn't
    adapt numpy types directly. Passes through anything else unchanged."""
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            return v
    return v


def update_portfolio_position(position_id, updates: dict) -> bool:
    """Patch fields on an existing position (e.g. after a Reduce)."""
    if not db.is_available() or not updates:
        return False
    try:
        position_id = _pyscalar(position_id)
        set_clause = ", ".join(f"{k} = %s" for k in updates)
        params = [_pyscalar(v) for v in updates.values()] + [position_id]
        n = db.execute(f"UPDATE portfolio_positions SET {set_clause} WHERE id = %s", params)
        return n > 0
    except Exception as exc:
        logger.error("update_portfolio_position failed: %s", exc)
        return False


def close_portfolio_position(position_id, reason: str = "Manual exit") -> bool:
    """Mark a position CLOSED (full Exit)."""
    return update_portfolio_position(position_id, {
        "status":       "CLOSED",
        "closed_at":    datetime.now(timezone.utc).isoformat(),
        "close_reason": reason,
    })


def reduce_portfolio_position(position_id, new_qty: float, reason: str = "Partial exit") -> bool:
    """Trim quantity on a Reduce action; stays OPEN unless new_qty <= 0."""
    updates = {
        "qty":              new_qty,
        "last_reduced_at":  datetime.now(timezone.utc).isoformat(),
        "reduce_reason":    reason,
    }
    if new_qty <= 0:
        updates["status"] = "CLOSED"
        updates["closed_at"] = datetime.now(timezone.utc).isoformat()
        updates["close_reason"] = reason
    return update_portfolio_position(position_id, updates)


def increase_portfolio_position(position_id, current_qty: float, current_entry_price: float,
                                 add_qty: float, add_price: float,
                                 reason: str = "Added to position") -> bool:
    """Average up/down an existing OPEN position."""
    if add_qty <= 0 or add_price <= 0:
        return False
    new_qty = round(current_qty + add_qty, 4)
    new_entry_price = round(
        ((current_qty * current_entry_price) + (add_qty * add_price)) / new_qty, 4
    ) if new_qty > 0 else current_entry_price
    return update_portfolio_position(position_id, {
        "qty":             new_qty,
        "entry_price":     new_entry_price,
        "last_added_at":   datetime.now(timezone.utc).isoformat(),
        "add_reason":      reason,
    })


def delete_portfolio_position(position_id) -> bool:
    """Permanently remove a position row (hard delete)."""
    if not db.is_available():
        return False
    try:
        n = db.execute("DELETE FROM portfolio_positions WHERE id = %s", (_pyscalar(position_id),))
        return n > 0
    except Exception as exc:
        logger.error("delete_portfolio_position failed: %s", exc)
        return False


# ─── DORE OI / PREMIUM BASELINE (RAM-cache persistence) ───────────────────────

def save_oi_baseline_snapshot(rows: list[dict]) -> bool:
    """
    Batch-upsert today's OI baseline rows into dore_oi_baseline.
    """
    if not rows:
        return True
    if not db.is_available():
        return False
    try:
        db.upsert_rows("dore_oi_baseline", rows, conflict_cols=["key"])
        return True
    except Exception as exc:
        logger.error("save_oi_baseline_snapshot failed: %s", exc)
        return False


def prune_oi_and_premium_history(keep_days: int = 2) -> dict:
    """
    Deletes rows older than `keep_days` calendar days (by snapshot_date)
    from dore_oi_baseline and dore_premium_history.
    """
    if not db.is_available():
        return {"dore_oi_baseline": None, "dore_premium_history": None}

    from datetime import timezone as _tz, timedelta as _td
    cutoff = (datetime.now(_tz.utc) - _td(days=keep_days)).date().isoformat()

    results = {}
    for table in ("dore_oi_baseline", "dore_premium_history"):
        try:
            n = db.execute(f"DELETE FROM {table} WHERE snapshot_date < %s", (cutoff,))
            if n:
                logger.info("prune_oi_and_premium_history(%s): deleted %s row(s) older than %s",
                            table, n, cutoff)
            results[table] = n
        except Exception:
            logger.exception("prune_oi_and_premium_history(%s) failed (non-fatal)", table)
            results[table] = None
    return results


def load_oi_baseline_snapshots() -> list[dict]:
    """Returns today's persisted OI-baseline rows as a list of dicts."""
    if not db.is_available():
        return []
    try:
        today = date.today().isoformat()
        return db.fetch_all(
            """SELECT key, snapshot_date, baseline_ce_oi, baseline_pe_oi
               FROM dore_oi_baseline WHERE snapshot_date = %s""",
            (today,),
        )
    except Exception as exc:
        logger.warning("load_oi_baseline_snapshots failed (non-fatal — starts cold): %s", exc)
        return []


def save_premium_history_snapshot(rows: list[dict]) -> bool:
    """
    Batch-upsert the last-4-polls premium history into dore_premium_history.
    """
    if not rows:
        return True
    if not db.is_available():
        return False
    try:
        db.upsert_rows("dore_premium_history", rows, conflict_cols=["key"])
        return True
    except Exception as exc:
        logger.error("save_premium_history_snapshot failed: %s", exc)
        return False


def load_premium_history_snapshots() -> list[dict]:
    """Returns today's persisted premium-history rows as a list of dicts."""
    if not db.is_available():
        return []
    try:
        today = date.today().isoformat()
        return db.fetch_all(
            """SELECT key, snapshot_date, ce_h0, ce_h1, ce_h2, ce_h3, pe_h0, pe_h1, pe_h2, pe_h3
               FROM dore_premium_history WHERE snapshot_date = %s""",
            (today,),
        )
    except Exception as exc:
        logger.warning("load_premium_history_snapshots failed (non-fatal — starts cold): %s", exc)
        return []


# ─── DORE IV SKEW INTRADAY LOG (Phase 1 backtest feed) ────────────────────────

def save_iv_skew_intraday_log(rows: list[dict]) -> bool:
    """Append-only batch-insert of this cycle's intraday skew readings
    into dore_iv_skew_log — see utils.iv_intraday_store.flush_to_
    supabase()'s docstring for the call site/cadence. Plain INSERT,
    never upsert: every reading is its own row (a symbol legitimately
    gets many readings per day), so there's no natural conflict key
    the way dore_iv_history's (symbol, trade_date) has."""
    if not rows:
        return True
    if not db.is_available():
        return False
    try:
        db.insert_rows("dore_iv_skew_log", rows)
        return True
    except Exception as exc:
        logger.error("save_iv_skew_intraday_log failed: %s", exc)
        return False


def load_latest_iv_skew_for_symbols(symbols: list[str]) -> dict:
    """[2026-09-16, SG request: live-since-mint IV delta on the Active
    Plans tab] Returns {symbol: {"ce_iv":.., "pe_iv":.., "ts":..}} —
    the single most recent dore_iv_skew_log row per symbol, for
    exactly the symbols passed in.

    This is NOT a new live fetch — it reads the log DORE's normal scan
    cadence already writes to on every cycle (record_and_diff_skew(),
    wired into compute_dore_trade_plan()), so an open plan's IV-since-
    mint delta comes for free as long as its symbol is still being
    shortlisted by the ordinary scan. A symbol that dropped off the
    shortlist after entry simply won't have a recent row here — the
    caller falls back to showing no delta, same "don't fabricate a
    live figure we don't actually have" rule as last_premium's own
    "last known, not live" convention (see active_plan_rows'
    docstring). Empty symbols list or no DB connection -> {}.
    """
    if not symbols or not db.is_available():
        return {}
    try:
        rows = db.fetch_all(
            """SELECT DISTINCT ON (symbol) symbol, ts, ce_iv, pe_iv
               FROM dore_iv_skew_log
               WHERE symbol = ANY(%s)
               ORDER BY symbol, ts DESC""",
            (list(symbols),),
        )
        return {r["symbol"]: {"ce_iv": r["ce_iv"], "pe_iv": r["pe_iv"], "ts": r["ts"]} for r in rows}
    except Exception as exc:
        logger.warning("load_latest_iv_skew_for_symbols failed: %s", exc)
        return {}


def load_iv_skew_intraday_log(symbol: Optional[str] = None,
                               start_date: Optional[str] = None,
                               end_date: Optional[str] = None,
                               limit: int = 20000) -> list[dict]:
    """Query the intraday skew log — the feed Phase 2's correlation
    study reads from. `start_date`/`end_date` are inclusive ISO date
    strings matching the `trade_date` column; `symbol` filters to one
    underlying when given, otherwise every symbol DORE has logged.
    Returns oldest-first so a caller can walk the series
    chronologically. `limit` guards against an unbounded pull
    accidentally hammering Neon/Supabase — raise it explicitly for a
    genuinely large backtest window."""
    if not db.is_available():
        return []
    try:
        clauses, params = [], []
        if symbol:
            clauses.append("symbol = %s")
            params.append(symbol)
        if start_date:
            clauses.append("trade_date >= %s")
            params.append(start_date)
        if end_date:
            clauses.append("trade_date <= %s")
            params.append(end_date)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        return db.fetch_all(
            f"""SELECT symbol, ts, trade_date, ce_iv, pe_iv, skew,
                       skew_delta_since_open, skew_delta_last_n_cycles, skew_trend_vs_open,
                       atr_move, iv_move, expected_move_source
                FROM dore_iv_skew_log {where}
                ORDER BY ts ASC LIMIT %s""",
            tuple(params),
        )
    except Exception as exc:
        logger.warning("load_iv_skew_intraday_log failed: %s", exc)
        return []


def prune_iv_skew_intraday_log(keep_days: int = 120) -> Optional[int]:
    """Deletes dore_iv_skew_log rows older than `keep_days` calendar
    days (by trade_date). 120, not dore_iv_history's 400 — this table
    writes roughly once per shortlisted symbol per ~5-minute options-
    scan cycle rather than once a day per symbol, so it grows far
    faster and a leading-indicator backtest doesn't need a full year
    retained to be useful. Not wired into any scheduled prune job yet
    — call manually (or from Settings, same as the other prune_*
    helpers here) once this table's actual growth rate has been
    observed in production."""
    if not db.is_available():
        return None
    try:
        from datetime import timezone as _tz, timedelta as _td
        cutoff = (datetime.now(_tz.utc) - _td(days=keep_days)).date().isoformat()
        n = db.execute("DELETE FROM dore_iv_skew_log WHERE trade_date < %s", (cutoff,))
        if n:
            logger.info("prune_iv_skew_intraday_log: deleted %s row(s) older than %s", n, cutoff)
        return n
    except Exception:
        logger.exception("prune_iv_skew_intraday_log failed (non-fatal)")
        return None


# ─── DORE IV HISTORY (daily ATM CE/PE IV, for iv_rank/iv_percentile) ──────────

def save_iv_history_snapshot(rows: list[dict]) -> bool:
    """Batch-upsert today's ATM CE/PE IV rows into dore_iv_history —
    one row per (symbol, trade_date); a second call the same day
    overwrites with the latest reading rather than inserting a
    duplicate (same "last observation of the day wins" convention
    utils.iv_history_store documents)."""
    if not rows:
        return True
    if not db.is_available():
        return False
    try:
        db.upsert_rows("dore_iv_history", rows, conflict_cols=["symbol", "trade_date"])
        return True
    except Exception as exc:
        logger.error("save_iv_history_snapshot failed: %s", exc)
        return False


def load_iv_history(symbol: str, lookback_days: int = 252) -> list[dict]:
    """Trailing daily ATM IV history for one symbol, oldest first,
    EXCLUDING today (utils.iv_history_store.get_iv_rank_percentile()
    is called with today's own freshly-fetched reading — it should
    never rank/percentile today's value against a row that includes
    itself). `lookback_days` is a calendar-day window (matches how
    other retention here is expressed, e.g. prune_iv_history below),
    not a strict trading-day count — a stock with 252 calendar days of
    history has somewhat fewer than 252 trading-day observations, which
    is fine for a rank/percentile read."""
    if not db.is_available():
        return []
    try:
        from datetime import timedelta as _td
        from utils.nse_calendar import ist_today
        today = ist_today()   # IST, to match the date the writer files rows under
        cutoff = (today - _td(days=lookback_days)).isoformat()
        return db.fetch_all(
            """SELECT trade_date, atm_iv, ce_iv, pe_iv FROM dore_iv_history
               WHERE symbol = %s AND trade_date >= %s AND trade_date < %s
               ORDER BY trade_date ASC""",
            (symbol, cutoff, today.isoformat()),
        )
    except Exception as exc:
        logger.warning("load_iv_history(%s) failed (non-fatal — no rank/percentile this call): %s", symbol, exc)
        return []


def prune_iv_history(keep_days: int = 400) -> Optional[int]:
    """Deletes dore_iv_history rows older than `keep_days` calendar
    days. 400, not 252 — a little slack past the ~1y rank/percentile
    window so a symbol sitting right at the edge doesn't flicker
    between having and not having a full year of history from one
    day's retention run to the next."""
    if not db.is_available():
        return None
    try:
        from datetime import timezone as _tz, timedelta as _td
        cutoff = (datetime.now(_tz.utc) - _td(days=keep_days)).date().isoformat()
        n = db.execute("DELETE FROM dore_iv_history WHERE trade_date < %s", (cutoff,))
        if n:
            logger.info("prune_iv_history: deleted %s row(s) older than %s", n, cutoff)
        return n
    except Exception:
        logger.exception("prune_iv_history failed (non-fatal)")
        return None


# ─── ROTATE FLAGS ─────────────────────────────────────────────────────────────

def upsert_rotate_flags(flags: list[dict]) -> dict[str, str]:
    """
    Persist ROTATE flags so the "since" date is stamped once and only
    resets when the rotate target itself changes.
    """
    if not db.is_available() or not flags:
        return {}

    symbols = [str(f.get("symbol", "")).upper().strip() for f in flags if f.get("symbol")]
    symbols = [s for s in symbols if s]
    if not symbols:
        return {}

    try:
        existing_rows = db.fetch_all(
            "SELECT symbol, rotate_target, since FROM rotate_flags WHERE symbol = ANY(%s)",
            (symbols,),
        )
        existing = {row["symbol"]: row for row in existing_rows}
    except Exception as exc:
        logger.warning("upsert_rotate_flags read failed (non-fatal): %s", exc)
        existing = {}

    today = datetime.now(timezone.utc).date().isoformat()
    rows: list[dict] = []
    result: dict[str, str] = {}

    for f in flags:
        sym = str(f.get("symbol", "")).upper().strip()
        if not sym:
            continue
        target = str(f.get("rotate_target", "")).upper().strip()
        prev = existing.get(sym)

        if prev and prev.get("rotate_target") == target and prev.get("since"):
            since = str(prev["since"])
        else:
            since = today

        rows.append({"symbol": sym, "rotate_target": target, "since": since})
        result[sym] = since

    if not rows:
        return {}

    try:
        db.upsert_rows("rotate_flags", rows, conflict_cols=["symbol"])
    except Exception as exc:
        logger.error("upsert_rotate_flags upsert failed: %s", exc)

    return result


def load_rotate_flags() -> dict[str, dict]:
    """
    Return every persisted rotate flag as {SYMBOL: {"rotate_target": ..,
    "since": ..}}.
    """
    if not db.is_available():
        return {}
    try:
        rows = db.fetch_all("SELECT symbol, rotate_target, since FROM rotate_flags")
        return {row["symbol"]: row for row in rows}
    except Exception as exc:
        logger.warning("load_rotate_flags failed (non-fatal): %s", exc)
        return {}


def clear_rotate_flags(symbols: list[str]) -> bool:
    """Remove rotate-flag rows for symbols that are no longer ROTATE."""
    syms = [str(s).upper().strip() for s in symbols if str(s).strip()]
    if not db.is_available() or not syms:
        return False
    try:
        db.execute("DELETE FROM rotate_flags WHERE symbol = ANY(%s)", (syms,))
        return True
    except Exception as exc:
        logger.error("clear_rotate_flags failed: %s", exc)
        return False


# ─── SCHEMA SQL ───────────────────────────────────────────────────────────────
# UNCHANGED from the Supabase version — plain Postgres DDL, runs as-is
# against Neon. Run once: `psql "$NEON_DATABASE_URL" -f <this block>` or
# paste into Neon's SQL Editor.

SCHEMA_SQL = """
-- Run this ONCE against Neon (psql or the Neon SQL Editor)

-- 1. Scan snapshots
CREATE TABLE IF NOT EXISTS scan_snapshots (
    id         bigserial PRIMARY KEY,
    run_at     timestamptz NOT NULL DEFAULT now(),
    label      text        NOT NULL DEFAULT '',
    symbol     text        NOT NULL,
    score      integer     NOT NULL DEFAULT 0,
    action     text,
    cci        integer,
    cci_state  text,
    cci_sig    text,
    qual       text,
    pct_chg    numeric(8,2),
    entry      integer,
    sl         integer,
    t1         integer,
    t2         integer,
    t3         integer
);
CREATE INDEX IF NOT EXISTS idx_scan_snapshots_run_at ON scan_snapshots(run_at DESC);

-- 1b. Daily scan archive
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'scan_full_snapshots')
       AND NOT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'scan_daily_archive')
    THEN
        ALTER TABLE scan_full_snapshots RENAME TO scan_daily_archive;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS scan_daily_archive (
    id            bigserial PRIMARY KEY,
    run_at        timestamptz NOT NULL DEFAULT now(),
    trading_date  date        NOT NULL DEFAULT CURRENT_DATE,
    row_count     integer     NOT NULL DEFAULT 0,
    metadata      jsonb       NOT NULL DEFAULT '{}'::jsonb,
    data          jsonb       NOT NULL
);
ALTER TABLE scan_daily_archive ADD COLUMN IF NOT EXISTS trading_date date;
UPDATE scan_daily_archive SET trading_date = run_at::date WHERE trading_date IS NULL;
ALTER TABLE scan_daily_archive ALTER COLUMN trading_date SET NOT NULL;
ALTER TABLE scan_daily_archive ALTER COLUMN trading_date SET DEFAULT CURRENT_DATE;
ALTER TABLE scan_daily_archive ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}'::jsonb;

CREATE UNIQUE INDEX IF NOT EXISTS scan_daily_archive_trading_date_unique ON scan_daily_archive(trading_date);
CREATE INDEX IF NOT EXISTS idx_scan_daily_archive_run_at ON scan_daily_archive(run_at DESC);

-- 1c. Sector snapshots
CREATE TABLE IF NOT EXISTS sector_snapshots (
    id                bigserial PRIMARY KEY,
    sector            text        NOT NULL,
    scan_date         date        NOT NULL,
    avg_chg           numeric,
    avg_leadership    numeric,
    opp_score         numeric,
    elite_count       integer     NOT NULL DEFAULT 0,
    execute_count     integer     NOT NULL DEFAULT 0,
    watch_count       integer     NOT NULL DEFAULT 0,
    actionable_count  integer     NOT NULL DEFAULT 0,
    stock_count       integer     NOT NULL DEFAULT 0,
    net_inflow_cr     numeric,
    created_at        timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS sector_snapshots_sector_date_unique ON sector_snapshots(sector, scan_date);
CREATE INDEX IF NOT EXISTS idx_sector_snapshots_scan_date ON sector_snapshots(scan_date DESC);

-- 2. Backtest results
CREATE TABLE IF NOT EXISTS backtest_results (
    id           bigserial PRIMARY KEY,
    run_at       timestamptz NOT NULL DEFAULT now(),
    run_label    text        NOT NULL DEFAULT '',
    symbol       text        NOT NULL,
    entry_date   date,
    exit_date    date,
    entry_price  numeric(12,2),
    exit_price   numeric(12,2),
    sl           numeric(12,2),
    t1           numeric(12,2),
    t2           numeric(12,2),
    pnl_r        numeric(8,4),
    result       text
);
CREATE INDEX IF NOT EXISTS idx_backtest_results_run_at ON backtest_results(run_at DESC);

-- 3. Watchlist
CREATE TABLE IF NOT EXISTS watchlist (
    symbol    text PRIMARY KEY,
    notes     text        NOT NULL DEFAULT '',
    added_at  timestamptz NOT NULL DEFAULT now()
);

-- 4. Signal first seen
CREATE TABLE IF NOT EXISTS signal_first_seen (
    symbol      text PRIMARY KEY,
    first_seen  date        NOT NULL,
    category    text        NOT NULL DEFAULT ''
);

-- 5. Lifecycle states
CREATE TABLE IF NOT EXISTS lifecycle_states (
    id            bigserial PRIMARY KEY,
    symbol        text        NOT NULL,
    scan_date     date        NOT NULL,
    stage         text        NOT NULL DEFAULT 'FORMING',
    category      text        NOT NULL DEFAULT '',
    leadership    integer     NOT NULL DEFAULT 0,
    conviction    integer     NOT NULL DEFAULT 0,
    entry_quality integer     NOT NULL DEFAULT 0,
    extension     integer     NOT NULL DEFAULT 0,
    trend_quality integer     NOT NULL DEFAULT 0,
    score         integer     NOT NULL DEFAULT 0,
    action        text,
    cci           integer,
    cci_state     text,
    rs_composite  numeric(8,4),
    adx           numeric(8,4),
    bars_band     text,
    bars_since    integer,
    move_since    numeric(8,4),
    UNIQUE (symbol, scan_date)
);
CREATE INDEX IF NOT EXISTS idx_lifecycle_states_symbol    ON lifecycle_states(symbol);
CREATE INDEX IF NOT EXISTS idx_lifecycle_states_scan_date ON lifecycle_states(scan_date DESC);

-- 6. Lifecycle transitions
CREATE TABLE IF NOT EXISTS lifecycle_transitions (
    id          bigserial PRIMARY KEY,
    symbol      text        NOT NULL,
    from_stage  text        NOT NULL,
    to_stage    text        NOT NULL,
    from_date   date,
    to_date     date        NOT NULL,
    direction   text        NOT NULL DEFAULT 'FORWARD'
);
CREATE INDEX IF NOT EXISTS idx_lifecycle_transitions_symbol  ON lifecycle_transitions(symbol);
CREATE INDEX IF NOT EXISTS idx_lifecycle_transitions_to_date ON lifecycle_transitions(to_date DESC);
"""

SCHEMA_SQL += """
-- 7. Setup Plans — frozen trade levels
CREATE TABLE IF NOT EXISTS setup_plans (
    setup_id               text        PRIMARY KEY,
    symbol                 text        NOT NULL,
    first_seen_date        date        NOT NULL,
    first_actionable_date  date        NOT NULL,

    entry_locked            numeric(12,2) NOT NULL DEFAULT 0,
    sl_locked                numeric(12,2) NOT NULL DEFAULT 0,
    t1_locked                numeric(12,2) NOT NULL DEFAULT 0,
    t2_locked                numeric(12,2) NOT NULL DEFAULT 0,
    t3_locked                numeric(12,2) NOT NULL DEFAULT 0,

    locked_recommendation   text        NOT NULL DEFAULT '',
    locked_category          text        NOT NULL DEFAULT '',
    locked_rr                numeric(8,4) NOT NULL DEFAULT 0,
    locked_leadership        integer     NOT NULL DEFAULT 0,
    locked_conviction        integer     NOT NULL DEFAULT 0,
    locked_entry_quality     integer     NOT NULL DEFAULT 0,
    locked_extension         integer     NOT NULL DEFAULT 0,

    status                   text        NOT NULL DEFAULT 'WAITING',
    status_reason            text        NOT NULL DEFAULT '',
    created_at                timestamptz NOT NULL DEFAULT now(),
    activated_at               timestamptz,
    t1_hit_at                   timestamptz,
    closed_at                  timestamptz,
    closed_price               numeric(12,2),

    invalidation_reason      text        NOT NULL DEFAULT '',
    invalidated_date           date,

    source                   text        NOT NULL DEFAULT '',

    updated_at                timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_setup_plans_symbol ON setup_plans(symbol);
CREATE INDEX IF NOT EXISTS idx_setup_plans_status ON setup_plans(status);
CREATE INDEX IF NOT EXISTS idx_setup_plans_date   ON setup_plans(first_actionable_date DESC);
"""

SCHEMA_SQL += """
-- 8. F&O Setup Plans
CREATE TABLE IF NOT EXISTS fo_setup_plans (
    setup_id                  text        PRIMARY KEY,
    symbol                     text        NOT NULL,
    leg                        text        NOT NULL,
    strike                     numeric(12,2) NOT NULL DEFAULT 0,
    expiry                     text,
    expiry_date                date,
    first_seen_date            date        NOT NULL,
    created_date                date        NOT NULL,

    entry_locked                numeric(12,2) NOT NULL DEFAULT 0,
    sl_locked                    numeric(12,2) NOT NULL DEFAULT 0,
    t1_locked                    numeric(12,2) NOT NULL DEFAULT 0,
    t2_locked                    numeric(12,2) NOT NULL DEFAULT 0,

    locked_recommendation       text        NOT NULL DEFAULT '',
    locked_opportunity_score   numeric(6,2) NOT NULL DEFAULT 0,
    locked_strike_type          text        NOT NULL DEFAULT '',

    status                      text        NOT NULL DEFAULT 'WAITING',
    status_reason                text        NOT NULL DEFAULT '',
    created_at                   timestamptz NOT NULL DEFAULT now(),
    activated_at                  timestamptz,
    activation_price               numeric(12,2),
    t1_hit_at                      timestamptz,
    closed_at                     timestamptz,

    updated_at                    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_fo_setup_plans_symbol ON fo_setup_plans(symbol);
CREATE INDEX IF NOT EXISTS idx_fo_setup_plans_status ON fo_setup_plans(status);
CREATE INDEX IF NOT EXISTS idx_fo_setup_plans_date   ON fo_setup_plans(created_date DESC);
"""

FO_SETUP_PLANS_MIGRATION_SQL = """
ALTER TABLE fo_setup_plans ADD COLUMN IF NOT EXISTS activation_price numeric(12,2);
ALTER TABLE fo_setup_plans ADD COLUMN IF NOT EXISTS expiry_date date;
"""

SCHEMA_SQL += """
-- 9. DORE Options Engine Plans
CREATE TABLE IF NOT EXISTS dore_options_plans (
    plan_id                text        PRIMARY KEY,
    symbol                  text        NOT NULL,
    direction                text        NOT NULL,
    strike                   numeric(12,2) NOT NULL DEFAULT 0,
    expiry                   date,

    created_date              date        NOT NULL,
    created_at                 timestamptz NOT NULL DEFAULT now(),

    -- [2026-08-12, two-level lifecycle refactor] Nullable now — None/
    -- NULL means "not yet entered" (TRACKED / WAITING_FOR_ENTRY /
    -- ENTRY_READY / IN_ENTRY_ZONE). Was NOT NULL DEFAULT 0 under the
    -- old single-step model, where entry was always locked at mint
    -- time. See DORE_OPTIONS_PLANS_LIFECYCLE_MIGRATION_SQL below for
    -- the ALTER TABLE that relaxes this on an existing table.
    entry_locked               numeric(12,2),
    sl_locked                    numeric(12,2),
    target1_locked               numeric(12,2),
    target2_locked               numeric(12,2),
    confidence_at_entry          numeric(6,2) NOT NULL DEFAULT 0,
    -- [Added 2026-08-11, DORE_LIVE_SCANNER_AUDIT follow-up] Underlying
    -- spot at the same instant entry_locked was frozen — see
    -- utils.dore_options_persistence.DoreOptionsPlan.entry_underlying's
    -- docstring for why (this was the missing piece behind
    -- outcome_checkpoints.underlying_return_pct always being null for
    -- DORE plans).
    entry_underlying              numeric(12,2),

    last_premium                 numeric(12,2),
    last_seen_at                  timestamptz,
    -- [MFE/MAE tracking] see DORE_OPTIONS_PLANS_MFE_MAE_MIGRATION_SQL
    -- below for the ALTER TABLE form against an existing deployment.
    mfe_premium                   numeric(12,2),
    mfe_at                        timestamptz,
    mae_premium                   numeric(12,2),
    mae_at                        timestamptz,

    -- [2026-08-12] TRACKED / WAITING_FOR_ENTRY / ENTRY_READY /
    -- IN_ENTRY_ZONE / ACTIVE / CLOSED (legacy rows may still say OPEN —
    -- treated as ACTIVE everywhere it's read, see
    -- utils.dore_options_persistence.DoreOptionsPlanStatus's docstring).
    -- Plain text column, no CHECK constraint, so this list can evolve
    -- without a schema migration.
    status                      text        NOT NULL DEFAULT 'TRACKED',
    closed_at                    timestamptz,
    closed_reason                text        NOT NULL DEFAULT '',
    -- [2026-08-12] Short queryable code alongside closed_reason's free
    -- text — STOP_LOSS / TARGET_2 / TIMEOUT / EXPIRY / INVALIDATED.
    closed_reason_code           text        NOT NULL DEFAULT '',
    -- [2026-08-12] UTC ISO timestamp of the actual Level-2 entry
    -- trigger — distinct from created_at (when the plan was first
    -- TRACKED). NULL until the plan goes ACTIVE.
    entry_triggered_at           timestamptz,

    t1_hit_at                    timestamptz,
    source                      text        NOT NULL DEFAULT '',

    -- [Phase 3, masterscanner_scoring_redesign_FINAL.md §2/§4 — "DORE
    -- CV4/SMC persistence"] CV4EvidenceResult mint-time snapshot — see
    -- utils.dore_options_persistence.DoreOptionsPlan's field comments.
    -- Non-gating: nothing reads these to decide entry/exit/status.
    cv4_leadership_at_mint         integer,
    cv4_conviction_at_mint         integer,
    cv4_entry_quality_at_mint      integer,
    cv4_composite_at_mint          numeric(6,2),
    cv4_signal_class_at_mint       text        NOT NULL DEFAULT '',
    cv4_smc_evidence_tier_at_mint  integer,
    cv4_smc_state_at_mint          text        NOT NULL DEFAULT '',
    cv4_smc_fvg_retest_at_mint     text        NOT NULL DEFAULT '',

    -- [Structural SMC trade geometry, 2026-08-16, DORE §6/§8/§9] Full
    -- underlying-scale structural trade geometry, frozen once at mint
    -- time — see utils.dore_options_persistence.DoreOptionsPlan's field
    -- comments. structural_invalidation_level is also load-bearing at
    -- read time (live-monitoring auto-close, see that module); the rest
    -- are audit/display fields only. All nullable/empty-default,
    -- non-gating for existing rows — same additive-only pattern as the
    -- cv4_*_at_mint columns above.
    structural_entry_reference     numeric(12,2),
    structural_invalidation_level  numeric(12,2),
    structural_target_price        numeric(12,2),
    structural_target_type         text        NOT NULL DEFAULT '',
    structural_risk                numeric(12,2),
    structural_reward              numeric(12,2),
    structural_risk_reward         numeric(6,2),

    -- [IV + direction-source diagnostics, frozen at mint, 2026-09-10]
    -- OptionTradePlan.iv_skew/iv_rank/iv_percentile/direction_source/
    -- futures_confirmation_used/futures_directional_agreement snapshot
    -- — see utils.dore_options_persistence.DoreOptionsPlan's field
    -- comments. Non-gating, additive-only, same pattern as the
    -- cv4_*_at_mint columns above. iv_rank_at_mint/iv_percentile_at_mint
    -- are NULL on any plan minted before the symbol had 20 trading
    -- days of recorded IV history (iv_history_store._MIN_HISTORY_DAYS)
    -- — expected, not a migration gap.
    iv_skew_at_mint                 numeric(6,2),
    iv_skew_caution_at_mint         text        NOT NULL DEFAULT '',
    iv_rank_at_mint                 numeric(6,2),
    iv_percentile_at_mint           numeric(6,2),
    gamma_blast_level_at_mint       text        NOT NULL DEFAULT '',
    gamma_blast_score_at_mint       numeric(6,1),
    gamma_blast_risk_at_mint        text        NOT NULL DEFAULT '',
    direction_source_at_mint        text        NOT NULL DEFAULT '',
    structural_data_source_at_mint  text        NOT NULL DEFAULT '',
    futures_confirmation_used_at_mint       boolean     NOT NULL DEFAULT false,
    futures_directional_agreement_at_mint   boolean,
    ce_iv_at_mint                    numeric(6,2),
    pe_iv_at_mint                    numeric(6,2),
    expected_move_source_at_mint     text        NOT NULL DEFAULT 'ATR',
    pcr_conflict_note_at_mint        text        NOT NULL DEFAULT '',
    pcr_at_mint                      numeric(6,2),
    expected_move_at_mint            numeric(12,2),
    expected_move_pct_at_mint        numeric(8,3),
    greeks_theta_at_mint             numeric(12,4),
    greeks_gamma_at_mint             numeric(12,6),
    greeks_fav_pct_at_mint           numeric(8,1),
    greeks_method_at_mint            text        NOT NULL DEFAULT '',
    greeks_reliable_at_mint          boolean,
    greeks_theta_verified_at_mint    boolean,
    expected_price_at_mint           numeric(12,2),

    updated_at                   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_dore_options_plans_symbol ON dore_options_plans(symbol);
CREATE INDEX IF NOT EXISTS idx_dore_options_plans_status ON dore_options_plans(status);
CREATE INDEX IF NOT EXISTS idx_dore_options_plans_date   ON dore_options_plans(created_date DESC);
"""

DORE_OPTIONS_PLANS_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS last_premium   numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS last_seen_at   timestamptz;
"""

DORE_OPTIONS_PLANS_SOURCE_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS source text NOT NULL DEFAULT '';
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS source text NOT NULL DEFAULT '';
"""

DORE_OPTIONS_PLANS_T1_HIT_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS t1_hit_at timestamptz;
"""

DORE_OPTIONS_PLANS_ENTRY_UNDERLYING_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS entry_underlying numeric(12,2);
"""

# [MFE/MAE tracking] Run once against an existing dore_options_plans
# table. Purely additive/nullable — no existing row or query is
# affected; every pre-existing OPEN row simply has these four columns
# NULL until its next refresh cycle, at which point _update_mfe_mae()
# seeds them from that row's own entry_locked (see that function's
# docstring) — never backfilled/fabricated for cycles that already
# passed.
DORE_OPTIONS_PLANS_MFE_MAE_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mfe_premium numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mfe_at      timestamptz;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mae_premium numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mae_at      timestamptz;
"""

DORE_OPTIONS_PLANS_CV4_MIGRATION_SQL = """
-- [Phase 3, masterscanner_scoring_redesign_FINAL.md §2/§4] Run once
-- against an existing dore_options_plans table. Purely additive/
-- nullable (or empty-string-default for the text columns, matching
-- `source`'s convention) — no existing row or query is affected.
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_leadership_at_mint integer;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_conviction_at_mint integer;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_entry_quality_at_mint integer;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_composite_at_mint numeric(6,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_signal_class_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_smc_evidence_tier_at_mint integer;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_smc_state_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS cv4_smc_fvg_retest_at_mint text NOT NULL DEFAULT '';
"""

# [Structural SMC trade geometry, 2026-08-16, DORE §6/§8/§9] Run once
# against an existing dore_options_plans table. Purely additive/nullable
# (or empty-string-default for the text column, matching source's/the
# cv4_*_at_mint text columns' own convention above) — no existing row or
# query is affected. structural_invalidation_level is the one column
# among these that's actually read by live monitoring (utils.
# dore_options_persistence.enrich_trade_plans_with_persistence()) once
# populated; every existing row simply has it NULL until its plan is
# re-minted, which is a complete no-op for that row (see that function's
# "current_underlying is not None and locked.structural_invalidation_
# level is not None" guard) — never a NOT NULL constraint, per spec.
DORE_OPTIONS_PLANS_STRUCTURAL_GEOMETRY_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_entry_reference numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_invalidation_level numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_target_price numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_target_type text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_risk numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_reward numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_risk_reward numeric(6,2);
"""

# [IV + direction-source diagnostics, frozen at mint, 2026-09-10] Run
# once against an existing dore_options_plans table. Purely additive/
# nullable (or empty-string/false-default for the text/boolean columns,
# matching source's/the cv4_*_at_mint columns' own convention above) —
# no existing row or query is affected. Every pre-existing row simply
# has these seven columns NULL/''/false until its plan is re-minted.
DORE_OPTIONS_PLANS_IV_DIRECTION_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS iv_skew_at_mint numeric(6,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS iv_skew_caution_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS iv_rank_at_mint numeric(6,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS iv_percentile_at_mint numeric(6,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS direction_source_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS structural_data_source_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS futures_confirmation_used_at_mint boolean NOT NULL DEFAULT false;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS futures_directional_agreement_at_mint boolean;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS ce_iv_at_mint numeric(6,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS pe_iv_at_mint numeric(6,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS expected_move_source_at_mint text NOT NULL DEFAULT 'ATR';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS pcr_conflict_note_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS pcr_at_mint numeric(6,2);
"""

# [2026-10-28, SG request] Expected stock move + Greeks (theta/gamma/favourable-
# scenario move) frozen at mint, shown on the Active Plans table. Additive and
# idempotent; the app tolerates these columns being absent (see
# _DORE_OPTIONAL_COLUMNS) so the code can be deployed before this is run.
DORE_OPTIONS_PLANS_GREEKS_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS expected_move_at_mint numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS expected_move_pct_at_mint numeric(8,3);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_theta_at_mint numeric(12,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_gamma_at_mint numeric(12,6);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_fav_pct_at_mint numeric(8,1);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_method_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_reliable_at_mint boolean;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_theta_verified_at_mint boolean;
"""

# [2026-10-28 review] The stock price the expected move points to in the plan's
# direction (spot +/- expected move), frozen at mint. Additive and idempotent;
# the app drops this group (see _DORE_EXPECTED_PRICE_OPTIONAL_COLUMNS) until it
# is run, and Active Plans then falls back to showing the +/- band.
DORE_OPTIONS_PLANS_EXPECTED_PRICE_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS expected_price_at_mint numeric(12,2);
"""

# [2026-11-20, SG request] Shadow path of plans that never enter: premium and levels frozen at
# mint, highest / lowest live premium while pre-entry, and the first time the premium touched the
# mint stop / T1 / T2. Additive and idempotent; the app drops this group (see
# _DORE_SHADOW_OPTIONAL_COLUMNS) until it is run, so the code can be deployed first. Plans minted
# before it is run have no baseline and are simply not tracked.
DORE_OPTIONS_PLANS_SHADOW_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mint_premium numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mint_sl numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mint_t1 numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS mint_t2 numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS pre_entry_hi numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS pre_entry_lo numeric(12,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS shadow_sl_at text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS shadow_t1_at text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS shadow_t2_at text NOT NULL DEFAULT '';
"""

# [2026-12-14, SG request] Greeks gate inputs frozen at mint (so closed trades can be matched to
# them without dore_technical_plans_snapshots, which keeps only its latest 500 rows), plus the
# contract's Greeks at the ACTIVE transition and refreshed live while ACTIVE. Additive and
# idempotent; the app drops this group (see _DORE_LIVE_GREEKS_OPTIONAL_COLUMNS) until it is run,
# so the code can be deployed first. Plans minted before it is run simply have NULLs.
DORE_OPTIONS_PLANS_LIVE_GREEKS_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_delta_at_mint numeric(8,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_vega_at_mint numeric(12,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_iv_at_mint numeric(8,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_be_sigma_at_mint numeric(8,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_t1_sigma_req_at_mint numeric(8,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS delta_at_entry numeric(8,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS gamma_at_entry numeric(12,6);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS theta_at_entry numeric(12,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS vega_at_entry numeric(12,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS iv_at_entry numeric(8,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_entry_at timestamptz;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS greeks_entry_check text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS live_delta numeric(8,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS live_gamma numeric(12,6);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS live_theta numeric(12,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS live_vega numeric(12,4);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS live_iv numeric(8,2);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS live_greeks_at timestamptz;
"""

# [2026-12-14, SG request] Strike-level PCR (put OI / call OI over the strike +/- 2 strikes) frozen
# at mint; shown in the Active Plans "Strike PCR" column. Additive and idempotent; the app drops
# the column from writes until this is run, so the code can deploy first.
DORE_OPTIONS_PLANS_ZONE_PCR_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS zone_pcr_at_mint numeric(8,2);
"""

# [2026-11-20, SG request] Which pre-mint gates actually bind. One row per DISTINCT
# (day, stage, reason, symbol), so a gate that rejects the same symbol every 5-minute cycle counts
# once; written by utils.dore_gate_stats.record_gate_rejections() from the worker. The snapshot
# table keeps the rejection list too, but only the latest few thousand rows (about a day).
# The writer is a silent no-op until this is run.
DORE_GATE_STATS_MIGRATION_SQL = """
CREATE TABLE IF NOT EXISTS dore_gate_stats (
    stat_date   date        NOT NULL,
    stage       text        NOT NULL,
    reason_key  text        NOT NULL,
    symbol      text        NOT NULL,
    first_seen  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stat_date, stage, reason_key, symbol)
);
CREATE INDEX IF NOT EXISTS idx_dore_gate_stats_day ON dore_gate_stats (stat_date, stage, reason_key);
"""

# [2026-08-12, two-level lifecycle refactor] Run this once against an
# existing dore_options_plans table.
#
#   1. entry_locked's NOT NULL DEFAULT 0 is dropped — a pre-active
#      (TRACKED/WAITING_FOR_ENTRY/ENTRY_READY/IN_ENTRY_ZONE) plan now
#      legitimately has no locked entry yet. Existing rows are NEVER
#      rewritten to NULL by this migration — every row that predates it
#      already has a real, non-zero entry_locked (the old model always
#      locked it at mint), so leaving existing values exactly as they
#      are is both correct and the safe, non-destructive choice.
#   2. Three new columns: closed_reason_code (STOP_LOSS / TARGET_2 /
#      TIMEOUT / EXPIRY / INVALIDATED — short code alongside the
#      existing free-text closed_reason), entry_triggered_at (UTC ISO
#      timestamp of the real Level-2 entry event, distinct from
#      created_at), and the status column's DEFAULT changes going
#      forward to 'TRACKED' (existing rows are NOT rewritten — see the
#      status backfill note below).
#   3. Status backfill (see "MIGRATION / BACKWARD COMPATIBILITY" in the
#      refactor spec): every existing row's status is either 'OPEN' or
#      'CLOSED' under the old model. This migration leaves 'OPEN' rows
#      exactly as 'OPEN' rather than rewriting them to 'ACTIVE' — no
#      historical data is destroyed, and every read path
#      (DoreOptionsPlan.is_open()/is_active(),
#      load_open_dore_options_plans()'s "status != 'CLOSED'" filter)
#      already treats a literal 'OPEN' value as equivalent to ACTIVE, so
#      no functional gap exists either way. If a hard rewrite to the
#      literal string 'ACTIVE' is ever wanted (e.g. for a downstream
#      dashboard that filters on status='ACTIVE' specifically rather
#      than going through this module's helpers), uncomment the UPDATE
#      below — it is deliberately commented out by default since it's
#      optional, not required for correctness:
#   UPDATE dore_options_plans SET status = 'ACTIVE' WHERE status = 'OPEN';
# [2026-10-26, SG request] Gamma-blast read frozen at mint (observation
# only; utils/dore_gamma_blast.py). RUN THIS BEFORE DEPLOYING THE CODE THAT
# WRITES THESE COLUMNS -- migrations here are applied by hand (psql / Neon
# SQL Editor). upsert_dore_options_plans_batch() has a fallback that retries
# without these columns if they are missing, so a late migration degrades
# to "no blast on minted plans" instead of breaking minting -- but run it.
DORE_OPTIONS_PLANS_GAMMA_BLAST_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS gamma_blast_level_at_mint text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS gamma_blast_score_at_mint numeric(6,1);
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS gamma_blast_risk_at_mint text NOT NULL DEFAULT '';
"""

DORE_OPTIONS_PLANS_LIFECYCLE_MIGRATION_SQL = """
ALTER TABLE dore_options_plans ALTER COLUMN entry_locked DROP NOT NULL;
ALTER TABLE dore_options_plans ALTER COLUMN entry_locked DROP DEFAULT;
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS closed_reason_code text NOT NULL DEFAULT '';
ALTER TABLE dore_options_plans ADD COLUMN IF NOT EXISTS entry_triggered_at timestamptz;
ALTER TABLE dore_options_plans ALTER COLUMN status SET DEFAULT 'TRACKED';
"""

SETUP_PLANS_MIGRATION_SQL = """
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS locked_recommendation text NOT NULL DEFAULT '';
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS status_reason         text NOT NULL DEFAULT '';
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS activated_at          timestamptz;
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS t1_hit_at             timestamptz;
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS closed_at             timestamptz;

UPDATE setup_plans SET locked_recommendation = locked_category
  WHERE locked_recommendation = '' AND locked_category IS NOT NULL;

UPDATE setup_plans SET status_reason = invalidation_reason
  WHERE status_reason = '' AND invalidation_reason IS NOT NULL;

UPDATE setup_plans SET status = 'CLOSED' WHERE status = 'INVALIDATED';
UPDATE setup_plans SET closed_at = invalidated_date::timestamptz
  WHERE closed_at IS NULL AND invalidated_date IS NOT NULL;
"""

# [2026-09-08, SG request] Original vs Current Momentum tracking on the
# Active Setups tab — run this once against the live DB before the
# next MOM plan mints, or _create_plan()'s locked_pct_chg/
# locked_vol_ratio writes will fail against the missing columns.
# Existing MOM rows minted before this migration simply keep reading
# back 0.0/0.0 for both (DEFAULT below) — pages/scanner.py's
# _ap_orig_rec_badge() already treats that as "no snapshot captured
# yet" and falls back to the old placeholder text for exactly those
# rows, so no backfill is required.
MOMENTUM_TRACKING_MIGRATION_SQL = """
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS locked_pct_chg   numeric(8,2) NOT NULL DEFAULT 0;
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS locked_vol_ratio numeric(8,2) NOT NULL DEFAULT 0;
"""

# [2026-10-05, SG request] norm_score frozen at mint (SetupPlan.
# locked_norm_score). RUN THIS ONCE AGAINST THE LIVE DB BEFORE DEPLOYING
# the code that writes it: SetupPlan.to_db_dict() now includes
# locked_norm_score on every upsert, so with the column missing every
# setup_plans batch write fails (same failure mode as the earlier
# *_MIGRATION_SQL blocks). Existing rows read back 0 (DEFAULT) — no
# backfill needed or possible, norm_score wasn't stored at their mint.
NORM_SCORE_MIGRATION_SQL = """
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS locked_norm_score integer NOT NULL DEFAULT 0;
"""

# [2026-11-04, SG request] Entry trigger label frozen at mint
# (SetupPlan.locked_trigger -> Active Setups "Trigger" column). Unlike the
# blocks above this one is OPTIONAL to run first: upsert_setup_plan(s_batch)
# retry without the column if it is missing. Until it is run, triggers are not
# saved and the table falls back to the live scan row's read. Existing rows
# read back '' (DEFAULT); there is no backfill.
# [2026-12-03, SG request] Price a plan was closed at (see SetupPlan.closed_price for exactly when
# it is set). OPTIONAL to run first: upsert_setup_plan(s_batch) retry without the column if it is
# missing, so closed prices simply aren't saved until this is run. The backfill UPDATE below only
# fills rows whose exit price is printed in status_reason ("Stop hit at X", "Stopped out on
# remainder at X", "Final target T2 hit at X"); max-holding auto-closes did not store a price and
# stay NULL. Idempotent (only touches rows where closed_price IS NULL).
CLOSED_PRICE_MIGRATION_SQL = """
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS closed_price numeric(12,2);

UPDATE setup_plans
   SET closed_price = substring(status_reason from '(?:Stop hit at|Stopped out on remainder at|Final target T2 hit at) ([0-9]+(?:\\.[0-9]+)?)')::numeric
 WHERE closed_price IS NULL
   AND status = 'CLOSED'
   AND status_reason ~ '^(Stop hit at|Stopped out on remainder at|Final target T2 hit at) [0-9]';
"""

TRIGGER_MIGRATION_SQL = """
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS locked_trigger text NOT NULL DEFAULT '';
"""

# [2026-09-08, SG request — single-symbol-persistent Active Setups]
# Run this once against the live DB before deploying the cross-source
# dedup change in utils.setup_persistence (enrich_scanner_row() / the
# MOM mint path) — those write contributing_sources/conflict_flag/
# conflict_reason on every upsert, so the columns must exist first.
CROSS_SOURCE_DEDUP_MIGRATION_SQL = """
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS contributing_sources text NOT NULL DEFAULT '';
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS conflict_flag        boolean NOT NULL DEFAULT false;
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS conflict_reason      text NOT NULL DEFAULT '';
"""

# [2026-09-08, SG request] Individual entry price per contributing
# source (LS/PB/MOM/FP) on the Active Setups table, instead of only
# the one winning entry_locked. JSON-encoded text (e.g.
# '{"LS": 228.0, "MOM": 230.5}') rather than jsonb — every other
# semi-structured field on this table (conflict_reason, etc.) is plain
# text too, so this keeps the column set consistent rather than mixing
# types for one field. Run this once against the live DB before the
# next plan mints or corroborates, or writes will fail on the missing
# column.
SOURCE_ENTRIES_MIGRATION_SQL = """
ALTER TABLE setup_plans ADD COLUMN IF NOT EXISTS source_entries text NOT NULL DEFAULT '';
"""

LIFECYCLE_TRANSITIONS_MIGRATION_SQL = """
-- [2026-08-10] utils.lifecycle_engine.detect_transitions() has built
-- delta/from_leadership/to_leadership/from_category/to_category into
-- every transition dict for a while, but the base CREATE TABLE above
-- (a no-op on an already-deployed table) was never followed by a
-- matching ALTER TABLE — so every save_lifecycle_transitions() call hit
-- 'column "delta" of relation "lifecycle_transitions" does not exist'
-- in production. Run this once against the live DB to close the gap.
ALTER TABLE lifecycle_transitions ADD COLUMN IF NOT EXISTS delta           integer NOT NULL DEFAULT 0;
ALTER TABLE lifecycle_transitions ADD COLUMN IF NOT EXISTS from_leadership integer NOT NULL DEFAULT 0;
ALTER TABLE lifecycle_transitions ADD COLUMN IF NOT EXISTS to_leadership   integer NOT NULL DEFAULT 0;
ALTER TABLE lifecycle_transitions ADD COLUMN IF NOT EXISTS from_category   text    NOT NULL DEFAULT '';
ALTER TABLE lifecycle_transitions ADD COLUMN IF NOT EXISTS to_category     text    NOT NULL DEFAULT '';
"""

SCHEMA_SQL += """
-- 8b. Portfolio Positions
CREATE TABLE IF NOT EXISTS portfolio_positions (
    id                  bigserial     PRIMARY KEY,
    symbol              text          NOT NULL,
    entry_price         numeric(12,2) NOT NULL DEFAULT 0,
    entry_date          date          NOT NULL,
    qty                 numeric(14,4) NOT NULL DEFAULT 0,

    locked_leadership   numeric(6,2)  NOT NULL DEFAULT 0,
    locked_conviction   numeric(6,2)  NOT NULL DEFAULT 0,
    entry_rs_rank       numeric(6,2),
    initial_stop        numeric(12,2),
    source_category     text          NOT NULL DEFAULT '',
    notes               text          NOT NULL DEFAULT '',

    status              text          NOT NULL DEFAULT 'OPEN',
    created_at          timestamptz   NOT NULL DEFAULT now(),
    closed_at           timestamptz,
    close_reason        text,
    last_reduced_at     timestamptz,
    reduce_reason       text,
    last_added_at       timestamptz,
    add_reason          text
);
CREATE INDEX IF NOT EXISTS idx_portfolio_positions_symbol ON portfolio_positions(symbol);
CREATE INDEX IF NOT EXISTS idx_portfolio_positions_status ON portfolio_positions(status);

ALTER TABLE portfolio_positions ADD COLUMN IF NOT EXISTS initial_stop numeric(12,2);
ALTER TABLE portfolio_positions ADD COLUMN IF NOT EXISTS last_added_at timestamptz;
ALTER TABLE portfolio_positions ADD COLUMN IF NOT EXISTS add_reason text;
"""

# Split/bonus adjustment log (utils/corporate_actions.py also creates it lazily).
from utils.index_scalp_persistence import INDEX_SCALP_SCHEMA_SQL as _INDEX_SCALP_DDL
SCHEMA_SQL += _INDEX_SCALP_DDL
from utils.stock_scalp_persistence import STOCK_SCALP_SCHEMA_SQL as _STOCK_SCALP_DDL
SCHEMA_SQL += _STOCK_SCALP_DDL
from utils.option_validation import VALIDATION_SCHEMA_SQL as _OPT_VAL_DDL
from utils.position_accounting import FILLS_SCHEMA_SQL as _FILLS_DDL
SCHEMA_SQL += _OPT_VAL_DDL + _FILLS_DDL

from utils.corporate_actions import DDL as _CORP_ACTIONS_DDL
SCHEMA_SQL += _CORP_ACTIONS_DDL

SCHEMA_SQL += """
-- 9b. DORE OI baseline / premium history
CREATE TABLE IF NOT EXISTS dore_oi_baseline (
    key              text        PRIMARY KEY,
    snapshot_date    date        NOT NULL,
    baseline_ce_oi   numeric     NOT NULL DEFAULT 0,
    baseline_pe_oi   numeric     NOT NULL DEFAULT 0,
    updated_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dore_premium_history (
    key              text        PRIMARY KEY,
    snapshot_date    date        NOT NULL,
    ce_h0            numeric,
    ce_h1            numeric,
    ce_h2            numeric,
    ce_h3            numeric,
    pe_h0            numeric,
    pe_h1            numeric,
    pe_h2            numeric,
    pe_h3            numeric,
    updated_at       timestamptz NOT NULL DEFAULT now()
);

-- [2026-09-10, SG request: IV skew + IVContext] Daily ATM CE/PE IV
-- history — one row per (symbol, trade_date), NOT the single-latest-
-- row-per-key shape dore_oi_baseline/dore_premium_history use above.
-- utils.iv_history_store.get_iv_rank_percentile() needs a genuine
-- trailing window (up to a year of daily observations) to compute
-- iv_rank/iv_percentile, unlike OI's same-day-only baseline reset or
-- premium's 4-poll intraday window — see that module's own docstring.
CREATE TABLE IF NOT EXISTS dore_iv_history (
    symbol      text        NOT NULL,
    trade_date  date        NOT NULL,
    atm_iv      numeric,
    ce_iv       numeric,
    pe_iv       numeric,
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_dore_iv_history_symbol_date ON dore_iv_history(symbol, trade_date DESC);

-- [2026-09-10, IV/skew-shift leading signal, Phase 1] Append-only
-- intraday ATM CE/PE IV-skew log — one row per (symbol, cycle) capture
-- of what utils.iv_intraday_store.record_and_diff_skew() computed that
-- cycle, kept so Phase 2 can later correlate skew moves against
-- realized index/stock moves. Deliberately NOT keyed by (symbol,
-- trade_date) the way dore_iv_history is above — that table wants one
-- rank-worthy reading a day; this one needs the full intraday series.
-- Higher write volume than the other DORE tables as a result (~1 row
-- per shortlisted symbol per ~5-minute options-scan cycle, not once a
-- day) — see prune_iv_skew_intraday_log() for retention.
CREATE TABLE IF NOT EXISTS dore_iv_skew_log (
    id                        bigserial   PRIMARY KEY,
    symbol                    text        NOT NULL,
    ts                        timestamptz NOT NULL DEFAULT now(),
    trade_date                date        NOT NULL,
    ce_iv                     numeric,
    pe_iv                     numeric,
    skew                      numeric,
    skew_delta_since_open     numeric,
    skew_delta_last_n_cycles  numeric,
    skew_trend_vs_open        text,
    -- [2026-09-15, SG request: "how often does IV win"] atr_move/
    -- iv_move are this SAME cycle's compute_dore_trade_plan() ATR-
    -- based and IV-implied expected_move figures (points, not %) --
    -- iv_move is populated whenever ce_iv/pe_iv/spot/dte allowed
    -- computing it that cycle, REGARDLESS of whether it won or of
    -- settings.use_iv_expected_move's value, so this table alone can
    -- answer "how often would IV have won" even for a day the flag
    -- was off. expected_move_source ('ATR'|'IV') is what actually got
    -- used for sig.expected_move that cycle. All three NULL on rows
    -- written before this migration, or on any future caller of
    -- record_and_diff_skew() that doesn't pass them.
    atr_move                  numeric,
    iv_move                   numeric,
    expected_move_source      text
);
CREATE INDEX IF NOT EXISTS idx_dore_iv_skew_log_symbol_ts ON dore_iv_skew_log(symbol, ts DESC);
CREATE INDEX IF NOT EXISTS idx_dore_iv_skew_log_trade_date ON dore_iv_skew_log(trade_date);
"""

# [2026-09-15, SG request: "how often does IV win"] Run once against
# an existing dore_iv_skew_log table. Purely additive/nullable --
# every pre-existing row simply has these three columns NULL.
DORE_IV_SKEW_LOG_EXPECTED_MOVE_MIGRATION_SQL = """
ALTER TABLE dore_iv_skew_log ADD COLUMN IF NOT EXISTS atr_move numeric;
ALTER TABLE dore_iv_skew_log ADD COLUMN IF NOT EXISTS iv_move numeric;
ALTER TABLE dore_iv_skew_log ADD COLUMN IF NOT EXISTS expected_move_source text;
"""

SCHEMA_SQL += """
-- 11. Rotate flags
CREATE TABLE IF NOT EXISTS rotate_flags (
    symbol         text PRIMARY KEY,
    rotate_target  text        NOT NULL DEFAULT '',
    since          date        NOT NULL,
    updated_at     timestamptz NOT NULL DEFAULT now()
);
"""
