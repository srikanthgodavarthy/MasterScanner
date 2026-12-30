"""
utils/upstox_budget_shared.py -- the Upstox request windows shared by every process, held in Postgres.

utils.upstox_budget counts per process, so the app and a standalone worker could each spend a full
allowance. Here every granted call is one row in upstox_request_log, reserved under an advisory lock, and a
429 seen by one process cools all of them down. One statement batch per reservation on a dedicated
connection (not the app pool). If the database is unreachable the caller falls back to its own in-process
windows and retries the database after RETRY_SECS. UPSTOX_BUDGET_SHARED=false turns sharing off.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

RETRY_SECS = 60.0

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS upstox_request_log (ts timestamptz NOT NULL, tag text NOT NULL);
CREATE INDEX IF NOT EXISTS upstox_request_log_ts ON upstox_request_log (ts);
CREATE TABLE IF NOT EXISTS upstox_budget_state (
    id              integer PRIMARY KEY,
    cooldown_until  timestamptz NOT NULL,
    cooldown_s      double precision NOT NULL,
    last_429        timestamptz NOT NULL,
    n429            integer NOT NULL
);
"""

# READ COMMITTED is stated, not assumed: under a stricter default the snapshot would be taken before the
# lock is held, and two processes could both count the same free slot.
_BEGIN_SQL = "BEGIN ISOLATION LEVEL READ COMMITTED; SET LOCAL statement_timeout = '3s'"

_RESERVE_SQL = """
SELECT pg_advisory_xact_lock(hashtext('upstox_budget'));
WITH clock AS MATERIALIZED (SELECT clock_timestamp() AS now),
win(secs, lim) AS (VALUES (1, %(l1)s), (60, %(l60)s), (1800, %(l1800)s)),
used AS (
    SELECT secs, lim, (SELECT count(*) FROM upstox_request_log, clock
                        WHERE ts > clock.now - make_interval(secs => win.secs)) AS n
      FROM win),
waits AS (
    SELECT secs, n, CASE WHEN n < lim THEN 0 ELSE (
        SELECT extract(epoch FROM x.ts + make_interval(secs => used.secs) - x.now)
          FROM (SELECT ts, clock.now, row_number() OVER (ORDER BY ts) AS rn FROM upstox_request_log, clock
                 WHERE ts > clock.now - make_interval(secs => used.secs)) x
         WHERE x.rn = used.n - used.lim + 1) END AS wait
      FROM used),
total AS (
    SELECT GREATEST(max(wait), 0, (SELECT extract(epoch FROM cooldown_until - clock.now)
                                     FROM upstox_budget_state, clock WHERE id = 1)) AS wait,
           max(n) FILTER (WHERE secs = 60) AS c60, max(n) FILTER (WHERE secs = 1800) AS c1800
      FROM waits),
ins AS (
    INSERT INTO upstox_request_log (ts, tag) SELECT clock.now, %(tag)s FROM clock, total WHERE total.wait <= 0)
SELECT wait, c60, c1800, COALESCE((SELECT n429 FROM upstox_budget_state WHERE id = 1), 0) FROM total
"""

_429_SQL = """
INSERT INTO upstox_budget_state AS s (id, cooldown_until, cooldown_s, last_429, n429)
VALUES (1, clock_timestamp() + interval '5 seconds', 5, clock_timestamp(), 1)
ON CONFLICT (id) DO UPDATE SET
    cooldown_s = CASE WHEN EXCLUDED.last_429 - s.last_429 > interval '120 seconds' THEN 5
                      ELSE LEAST(60, s.cooldown_s * 2) END,
    cooldown_until = GREATEST(s.cooldown_until, EXCLUDED.last_429 + make_interval(secs =>
        CASE WHEN EXCLUDED.last_429 - s.last_429 > interval '120 seconds' THEN 5
             ELSE LEAST(60, s.cooldown_s * 2) END)),
    last_429 = EXCLUDED.last_429,
    n429 = s.n429 + 1
"""


class SharedLedger:
    def __init__(self, dsn: Optional[str] = None):
        self._dsn = dsn
        self._conn = None
        self._lock = threading.Lock()
        self._down_until = 0.0
        self._last_prune = 0.0
        self.last: dict = {}                     # counts seen by the latest reservation (all processes)

    def _url(self) -> Optional[str]:
        if self._dsn:
            return self._dsn
        if os.environ.get("UPSTOX_BUDGET_SHARED", "true").strip().lower() not in ("1", "true", "yes", "on"):
            return None
        from utils import db
        return db._connection_string()

    def available(self) -> bool:
        return time.monotonic() >= self._down_until and bool(self._url())

    def _execute(self, sql: str, params=None, fetch: bool = False):
        """Run one batch in one explicit transaction. None on any failure (logged, then backed off)."""
        with self._lock:
            if not self.available():
                return None
            try:
                if self._conn is None or self._conn.closed:
                    import psycopg2
                    conn = psycopg2.connect(self._url(), connect_timeout=5, keepalives=1,
                                            keepalives_idle=30, keepalives_interval=5, keepalives_count=3)
                    conn.autocommit = True              # transactions are opened explicitly below
                    self._conn = conn
                    self._ensure_schema()
                return self._transaction(sql, params, fetch)
            except Exception:
                logger.error("[upstox_budget] shared ledger unavailable: limits are per-process for %.0fs",
                             RETRY_SECS, exc_info=True)
                self._down_until = time.monotonic() + RETRY_SECS
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:
                    pass
                self._conn = None
                return None

    def _transaction(self, sql: str, params=None, fetch: bool = False):
        with self._conn.cursor() as cur:
            cur.execute(_BEGIN_SQL)
            cur.execute(sql, params)
            out = cur.fetchone() if fetch else True
            cur.execute("COMMIT")                       # a failure above closes the connection: rolled back
            return out

    def _ensure_schema(self) -> None:
        """Create the tables only if missing (no CREATE privilege needed after a manual migration), under
        the lock so processes starting together do not collide."""
        check = "SELECT to_regclass('upstox_request_log'), to_regclass('upstox_budget_state')"
        if None in self._transaction(check, fetch=True):
            self._transaction("SELECT pg_advisory_xact_lock(hashtext('upstox_budget'));" + SCHEMA_SQL)

    def reserve(self, tag: str, limits: dict) -> Optional[float]:
        """Seconds to wait (0 = reserved), or None when the ledger cannot be used."""
        row = self._execute(_RESERVE_SQL, {"l1": limits[1], "l60": limits[60], "l1800": limits[1800],
                                           "tag": tag or "-"}, fetch=True)
        if row is None:
            return None
        wait = max(0.0, float(row[0]))
        self.last = {60: int(row[1]) + (wait <= 0), 1800: int(row[2]) + (wait <= 0), "n429": int(row[3])}
        if time.monotonic() - self._last_prune > 60.0:
            self._last_prune = time.monotonic()
            self._execute("DELETE FROM upstox_request_log WHERE ts < now() - interval '31 minutes'")
        return wait

    def note_429(self) -> None:
        self._execute(_429_SQL)
