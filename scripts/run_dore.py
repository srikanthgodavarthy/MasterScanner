#!/usr/bin/env python3
"""Run DORE by hand while the automatic scan is off.

  python scripts/run_dore.py --stage 1                 # dry run: nothing is written to the database
  python scripts/run_dore.py --stage 2
  python scripts/run_dore.py --stage both --live-write # asks you to type LIVE

Dry run: database writes are blocked and counted, and the Postgres session is read-only as a backstop.
Reads still come from the configured database, and Upstox calls are REAL. This process has its own request
budget, so it does not know what the running app has already used.

A dry Stage 2 reads the LAST SAVED Stage 1 snapshot, so "--stage both" without --live-write does not feed
this run's Stage 1 into Stage 2.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from datetime import datetime
from urllib.parse import urlsplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import db  # noqa: E402

logger = logging.getLogger("run_dore")

BLOCKED = []


def database_label() -> str:
    """Host and database name only -- never credentials."""
    dsn = db._connection_string()
    if not dsn:
        return "none configured"
    u = urlsplit(dsn)
    return f"{u.hostname}{u.path}" if u.hostname else "configured (host not parsed)"


class _ReadOnlyPool:
    def __init__(self, pool):
        self._pool = pool

    def getconn(self, *a, **k):
        conn = self._pool.getconn(*a, **k)
        conn.set_session(readonly=True)
        return conn

    def __getattr__(self, name):
        return getattr(self._pool, name)


def block_writes() -> None:
    def blocker(name, result):
        def _blocked(*a, **k):
            BLOCKED.append(name)
            return result() if callable(result) else result
        return _blocked

    db.execute = blocker("execute", 0)
    db.execute_returning = blocker("execute_returning", list)
    db.executemany_values = blocker("executemany_values", 0)       # insert_rows / upsert_rows go through it
    db.call_function = blocker("call_function", None)

    @contextlib.contextmanager
    def _no_connection():
        BLOCKED.append("connection")
        raise RuntimeError("dry run: database writes are blocked")
        yield

    db.connection = _no_connection
    real_get_pool = db.get_pool

    def _get_pool():
        pool = real_get_pool()
        return None if pool is None else _ReadOnlyPool(pool)

    db.get_pool = _get_pool


def run_stage1(live: bool) -> str:
    from utils.dore_options_scan import compute_dore_technical_plans
    result = compute_dore_technical_plans()
    plans = result.get("technical_plans", [])
    if live:                                   # what the scheduler does after Stage 1
        from utils.dore_gate_stats import record_gate_rejections
        from utils.scan_state import save_snapshot
        if not save_snapshot("dore_technical_plans", payload=result, row_count=len(plans), status="completed"):
            raise RuntimeError("Stage 1 computed but its snapshot was not saved")
        record_gate_rejections(result.get("rejections"))
    return f"{len(plans)} technical plan(s)"


def run_stage2(live: bool) -> str:
    from utils.dore_live_state import refresh_dore_live_state
    result = refresh_dore_live_state()
    rows = (result or {}).get("live_state", [])
    if live:
        from utils.scan_state import save_snapshot
        if not save_snapshot("dore_live_state", payload=result, row_count=len(rows), status="completed"):
            raise RuntimeError("Stage 2 ran but its snapshot was not saved")
    return f"{len(rows)} live row(s)"


def main(argv=None, ask=input) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["1", "2", "both"])
    ap.add_argument("--live-write", action="store_true", help="allow database writes (asks for confirmation)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    stages = ["1", "2"] if args.stage == "both" else [args.stage]
    mode = "LIVE WRITE" if args.live_write else "DRY RUN (no database writes)"
    print(f"DORE manual run | stage(s): {', '.join(stages)} | database: {database_label()} | mode: {mode}")
    if args.live_write:
        if "2" in stages:
            print("WARNING: a live Stage 2 updates OPEN DORE plans, and can close expired or timed-out ones.")
        if ask("Type LIVE to write to this database: ").strip() != "LIVE":
            print("Not confirmed. Nothing was run.")
            return 2
    else:
        block_writes()

    status = 0
    for stage in stages:
        started = datetime.now()
        try:
            outcome = (run_stage1 if stage == "1" else run_stage2)(args.live_write)
        except Exception:
            logger.exception("Stage %s failed", stage)
            outcome, status = "FAILED (see traceback; in a dry run a stage may need writes to complete)", 1
        logger.info("stage=%s mode=%s database=%s seconds=%.1f outcome=%s", stage, mode, database_label(),
                    (datetime.now() - started).total_seconds(), outcome)
        print(f"Stage {stage}: {outcome}")
        if status:
            break
    if not args.live_write:
        print(f"Dry run: {len(BLOCKED)} database write(s) blocked. Results above were not saved.")
    return status


if __name__ == "__main__":
    sys.exit(main())
