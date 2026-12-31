"""
Shadow log for the 1-minute reversal detector. Records each WATCH and confirmed SIGNAL next to what the live
5-minute engine was showing at that moment. LOG ONLY: it reads the live results and never writes to them.
Score the log with scripts/reversal_shadow_report.py.

Runs on its own daemon thread at bulk Upstox priority, so it cannot delay the panel or outrank live calls.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime, timedelta
from typing import Callable, Optional

import pandas as pd

from utils import db
from utils import index_scalp as sc
from utils import index_scalp_reversal as rev

logger = logging.getLogger(__name__)

TABLE = "index_scalp_reversal_shadow"
SHADOW_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    event_id    text PRIMARY KEY,
    index_name  text NOT NULL,
    kind        text NOT NULL,          -- 'watch' or 'signal'
    direction   text NOT NULL,
    since       timestamp NOT NULL,
    logged_at   timestamp NOT NULL,     -- when it was first SEEN; score entries from here
    data        jsonb NOT NULL
);
"""

_running = threading.Lock()
_seen: set = set()
_db_warned = False


def _write(row: dict) -> None:
    """First sighting wins, across processes too."""
    from psycopg2.extras import Json
    db.execute(f"INSERT INTO {TABLE} ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))}) "
               "ON CONFLICT (event_id) DO NOTHING",
               [Json(db.json_safe(v)) if isinstance(v, dict) else v for v in row.values()])


def _loader(index: str, now: datetime) -> Callable:
    from utils import upstox_client as uc

    def _load(futures: bool) -> pd.DataFrame:
        key = uc.resolve_futures_instrument_key(index) if futures else uc._INDEX_INSTRUMENT_KEYS.get(index.upper())
        if not key:
            return pd.DataFrame()
        return rev.cached_bars(key, now, lambda: uc._fetch_intraday_candles(key, unit="minutes", interval="1"))
    _load.key = index
    return _load


def events(index: str, live: dict, res: dict, atr_5m: Optional[float], now: datetime, S) -> list:
    """Rows for one read. `live` is the live lane's result, read but never modified."""
    dr = live.get("direction_read") or {}
    showing = {"live_status": live.get("status"), "live_direction": live.get("direction"),
               "live_reason": live.get("reason"), "atr_5m": atr_5m,
               "in_entry_window": S.earliest_entry <= now.time() <= S.last_entry}
    found = []
    if res.get("watch"):
        opposite = sc.PE if res["watch"] == sc.CE else sc.CE
        found.append(("watch", res["watch"], res["watch_since"],
                      {"would_suppress": live.get("direction") == opposite}))
    sig = res.get("signal")
    if sig:
        stop = S.stop_atr * atr_5m if atr_5m else None
        found.append(("signal", sig["direction"], sig["since"], {
            "confirmed_at": sig["confirmed_at"], "close": sig["close"], "extreme": sig["extreme"],
            "number_today": sig["number"], "atr_1m": sig["atr_1m"], "stretch": sig["stretch"],
            "stretched": None if not atr_5m else sig["stretch"] > S.max_extension_atr * atr_5m,
            "stops_to_extreme": None if not stop else abs(sig["close"] - sig["extreme"]) / stop,
            "live_trend_since": live.get("since") or dr.get("since")}))
    return [{"event_id": f"{index}|{kind}|{direction}|{since:%Y%m%d%H%M}", "index_name": index, "kind": kind,
             "direction": direction, "since": pd.Timestamp(since).to_pydatetime(), "logged_at": now,
             "data": {**showing, **extra}} for kind, direction, since, extra in found]


def observe(index: str, live: dict, loader: Callable, now: datetime, S, write: Callable = _write) -> list:
    """Run the detector for one index and record anything new. Returns the new rows."""
    global _db_warned
    td = rev.completed_today(loader(False), now)
    if td.empty or now - (td.index[-1] + rev.MINUTE) > timedelta(minutes=3):
        return []
    session = rev._session(getattr(loader, "key", None), now.date(), rev.DEFAULT)
    with session.lock:
        res = session.update(td, lambda: rev.completed_today(loader(True), now), now)
    atr = (live.get("direction_read") or {}).get("atr")
    atr = float(atr) if atr and math.isfinite(atr) and atr > 0 else None
    new = [r for r in events(index, live, res, atr, now, S) if r["event_id"] not in _seen]
    for row in new:
        logger.info("[reversal_shadow] %s %s %s since %s | live %s %s | %s", index, row["kind"], row["direction"],
                    f"{row['since']:%H:%M}", row["data"]["live_status"], row["data"]["live_direction"],
                    {k: v for k, v in row["data"].items() if k in ("close", "extreme", "would_suppress")})
        try:
            write(row)
            _seen.add(row["event_id"])
        except Exception as exc:                                # noqa: BLE001 -- retried on the next read
            if not _db_warned:
                _db_warned = True
                logger.warning("[reversal_shadow] not saved (%s). Create %s with SHADOW_SCHEMA_SQL.", exc, TABLE)
    return new


def run(results: dict, now: datetime, S) -> None:
    cpu = time.thread_time()
    for index, live in results.items():
        try:
            observe(index, live, _loader(index, now), now, S)
        except Exception:                                       # noqa: BLE001
            logger.warning("[reversal_shadow] %s failed (non-fatal)", index, exc_info=True)
    logger.info("[reversal_shadow] pass used %.0f ms CPU", (time.thread_time() - cpu) * 1000.0)


def start(results: dict, now: datetime, S) -> Optional[threading.Thread]:
    """Fire one background pass; skipped while the previous one is still running."""
    if not db.is_available() or not _running.acquire(blocking=False):
        return None

    def _job(snapshot=dict(results)):
        try:
            run(snapshot, now, S)
        finally:
            _running.release()
    thread = threading.Thread(target=_job, name="reversal-shadow", daemon=True)
    thread.start()
    return thread
