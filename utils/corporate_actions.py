"""
corporate_actions.py -- split / bonus adjustment of OPEN portfolio positions.

Why
---
portfolio_positions stores qty and entry_price (and initial_stop) as of the buy.
After a split or bonus the market price is re-based but the stored position is
not, so unrealized P&L, R-multiples and the stop/catastrophic-stop checks in
utils.portfolio_engine compare a post-event price to a pre-event entry (a 1:1
bonus shows as a -50% loss and can trigger a false EXIT).

What it does
------------
For each OPEN position it finds splits/bonus issues whose ex-date is AFTER the
position's entry_date (and not after today) and not yet applied, and rescales:
    qty           *= factor
    entry_price   /= factor
    initial_stop  /= factor        (when set)
so cost basis (qty * entry) is preserved. A bonus of a:b (a new per b held) is
a split factor of (a+b)/b; Yahoo reports bonus issues as splits, so one data
source covers both. A reverse split has factor < 1.

Idempotency: every applied (position, ex_date) is written to
portfolio_corporate_actions (UNIQUE(position_id, ex_date)) in the SAME
transaction as the position update, so re-running never double-applies.

Known limits (see the PR notes): entry_price is numeric(12,2), so entry/factor is
rounded to paise; fractional shares from a reverse split are kept as a fraction
(numeric(14,4)) rather than cashed out.
"""
from __future__ import annotations

import logging
import math
from datetime import date, datetime
from typing import Callable, Optional

logger = logging.getLogger(__name__)

MIN_FACTOR_DELTA = 0.01          # ignore ratios within 1% of 1.0 (data noise)

DDL = """
CREATE TABLE IF NOT EXISTS portfolio_corporate_actions (
    id            bigserial     PRIMARY KEY,
    position_id   bigint        NOT NULL,
    symbol        text          NOT NULL,
    ex_date       date          NOT NULL,
    factor        numeric(14,6) NOT NULL,
    old_qty       numeric(14,4) NOT NULL,
    new_qty       numeric(14,4) NOT NULL,
    old_entry     numeric(12,2) NOT NULL,
    new_entry     numeric(12,2) NOT NULL,
    old_stop      numeric(12,2),
    new_stop      numeric(12,2),
    applied_at    timestamptz   NOT NULL DEFAULT now(),
    UNIQUE (position_id, ex_date)
);
"""


# ── pure logic ──────────────────────────────────────────────────────────────

def _to_date(v) -> Optional[date]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return datetime.fromisoformat(str(v)[:10]).date()
    except Exception:
        return None


def _num(v) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def plan_adjustment(pos: dict, splits: dict, today: date, applied: "set | None" = None) -> Optional[dict]:
    """Pure. `splits` is {ex_date: factor}. Returns None when nothing applies,
    else {"position_id", "symbol", "events": [(ex_date, factor), ...], "factor",
    "old_*", "new_*"}. One event per ex-date, applied in date order."""
    applied = applied or set()
    entry_date = _to_date(pos.get("entry_date"))
    qty, entry = _num(pos.get("qty")), _num(pos.get("entry_price"))
    if entry_date is None or not qty or not entry or qty <= 0 or entry <= 0:
        return None

    events = []
    for ex, f in sorted((_to_date(k), _num(v)) for k, v in (splits or {}).items()):
        if ex is None or f is None or f <= 0:
            continue
        if not (entry_date < ex <= today) or ex in applied:
            continue
        if abs(f - 1.0) < MIN_FACTOR_DELTA:
            continue
        events.append((ex, f))
    if not events:
        return None

    factor = 1.0
    for _, f in events:
        factor *= f
    stop = _num(pos.get("initial_stop"))
    return {
        "position_id": pos.get("id"),
        "symbol": str(pos.get("symbol", "")).upper(),
        "events": events,
        "factor": factor,
        "old_qty": qty,   "new_qty": round(qty * factor, 4),
        "old_entry": entry, "new_entry": round(entry / factor, 2),
        "old_stop": stop,
        "new_stop": round(stop / factor, 2) if stop else stop,
    }


# ── data source ─────────────────────────────────────────────────────────────

_SPLIT_CACHE: dict = {}          # symbol -> (date fetched, {ex_date: factor})


def fetch_splits(symbol: str) -> dict:
    """{ex_date: factor} from Yahoo (bonus issues are reported as splits).
    Cached per symbol per day. Raises on network failure so the caller can
    distinguish 'no splits' from 'could not check'."""
    sym = str(symbol).upper().replace(".NS", "").strip()
    today = date.today()
    hit = _SPLIT_CACHE.get(sym)
    if hit and hit[0] == today:
        return hit[1]
    import yfinance as yf
    s = yf.Ticker(f"{sym}.NS").splits
    out = {}
    if s is not None and len(s):
        for ts, v in s.items():
            d = ts.date() if hasattr(ts, "date") else _to_date(ts)
            if d is not None and _num(v):
                out[d] = float(v)
    _SPLIT_CACHE[sym] = (today, out)
    return out


# ── persistence ─────────────────────────────────────────────────────────────

_ddl_done = False


def _ensure_table() -> None:
    global _ddl_done
    if _ddl_done:
        return
    from utils import db
    db.execute(DDL)
    _ddl_done = True


def _load_open_positions() -> list:
    from utils import db
    return db.fetch_all("SELECT * FROM portfolio_positions WHERE status = 'OPEN'") or []


def _load_applied() -> dict:
    """{position_id: {ex_date, ...}}"""
    from utils import db
    out: dict = {}
    for r in db.fetch_all("SELECT position_id, ex_date FROM portfolio_corporate_actions") or []:
        out.setdefault(r["position_id"], set()).add(_to_date(r["ex_date"]))
    return out


def _apply_plan(plan: dict) -> bool:
    """Log every event and update the position in ONE transaction. Returns False
    (and changes nothing) if any event was already logged, i.e. another process
    got there first."""
    from utils import db
    note = " | ".join(f"{ex.isoformat()} x{f:g}" for ex, f in plan["events"])
    with db.connection() as conn:
        cur = conn.cursor()
        # Spread the combined change over the events so each logged row is
        # internally consistent (old->new per event).
        q, e, st = plan["old_qty"], plan["old_entry"], plan["old_stop"]
        for ex, f in plan["events"]:
            nq, ne = round(q * f, 4), round(e / f, 2)
            ns = round(st / f, 2) if st else st
            cur.execute(
                "INSERT INTO portfolio_corporate_actions "
                "(position_id, symbol, ex_date, factor, old_qty, new_qty, old_entry, new_entry, old_stop, new_stop) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (position_id, ex_date) DO NOTHING",
                (plan["position_id"], plan["symbol"], ex, f, q, nq, e, ne, st, ns),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return False
            q, e, st = nq, ne, ns
        cur.execute(
            "UPDATE portfolio_positions SET qty=%s, entry_price=%s, initial_stop=%s, "
            "notes = COALESCE(notes,'') || %s WHERE id=%s AND status='OPEN'",
            (q, e, st, f" [corp-action adj: {note}]", plan["position_id"]),
        )
        if cur.rowcount == 0:
            conn.rollback()
            return False
    return True


# ── orchestration ───────────────────────────────────────────────────────────

_last_sync: Optional[date] = None


def sync_portfolio_corporate_actions(today: "date | None" = None, force: bool = False,
                                      fetch: Callable = fetch_splits) -> list:
    """Adjust every OPEN position for splits/bonuses it has not yet absorbed.
    At most once per day per process unless force=True. Never raises: a failed
    lookup for one symbol leaves that position untouched and is retried on the
    next run. Returns the list of applied plans."""
    global _last_sync
    today = today or date.today()
    if not force and _last_sync == today:
        return []
    applied_plans: list = []
    try:
        _ensure_table()
        positions = _load_open_positions()
        done = _load_applied()
        failed = 0
        cache: dict = {}
        for pos in positions:
            sym = str(pos.get("symbol", "")).upper()
            if not sym:
                continue
            try:
                if sym not in cache:
                    cache[sym] = fetch(sym)
                plan = plan_adjustment(pos, cache[sym], today, done.get(pos.get("id")))
                if plan and _apply_plan(plan):
                    applied_plans.append(plan)
                    logger.warning(
                        "[corp-actions] %s: %s -> qty %.4g->%.4g entry %.2f->%.2f",
                        sym, plan["events"], plan["old_qty"], plan["new_qty"],
                        plan["old_entry"], plan["new_entry"])
            except Exception:
                failed += 1
                logger.exception("[corp-actions] %s: adjustment failed (position left unchanged)", sym)
        if not failed:          # retry later today if any lookup failed
            _last_sync = today
    except Exception:
        logger.exception("[corp-actions] sync aborted")
    return applied_plans
