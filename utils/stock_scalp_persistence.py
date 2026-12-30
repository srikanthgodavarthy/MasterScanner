"""utils/stock_scalp_persistence.py -- storage for Stock Scalp PAPER trades (table stock_scalp_plans).
Separate from index_scalp_plans and dore_options_plans. Timestamps are naive IST."""
from __future__ import annotations

from typing import Optional

from utils import db

TABLE = "stock_scalp_plans"
STOCK_SCALP_SCHEMA_SQL = """
-- Stock Scalp paper trades (timestamps are naive IST)
CREATE TABLE IF NOT EXISTS stock_scalp_plans (
    plan_id         text PRIMARY KEY,          -- symbol|direction|window|expiry
    symbol          text NOT NULL,
    underlying_key  text NOT NULL,
    option_key      text NOT NULL,
    direction       text NOT NULL,             -- CE | PE
    expiry          text NOT NULL,
    strike          numeric NOT NULL,
    signal_at       timestamp NOT NULL,
    seen_at         timestamp NOT NULL,
    time_stop       timestamp NOT NULL,
    lot_size        integer NOT NULL,
    lots            integer NOT NULL,
    qty             integer NOT NULL,
    entry_premium   numeric NOT NULL,
    stop_premium    numeric NOT NULL,
    t1_premium      numeric NOT NULL,
    t2_premium      numeric,
    risk_amount     numeric NOT NULL,          -- planned loss at the stop, incl. costs
    delta           numeric,
    gamma           numeric,
    iv              numeric,
    underlying      jsonb NOT NULL,            -- entry / stop / T1 / T2 / ATR / VWAP / FVG
    meta            jsonb NOT NULL,            -- votes, R:R, filters, data quality
    status          text NOT NULL DEFAULT 'OPEN',
    t1_hit_at       timestamp,
    last_premium    numeric,
    last_quote_at   timestamp,
    closed_at       timestamp,
    closed_reason   text,
    exit_premium    numeric,
    gross_pnl       numeric,
    net_pnl         numeric
);
CREATE INDEX IF NOT EXISTS stock_scalp_plans_status ON stock_scalp_plans (status, seen_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS stock_scalp_one_open_per_symbol
    ON stock_scalp_plans (symbol) WHERE status = 'OPEN';
"""

_NUMERIC = ("strike", "entry_premium", "stop_premium", "t1_premium", "t2_premium", "risk_amount", "delta",
            "gamma", "iv", "last_premium", "exit_premium", "gross_pnl", "net_pnl")


class DbStore:
    def _rows(self, query, params=()):
        rows = db.fetch_all(query, params)
        for r in rows:
            for k in _NUMERIC:
                if r.get(k) is not None:
                    r[k] = float(r[k])
        return rows

    def load_open(self) -> list:
        return self._rows(f"SELECT * FROM {TABLE} WHERE status = 'OPEN' ORDER BY seen_at")

    def load_closed(self, limit: int = 100) -> list:
        return self._rows(f"SELECT * FROM {TABLE} WHERE status = 'CLOSED' ORDER BY closed_at DESC LIMIT %s",
                          (limit,))

    def closed_on(self, day) -> list:
        return self._rows(f"SELECT * FROM {TABLE} WHERE status = 'CLOSED' AND closed_at::date = %s", (day,))

    def exists(self, plan_id: str) -> bool:
        return bool(db.fetch_all(f"SELECT 1 AS x FROM {TABLE} WHERE plan_id = %s", (plan_id,)))

    def mint(self, row: dict) -> bool:
        """Insert once. Either unique constraint (same window, or an open plan on the symbol) makes it a no-op."""
        from psycopg2.extras import Json
        values = [Json(db.json_safe(v)) if isinstance(v, dict) else v for v in row.values()]
        return db.execute(f"INSERT INTO {TABLE} ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))}) "
                          f"ON CONFLICT DO NOTHING", values) == 1

    def update(self, plan_id: str, fields: dict) -> None:
        """Only OPEN plans change, so a closed outcome is final."""
        from psycopg2.extras import Json
        fields = {k: Json(db.json_safe(v)) if isinstance(v, dict) else v for k, v in fields.items()}
        sets = ", ".join(f"{k} = %s" for k in fields)
        db.execute(f"UPDATE {TABLE} SET {sets} WHERE plan_id = %s AND status = 'OPEN'",
                   [*fields.values(), plan_id])


def default_store() -> Optional[DbStore]:
    return DbStore() if db.is_available() else None


def performance(closed: list) -> dict:
    """Summary of closed plans. Unpriced exits are counted apart and never enter P&L."""
    priced = [p for p in closed if p.get("net_pnl") is not None]
    wins = [p["net_pnl"] for p in priced if p["net_pnl"] > 0]
    losses = [p["net_pnl"] for p in priced if p["net_pnl"] <= 0]
    lost = -sum(losses)
    return {
        "closed": len(closed), "priced": len(priced), "unpriced": len(closed) - len(priced),
        "wins": len(wins), "losses": len(losses),
        "win_rate": round(100.0 * len(wins) / len(priced), 1) if priced else None,
        "gross_pnl": round(sum(p["gross_pnl"] for p in priced), 2),
        "net_pnl": round(sum(wins) + sum(losses), 2),
        "profit_factor": round(sum(wins) / lost, 2) if lost > 0 else None,
    }
