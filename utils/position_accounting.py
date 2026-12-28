"""utils/position_accounting.py -- what was actually filled. Manual entry (no broker link); FIFO; rupees.

Plans record what the app SAW. P&L on money traded comes only from the fills recorded here."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from utils import db
from utils.option_costs import COST_DEFAULTS

FILLS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS option_fills (
    id            bigserial PRIMARY KEY,
    position_key  text NOT NULL,
    label         text NOT NULL,
    side          text NOT NULL CHECK (side IN ('BUY', 'SELL')),
    qty           integer NOT NULL CHECK (qty > 0),
    price         numeric NOT NULL CHECK (price > 0),
    filled_at     timestamp NOT NULL
);
"""


def charges(side: str, qty: int, price: float, st=COST_DEFAULTS) -> float:
    """Charges on one executed order (each recorded fill is treated as one order)."""
    value = qty * price
    brokerage, exchange = st.brokerage_per_order, value * st.exchange_txn_pct / 100.0
    sebi = value * st.sebi_per_crore / 1e7
    tax = value * (st.stt_sell_pct if side == "SELL" else st.stamp_buy_pct) / 100.0
    return brokerage + exchange + sebi + (brokerage + exchange + sebi) * st.gst_pct / 100.0 + tax


def account(fills: list, bid: Optional[float] = None) -> dict:
    """FIFO position from fills in time order. `bid` marks the open quantity (what it could be sold for).
    Raises ValueError when a sell exceeds the quantity held (long options only)."""
    lots, realised, paid = [], 0.0, 0.0
    for f in sorted(fills, key=lambda f: f["filled_at"]):
        qty, price = int(f["qty"]), float(f["price"])
        paid += charges(f["side"], qty, price)
        if f["side"] == "BUY":
            lots.append([qty, price])
            continue
        if qty > sum(q for q, _ in lots):
            raise ValueError("Sell quantity exceeds the quantity held")
        while qty:
            take = min(qty, lots[0][0])
            realised += take * (price - lots[0][1])
            qty, lots[0][0] = qty - take, lots[0][0] - take
            if not lots[0][0]:
                lots.pop(0)
    held = sum(q for q, _ in lots)
    avg = sum(q * p for q, p in lots) / held if held else None
    unrealised = held * (bid - avg) - charges("SELL", held, bid) if held and bid else None
    return {"open_qty": held, "avg_price": avg, "realised_gross": round(realised, 2), "charges": round(paid, 2),
            "realised_net": round(realised - paid, 2),
            "unrealised_net": None if unrealised is None else round(unrealised, 2)}


def load_fills() -> list:
    rows = db.fetch_all("SELECT * FROM option_fills ORDER BY filled_at, id")
    return [dict(r, price=float(r["price"])) for r in rows]


def by_position(fills: list) -> dict:
    out: dict = {}
    for f in fills:
        out.setdefault(f["position_key"], []).append(f)
    return out


def record_fill(key: str, label: str, side: str, qty: int, price: float, at: datetime) -> None:
    new = {"side": side, "qty": qty, "price": price, "filled_at": at}
    account(by_position(load_fills()).get(key, []) + [new])          # reject an impossible sell before writing
    db.execute("INSERT INTO option_fills (position_key, label, side, qty, price, filled_at) "
               "VALUES (%s, %s, %s, %s, %s, %s)", (key, label, side, int(qty), float(price), at))
