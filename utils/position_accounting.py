"""utils/position_accounting.py -- what was actually filled. Manual entry (no broker link); FIFO; rupees.

position_id  the plan the fills belong to (DORE contract key / scalp plan id)
order_id     the broker order; its flat brokerage is charged ONCE and shared across its fills by quantity
fill_id      one execution; unique, so re-submitting the same fill cannot double count
Plans record what the app SAW. P&L on money traded comes only from the fills recorded here."""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Optional

from utils import db
from utils.option_costs import COST_DEFAULTS

FILLS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS option_trade_fills (
    fill_id      text PRIMARY KEY,
    order_id     text NOT NULL,
    position_id  text NOT NULL,
    label        text NOT NULL,
    side         text NOT NULL CHECK (side IN ('BUY', 'SELL')),
    qty          integer NOT NULL CHECK (qty > 0),
    price        numeric NOT NULL CHECK (price > 0),
    ref_price    numeric,
    filled_at    timestamp NOT NULL
);
CREATE INDEX IF NOT EXISTS option_trade_fills_position ON option_trade_fills (position_id, filled_at);
"""


def _percentage_charges(side: str, value: float, st) -> tuple:
    """(exchange + SEBI fees, STT or stamp duty) on a traded value."""
    fees = value * st.exchange_txn_pct / 100.0 + value * st.sebi_per_crore / 1e7
    tax = value * (st.stt_sell_pct if side == "SELL" else st.stamp_buy_pct) / 100.0
    return fees, tax


def charges(side: str, qty: int, price: float, st=COST_DEFAULTS, brokerage: Optional[float] = None) -> float:
    """Charges on `qty` units carrying `brokerage` (default: one whole order's). GST applies to brokerage and fees."""
    brokerage = st.brokerage_per_order if brokerage is None else brokerage
    fees, tax = _percentage_charges(side, qty * price, st)
    return brokerage + fees + (brokerage + fees) * st.gst_pct / 100.0 + tax


def allocate_charges(fills: list, st=COST_DEFAULTS) -> list:
    """Charges per fill, in the order given. Brokerage of an order is split across its fills by quantity."""
    order_qty: dict = {}
    for f in fills:
        order_qty[f["order_id"]] = order_qty.get(f["order_id"], 0) + int(f["qty"])
    return [charges(f["side"], int(f["qty"]), float(f["price"]), st,
                    st.brokerage_per_order * int(f["qty"]) / order_qty[f["order_id"]]) for f in fills]


def account(fills: list, bid: Optional[float] = None) -> dict:
    """FIFO position from fills in time order. `bid` marks the open quantity (what it could be sold for).
    Buy charges travel with their units: realised_net carries only the charges of what was sold.
    Raises ValueError when a sell exceeds the quantity held (long options only)."""
    fills = sorted(fills, key=lambda f: (f["filled_at"], f["side"] != "BUY"))     # same instant: buys first
    lots, realised, sold_costs, paid = [], 0.0, 0.0, 0.0
    for f, cost in zip(fills, allocate_charges(fills)):
        qty, price = int(f["qty"]), float(f["price"])
        paid += cost
        if f["side"] == "BUY":
            lots.append([qty, price, cost / qty])
            continue
        if qty > sum(lot[0] for lot in lots):
            raise ValueError("Sell quantity exceeds the quantity held")
        sold_costs += cost
        while qty:
            take = min(qty, lots[0][0])
            realised += take * (price - lots[0][1])
            sold_costs += take * lots[0][2]
            qty, lots[0][0] = qty - take, lots[0][0] - take
            if not lots[0][0]:
                lots.pop(0)
    held = sum(lot[0] for lot in lots)
    avg = sum(q * p for q, p, _ in lots) / held if held else None
    open_costs = sum(q * c for q, _, c in lots)
    unrealised = held * (bid - avg) - open_costs - charges("SELL", held, bid) if held and bid else None
    return {"open_qty": held, "avg_price": avg, "realised_gross": round(realised, 2), "charges": round(paid, 2),
            "realised_net": round(realised - sold_costs, 2), "open_charges": round(open_costs, 2),
            "unrealised_net": None if unrealised is None else round(unrealised, 2)}


def slippage_pct(fill: dict) -> Optional[float]:
    """Fill against the quote the app showed; positive = worse for the trader."""
    ref, price = fill.get("ref_price"), float(fill["price"])
    if not ref:
        return None
    return (price - float(ref)) / float(ref) * 100.0 * (1 if fill["side"] == "BUY" else -1)


def load_fills() -> list:
    rows = db.fetch_all("SELECT * FROM option_trade_fills ORDER BY filled_at, fill_id")
    return [dict(r, price=float(r["price"]), ref_price=None if r["ref_price"] is None else float(r["ref_price"]))
            for r in rows]


def by_position(fills: list) -> dict:
    out: dict = {}
    for f in fills:
        out.setdefault(f["position_id"], []).append(f)
    return out


def derived_fill_id(order_id: str, side: str, qty: int, price: float) -> str:
    """Used when the broker's trade id is not entered: an identical re-submission is then a duplicate."""
    raw = f"{order_id}|{side}|{int(qty)}|{float(price):.2f}"
    return "auto-" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def check_new_fill(existing: list, new: dict) -> str:
    """"duplicate" | "new". Raises ValueError for a conflicting id, an order spanning positions or sides,
    or a sell larger than the holding."""
    for f in existing:
        if f["fill_id"] == new["fill_id"]:
            same = all(f[k] == new[k] for k in ("order_id", "position_id", "side", "qty")) \
                and abs(f["price"] - new["price"]) < 1e-9
            if same:
                return "duplicate"
            raise ValueError(f"Fill id {new['fill_id']} already recorded with different details")
        if f["order_id"] == new["order_id"] and (f["position_id"], f["side"]) != (new["position_id"], new["side"]):
            raise ValueError("An order id belongs to one position and one side")
    account([f for f in existing if f["position_id"] == new["position_id"]] + [new])
    return "new"


def record_fill(position_id: str, label: str, side: str, qty: int, price: float, at: datetime,
                order_id: str, fill_id: str = "", ref_price: Optional[float] = None) -> bool:
    """True when stored, False when this exact fill was already recorded.

    Check and insert are ONE transaction holding advisory locks on the position, order and fill ids, so two
    concurrent submissions cannot both pass the duplicate or oversell checks. Safe to retry after any error."""
    from psycopg2.extras import RealDictCursor
    order_id = (order_id or "").strip()
    if not order_id:
        raise ValueError("Order id is required")
    new = {"fill_id": (fill_id or "").strip() or derived_fill_id(order_id, side, qty, price), "order_id": order_id,
           "position_id": position_id, "label": label, "side": side, "qty": int(qty), "price": float(price),
           "ref_price": ref_price, "filled_at": at}
    with db.connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        # sorted, so every writer takes the locks in the same order
        for key in sorted({f"fill:{new['fill_id']}", f"order:{order_id}", f"position:{position_id}"}):
            cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
        cur.execute("SELECT * FROM option_trade_fills WHERE position_id = %s OR order_id = %s OR fill_id = %s "
                    "ORDER BY filled_at, fill_id", (position_id, order_id, new["fill_id"]))
        existing = [dict(r, price=float(r["price"])) for r in cur.fetchall()]
        if check_new_fill(existing, new) == "duplicate":
            return False
        cur.execute(f"INSERT INTO option_trade_fills ({', '.join(new)}) VALUES ({', '.join(['%s'] * len(new))})",
                    list(new.values()))
    return True
