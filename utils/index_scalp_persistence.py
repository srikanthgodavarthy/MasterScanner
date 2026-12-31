"""utils/index_scalp_persistence.py -- trade-plan persistence for the Index Scalp lane, following DORE Options.

* The first sighting of an entry window locks strike, entry ask and levels (one row per index / direction /
  window / expiry). One OPEN plan per index and direction.
* Exits follow the INDEX levels on completed 5-minute bars: stop, T2 or the time stop close a plan; T1 is a
  sticky milestone, not an exit (as in DORE) -- except when the plan has no T2 (opposing FVG), where T1 closes it.
  A bar touching stop and target counts as the stop.
* Nothing observed before the plan was first seen can trigger it. The bar already forming at that moment counts
  only by its CLOSE (its high / low may predate entry), so a touch-and-reverse inside the rest of that bar is
  missed. A stop found that way is scored at the close.
* Premiums are bids observed by the app, not fills. When no bid is seen within 10 minutes of the close, the
  exit price is the contract's last TRADE at the close time (1-minute candle), marked contract.exit_source =
  "candle" and never used as an observed bid in validation.
* Table: INDEX_SCALP_SCHEMA_SQL (run once on Neon). Without it the lane still works, without persistence.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

from utils import db
from utils import option_analytics as oa
from utils import option_validation as ov

logger = logging.getLogger(__name__)

TABLE = "index_scalp_plans"
INDEX_SCALP_SCHEMA_SQL = """
-- Index Scalp trade plans (timestamps are naive IST)
CREATE TABLE IF NOT EXISTS index_scalp_plans (
    plan_id        text PRIMARY KEY,
    index_name     text NOT NULL,
    direction      text NOT NULL,
    expiry         text,
    window_since   timestamp NOT NULL,
    time_stop      timestamp NOT NULL,
    seen_at        timestamp NOT NULL,
    contract       jsonb NOT NULL,
    levels         jsonb NOT NULL,
    status         text NOT NULL DEFAULT 'OPEN',
    t1_hit_at      timestamp,
    last_premium   numeric,
    closed_at      timestamp,
    closed_reason  text,
    exit_premium   numeric,
    result_r       numeric
);
CREATE INDEX IF NOT EXISTS index_scalp_plans_status ON index_scalp_plans (status, seen_at DESC);
"""
_BAR = timedelta(minutes=5)
_NUMERIC = ("last_premium", "exit_premium", "result_r")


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

    def load_closed(self, limit: int = 30) -> list:
        return self._rows(f"SELECT * FROM {TABLE} WHERE status = 'CLOSED' ORDER BY closed_at DESC LIMIT %s", (limit,))

    def fill_exit(self, plan_id: str, premium: float, contract: dict) -> None:
        """Fill a MISSING exit price of a closed plan; a recorded one is never overwritten."""
        from psycopg2.extras import Json
        db.execute(f"UPDATE {TABLE} SET exit_premium = %s, contract = %s "
                   f"WHERE plan_id = %s AND status = 'CLOSED' AND exit_premium IS NULL",
                   [premium, Json(db.json_safe(contract)), plan_id])

    def get(self, plan_id: str) -> Optional[dict]:
        rows = self._rows(f"SELECT * FROM {TABLE} WHERE plan_id = %s", (plan_id,))
        return rows[0] if rows else None

    def mint(self, row: dict) -> None:
        """Insert once: a second process or a later tick never overwrites the locked entry."""
        from psycopg2.extras import Json
        values = [Json(db.json_safe(v)) if isinstance(v, dict) else v for v in row.values()]
        db.execute(f"INSERT INTO {TABLE} ({', '.join(row)}) VALUES ({', '.join(['%s'] * len(row))}) "
                   f"ON CONFLICT (plan_id) DO NOTHING", values)

    def update(self, plan_id: str, fields: dict) -> None:
        """Only OPEN plans change, so a closed outcome is final."""
        from psycopg2.extras import Json
        sets = ", ".join(f"{k} = %s" for k in fields)
        db.execute(f"UPDATE {TABLE} SET {sets} WHERE plan_id = %s AND status = 'OPEN'",
                   [*[Json(db.json_safe(v)) if isinstance(v, dict) else v for v in fields.values()], plan_id])


def default_store() -> Optional[DbStore]:
    return DbStore() if db.is_available() else None


def plan_id(index: str, direction: str, since, expiry) -> str:
    return f"{index}|{direction}|{since:%Y%m%d%H%M}|{expiry}"


def bid_for(chain_rows: list, strike: float, direction: str) -> Optional[float]:
    leg = "call_options" if direction == "CE" else "put_options"
    for row in chain_rows or []:
        try:
            if float(row.get("strike_price")) == float(strike):
                bid = float(((row.get(leg) or {}).get("market_data") or {}).get("bid_price"))
                return bid if bid > 0 else None
        except (TypeError, ValueError):
            continue
    return None


def candle_price(instrument_key: Optional[str], at: datetime) -> Optional[float]:
    """Last traded price of the contract in the 5 minutes up to `at`, from today's 1-minute candles (today's
    session only, so an older plan cannot be priced). None on any failure."""
    if not instrument_key:
        return None
    try:
        from utils import upstox_client as uc
        bars = uc._fetch_intraday_candles(instrument_key, unit="minutes", interval="1")
        if bars.empty:
            return None
        end = pd.Timestamp(at)
        sel = bars[(bars.index >= end - _BAR) & (bars.index < end)].sort_index()
        px = float(sel["close"].iloc[-1]) if not sel.empty else 0.0
        return px if px > 0 else None
    except Exception:                                           # noqa: BLE001 -- a price is optional
        logger.warning("[index_scalp] no candle price for %s", instrument_key, exc_info=True)
        return None


_LIVE: dict = {}                       # {clock minute: {instrument_key: quote}} -- one batch call for all indices
LIVE_QUOTE_MAX_AGE_S = 120


def live_index_price(index: str, now: datetime) -> Optional[float]:
    """The index's current price, or None when there is no fresh quote (exits then rest on the 5m bars)."""
    try:
        from utils import upstox_client as uc
        from utils.stock_scalp import quote_is_fresh
        minute = now.replace(second=0, microsecond=0)
        if minute not in _LIVE:
            _LIVE.clear()
            _LIVE[minute] = uc._fetch_quotes_batch(list(uc._INDEX_INSTRUMENT_KEYS.values()))
        q = _LIVE[minute].get(uc._INDEX_INSTRUMENT_KEYS.get(index.upper()))
        if not quote_is_fresh(q, now, LIVE_QUOTE_MAX_AGE_S):
            logger.info("[index_scalp] %s no fresh live quote for the exit check", index)
            return None
        px = float(q.get("last_price") or 0)
        return px if px > 0 else None
    except Exception:                                           # noqa: BLE001 -- bars still cover exits
        logger.warning("[index_scalp] %s live quote failed", index, exc_info=True)
        return None


def advance(plan: dict, bars: pd.DataFrame, now: datetime, live_px: Optional[float] = None) -> dict:
    """Changes to an OPEN plan given the index bars completed by `now`. Recomputed from the entry each time, so a
    missed refresh or a restart cannot skip a stop or target (the first, partly pre-entry bar is read by its
    close only)."""
    seen = pd.Timestamp(plan["seen_at"])
    start = seen.floor("5min")
    deadline = pd.Timestamp(plan["time_stop"])
    lv = plan["levels"]["index"]
    ce = plan["direction"] == "CE"
    if bars is None or bars.empty:
        sel = pd.DataFrame()
    else:
        sel = bars[(bars.index >= start) & (bars.index + _BAR <= deadline) & (bars.index + _BAR <= now)].sort_index()

    def closed(reason, index_px, at):
        r = None
        risk = lv.get("stop_dist") or lv.get("stop_pts")          # older plans have only the rounded figure
        if index_px is not None and risk:
            r = round((index_px - lv["ref"]) * (1 if ce else -1) / risk, 2)
        return {"status": "CLOSED", "closed_reason": reason, "closed_at": pd.Timestamp(at).to_pydatetime(),
                "t1_hit_at": t1, "result_r": r}

    t1 = plan.get("t1_hit_at")
    for ts, b in sel.iterrows():
        hi, lo, end = float(b["high"]), float(b["low"]), (ts + _BAR).to_pydatetime()
        partial = ts < seen                                 # opened before entry: only the close is after it
        if partial:
            hi = lo = float(b["close"])
        # [2026-12-31] after T1 the stop is the entry level, for bars that opened at/after the T1 time
        be = t1 is not None and ts >= pd.Timestamp(t1)
        stop = lv["ref"] if be else lv["stop"]
        if (lo <= stop) if ce else (hi >= stop):
            return closed("BREAKEVEN" if be else "SL", lo if partial else stop, end)
        if t1 is None and ((hi >= lv["t1"]) if ce else (lo <= lv["t1"])):
            t1 = end
        if lv.get("t2") is None:
            if t1 is not None:
                return closed("T1", lv["t1"], end)
        elif (hi >= lv["t2"]) if ce else (lo <= lv["t2"]):
            return closed("T2", lv["t2"], end)
    # the price right now, so a hit is not left until its 5-minute bar closes
    if live_px is not None and seen <= pd.Timestamp(now) < deadline:
        sign = 1 if ce else -1
        stop = lv["ref"] if t1 is not None else lv["stop"]
        if sign * (live_px - stop) <= 0:
            return closed("BREAKEVEN" if t1 is not None else "SL", live_px, now)
        if t1 is None and sign * (live_px - lv["t1"]) >= 0:
            t1 = now
        if lv.get("t2") is None:
            if t1 is not None:
                return closed("T1", lv["t1"], now)
        elif sign * (live_px - lv["t2"]) >= 0:
            return closed("T2", live_px, now)
    if now >= deadline:
        complete = not sel.empty and sel.index[-1] + _BAR >= deadline.floor("5min")
        stale = now >= deadline + timedelta(minutes=30) and (not sel.empty or now.date() > deadline.date())
        if complete or stale:
            return closed("TIME", float(sel["close"].iloc[-1]) if not sel.empty else None, deadline)
    return {"t1_hit_at": t1}


def _live_greeks(plan: dict, premium: float, bars: pd.DataFrame, now: datetime) -> Optional[dict]:
    """Greeks at the latest index close and bid, for portfolio exposure."""
    if bars is None or bars.empty:
        return None
    spot, strike = float(bars["close"].iloc[-1]), float(plan["contract"]["strike"])
    years, is_call = oa.years_to_expiry(plan.get("expiry"), now), plan["direction"] == "CE"
    iv = oa.implied_vol(premium, spot, strike, years, is_call) if years else None
    return {**oa.bs_greeks(spot, strike, years, iv, is_call), "spot": spot} if iv else None


def sync_index(index: str, res: dict, bars: pd.DataFrame, chain_rows: list, load_chain, now: datetime,
               store, price_at=None, settings=None, live_at=None) -> dict:
    """Advance this index's open plans, then reconcile the fresh signal with what is stored."""
    from utils.index_scalp import DEFAULT_SETTINGS, anchor_entry
    price_at, settings = price_at or candle_price, settings or DEFAULT_SETTINGS

    live_at = live_at or live_index_price
    still_open = []
    for plan in [p for p in store.load_open() if p["index_name"] == index]:
        if not chain_rows:
            try:
                chain_rows = load_chain()[0]
            except Exception:                                   # noqa: BLE001 -- exits do not need the chain
                logger.warning("[index_scalp] %s chain unavailable for open plan", index)
        change = advance(plan, bars, now, live_at(index, now))
        same_expiry = not res.get("expiry") or res["expiry"] == plan["expiry"]
        bid = bid_for(chain_rows, plan["contract"]["strike"], plan["direction"]) if same_expiry else None
        if change.get("status") == "CLOSED":
            prompt = now - change["closed_at"] <= timedelta(minutes=10)
            px, source = (bid, "bid") if prompt and bid is not None else (None, "candle")
            if px is None:
                px = price_at(plan["contract"].get("instrument_key"), change["closed_at"])
            change["exit_premium"] = px
            if px is not None:
                change["contract"] = {**plan["contract"], "exit_source": source}
        else:
            still_open.append(plan)
        if bid is not None:
            change["last_premium"] = bid
            if bars is not None and not bars.empty and change.get("status") != "CLOSED":
                row = ov.scalp_forecast(plan, float(bars["close"].iloc[-1]), bid, now)
                if row:                                              # at most one sample per 5 minutes
                    ov.log("scalp_forecast", f"{plan['plan_id']}|{now.hour:02d}{now.minute // 5 * 5:02d}", now, row)
            live = _live_greeks(plan, bid, bars, now)
            if live and change.get("status") != "CLOSED":
                change["contract"] = {**plan["contract"], "live": live}
        store.update(plan["plan_id"], change)

    # today's closed plans still without an exit price (e.g. the candle fetch was refused): try again
    for p in store.load_closed(30):
        if p["index_name"] == index and p.get("exit_premium") is None and p["closed_at"].date() == now.date():
            px = price_at(p["contract"].get("instrument_key"), p["closed_at"])
            if px is not None:
                store.fill_exit(p["plan_id"], px, {**p["contract"], "exit_source": "candle"})

    if res.get("status") != "SIGNAL":
        return res
    pid = plan_id(index, res["direction"], res["since"], res.get("expiry"))
    stored = store.get(pid)
    if stored and stored["status"] == "CLOSED":
        res.update(status="NO_SIGNAL", reason=(f"This window's trade already closed ({stored['closed_reason']} "
                                               f"at {stored['closed_at']:%H:%M})"))
        return res
    other = next((p for p in still_open if p["direction"] == res["direction"] and p["plan_id"] != pid), None)
    if other and not stored:
        res.update(status="NO_SIGNAL", reason=(f"A {other['direction']} trade from {other['seen_at']:%H:%M} is "
                                               f"still open (see Open Scalp Trades)"))
        return res
    anchors = {}
    if stored:
        anchors[(index, res["since"], res["direction"], res.get("expiry"))] = {
            "contract": stored["contract"], "levels": stored["levels"], "seen_at": stored["seen_at"],
            "time_stop": stored["time_stop"]}
    anchor_entry(res, chain_rows, now, anchors, settings)
    if not stored:
        store.mint({
            "plan_id": pid, "index_name": index, "direction": res["direction"], "expiry": res.get("expiry"),
            "window_since": pd.Timestamp(res["since"]).to_pydatetime(),
            "time_stop": pd.Timestamp(res["time_stop"]).to_pydatetime(), "seen_at": now,
            "contract": res["contract"], "levels": res["levels"], "last_premium": res.get("current_premium"),
        })
    return res
