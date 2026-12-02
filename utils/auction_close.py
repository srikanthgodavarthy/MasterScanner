"""
auction_close.py -- decide when a CAS stock's daily bar holds the OFFICIAL
(closing-auction) close, and remember it for the rest of the day.

Problem (follow-up to utils/market_session.py)
----------------------------------------------
From 15:15 (CAS-v1) / 15:30 (CAS-v2) a CAS stock's last price is frozen; its
official close is only printed by the closing auction. The live patch used to
write whatever the vendor returned as `close`, then keep re-patching on a
timer. Nothing distinguished "frozen pre-auction LTP" from "auction close", so
the daily bar (and the cache it is persisted to) could keep the pre-auction
price.

Rule implemented here (pure; no I/O)
------------------------------------
  * Only CAS stocks are managed. Non-CAS stocks keep the existing behaviour.
  * Before CLOSE_FINAL the bar is NOT final.
  * At/after CLOSE_FINAL a bar is final when
      - the quote carries a last-trade time and that trade happened at/after
        continuous trading ended for CAS stocks  -> source "auction"
      - the quote carries no last-trade time      -> source "ltp_post_cas"
        (unverified: we only know the auction window is over)
      - nothing traded post-CTS but AUCTION_GRACE has elapsed since the
        auction window ended (illiquid stock, no auction print)
                                                  -> source "ltp_no_auction"
    otherwise it stays non-final and is re-fetched next cycle.
  * A final bar is remembered (process-level) so later cycles neither
    re-fetch it nor overwrite it with a stray later quote.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional, Tuple

from utils import market_session as ms

AUCTION_GRACE = timedelta(minutes=5)

_FINAL: dict = {}          # symbol -> {"date": date, "source": str}


def classify_quote(quote: dict, now: datetime, is_cas: bool) -> Tuple[bool, str]:
    """-> (is_final_official_close, source_label)."""
    ph = ms.phase(now, is_cas)
    if not is_cas:
        return False, "non_cas"
    if ph == "CAS":
        return False, "frozen"
    if ph != "CLOSE_FINAL":
        return False, "intraday"

    sched = ms.schedule_for(now.date())
    ltt: Optional[datetime] = (quote or {}).get("ltt")
    if ltt is None:
        return True, "ltp_post_cas"
    if ltt.time() >= sched.cts_end_cas:
        return True, "auction"
    # No post-CTS trade seen yet. Wait a little; then accept the last price.
    if sched.cas_end is not None:
        deadline = datetime.combine(now.date(), sched.cas_end, tzinfo=now.tzinfo) + AUCTION_GRACE
        if now >= deadline:
            return True, "ltp_no_auction"
    return False, "pre_auction_ltp"


def mark_final(symbol: str, d: date, source: str) -> None:
    _FINAL[str(symbol)] = {"date": d, "source": source}


def is_final(symbol: str, d: date) -> bool:
    rec = _FINAL.get(str(symbol))
    return bool(rec and rec["date"] == d)


def close_source(symbol: str, d: date) -> Optional[str]:
    rec = _FINAL.get(str(symbol))
    return rec["source"] if rec and rec["date"] == d else None


def apply_to_live_quotes(live: dict, now: datetime, universe: "frozenset | None" = None) -> dict:
    """Annotate/guard a {symbol: quote} map from the live-price fetch.

    * final CAS quotes get close_source set, their OHLC made consistent
      (the auction print can sit outside the continuous-session high/low),
      and are remembered via mark_final();
    * quotes for symbols already final today are dropped, so a later stray
      quote cannot overwrite the auction close;
    * everything else passes through, tagged with its source label.
    Returns a NEW dict; input quotes are copied, not mutated."""
    out: dict = {}
    today = now.date()
    for sym, q in (live or {}).items():
        if is_final(sym, today):
            continue
        q = dict(q)
        qd = q.get("date")
        try:
            qd = qd.date() if hasattr(qd, "date") else qd
        except Exception:
            qd = None
        if qd != today:
            # The vendor returned an older bar (no quote for today yet): never
            # classify or lock that as today's close.
            q["close_source"] = "stale_bar"
            out[sym] = q
            continue
        cas = ms.is_cas_stock(sym, universe)
        final, src = classify_quote(q, now, cas)
        q["close_source"] = src
        if final:
            c = q.get("close")
            if c is not None and c > 0:
                if q.get("high") is not None:
                    q["high"] = max(q["high"], c)
                if q.get("low") is not None:
                    q["low"] = min(q["low"], c)
            mark_final(sym, today, src)
        out[sym] = q
    return out
