"""
market_session.py -- date-aware NSE/BSE equity session schedule, incl. the
Closing Auction Session (CAS).

Why this exists
---------------
Since 2026-08-03, stocks in the F&O list (CAS stocks) stop continuous trading
at 15:15; their official close comes from a closing auction (reference-price
transition 15:15-15:20, order entry 15:20-~15:30, matching to ~15:35).
Non-F&O stocks still trade to 15:30; stock/index F&O trade to 15:40.
During 15:15-15:35 a CAS stock's price is FROZEN, and the auction close can
differ materially from the last traded price. A scanner that treats the last
tick as the close, or keeps "scanning" a frozen stock, acts on stale data.

From 2026-12-07 (SEBI circular, Oct 2026) the rules change again: ALL stocks
trade continuously to 15:30, CAS shrinks to 15:30-15:40, F&O trades to 15:45.
The schedule below is therefore selected by DATE, not hard-coded.

Pure wall-clock logic, no I/O. NSE holiday calendar is NOT handled here
(see utils/nse_calendar.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Optional

CAS_START_DATE = date(2026, 8, 3)
CAS_V2_START_DATE = date(2026, 12, 7)


@dataclass(frozen=True)
class SessionSchedule:
    name: str
    cts_end_cas: time      # continuous trading ends for CAS (F&O-list) stocks
    cts_end_other: time    # continuous trading ends for all other stocks
    cas_end: Optional[time]  # auction fully done / official close known (None = no CAS)
    fo_close: time         # stock-F&O last trade


_PRE_CAS = SessionSchedule("pre-CAS", time(15, 30), time(15, 30), None, time(15, 30))
_CAS_V1 = SessionSchedule("CAS-v1", time(15, 15), time(15, 30), time(15, 35), time(15, 40))
_CAS_V2 = SessionSchedule("CAS-v2", time(15, 30), time(15, 30), time(15, 40), time(15, 45))


def schedule_for(d: date) -> SessionSchedule:
    if d >= CAS_V2_START_DATE:
        return _CAS_V2
    if d >= CAS_START_DATE:
        return _CAS_V1
    return _PRE_CAS


def continuous_end(d: date, is_cas_stock: bool) -> time:
    s = schedule_for(d)
    return s.cts_end_cas if is_cas_stock else s.cts_end_other


def phase(dt: datetime, is_cas_stock: bool = True) -> str:
    """One of: PRE_OPEN, CTS, CAS (auction running, price frozen),
    CLOSE_FINAL (official close published), CLOSED."""
    t = dt.time()
    s = schedule_for(dt.date())
    if dt.weekday() >= 5 or t < time(9, 0):
        return "CLOSED"
    if t < time(9, 15):
        return "PRE_OPEN"
    end = continuous_end(dt.date(), is_cas_stock)
    if t < end:
        return "CTS"
    if is_cas_stock and s.cas_end is not None:
        return "CAS" if t < s.cas_end else "CLOSE_FINAL"
    return "CLOSE_FINAL"


def price_is_frozen(dt: datetime, is_cas_stock: bool = True) -> bool:
    """True while a CAS stock's last price is NOT a live price."""
    return phase(dt, is_cas_stock) == "CAS"


def official_close_final(dt: datetime, is_cas_stock: bool = True) -> bool:
    """True once today's official (auction) close can be trusted as the daily close."""
    return phase(dt, is_cas_stock) == "CLOSE_FINAL"


def last_scan_time(d: date) -> time:
    """Latest wall-clock time any market-data job still has something to do."""
    return schedule_for(d).fo_close


# ── Per-symbol helpers (CAS membership = the F&O list) ───────────────────────
# Kept below the pure wall-clock logic above. The only I/O here is the lazy
# F&O-universe lookup, and it is injectable/patchable (cas_universe).

import logging as _logging

_log = _logging.getLogger(__name__)
_universe_warned = False


_UNI_TTL_S = 600.0
_uni_cache: dict = {"t": 0.0, "v": frozenset()}


def cas_universe() -> frozenset:
    """Symbols whose official close comes from the closing auction (the F&O
    list). Fail-open: if the universe cannot be resolved, return an empty set,
    i.e. treat nothing as CAS -- the scanner then behaves exactly as it did
    before CAS support (patches every symbol every cycle) instead of freezing
    symbols it cannot positively identify."""
    global _universe_warned
    import time as _time
    if _uni_cache["v"] and _time.time() - _uni_cache["t"] < _UNI_TTL_S:
        return _uni_cache["v"]
    try:
        from utils.upstox_client import fo_eligible_symbols
        uni = frozenset(str(s).upper().replace(".NS", "").strip()
                        for s in (fo_eligible_symbols() or ()))
        if uni:
            _uni_cache.update(t=_time.time(), v=uni)
        return uni
    except Exception:
        if not _universe_warned:
            _universe_warned = True
            _log.warning("market_session.cas_universe(): F&O list unavailable -- "
                         "no symbol will be treated as a CAS stock this process",
                         exc_info=True)
        return frozenset()


def is_cas_stock(symbol: str, universe: "frozenset | None" = None) -> bool:
    uni = cas_universe() if universe is None else universe
    return str(symbol).upper().replace(".NS", "").strip() in uni


def symbol_phase(symbol: str, dt: datetime, universe: "frozenset | None" = None) -> str:
    """phase() for one symbol (CAS membership resolved from the F&O list)."""
    return phase(dt, is_cas_stock(symbol, universe))


def frozen_symbols(symbols, dt: datetime, universe: "frozenset | None" = None) -> frozenset:
    """Subset of `symbols` whose price is frozen (in the closing auction) at dt."""
    uni = cas_universe() if universe is None else universe
    if phase(dt, True) != "CAS":      # cheap exit: nobody is frozen outside the window
        return frozenset()
    return frozenset(s for s in symbols if is_cas_stock(s, uni))
