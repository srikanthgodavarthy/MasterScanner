"""Audit dore_iv_history for rows the pre-2026-12-14 rollover bug wrote, before item 3 pools it.

The old writer never cleared its RAM buffer across days and stamped every buffered reading with
the flush-time date, so a symbol DORE did not look at on a given day got its previous reading
re-filed as that day. Two signatures, both reported (DRY RUN by default, nothing is changed):

  1. rows dated on a weekend / NSE holiday -- no session happened, so no genuine reading exists;
  2. a row whose (ce_iv, pe_iv) equal the same symbol's immediately preceding row exactly -- a
     carried-forward copy. (Two real consecutive days matching to every stored digit is rare, but
     possible on thin data; the count is printed so you can judge.)

    python scripts/audit_iv_history_rollover.py                 # report
    python scripts/audit_iv_history_rollover.py --delete        # delete signature 1 and 2 rows

The rows kept are the first of each run of identical readings, so a real reading is never lost.
Needs the app's DB env (same as the scheduler). Back up first: pg_dump -t dore_iv_history.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def classify(rows, is_trading_day):
    """rows: dicts with symbol, trade_date (date), ce_iv, pe_iv. Returns (non_trading, carried)."""
    non_trading, carried = [], []
    last = {}
    for r in sorted(rows, key=lambda x: (x["symbol"], x["trade_date"])):
        if not is_trading_day(r["trade_date"]):
            non_trading.append(r)
            continue
        key = (r.get("ce_iv"), r.get("pe_iv"))
        if r["symbol"] in last and last[r["symbol"]] == key and key != (None, None):
            carried.append(r)
        last[r["symbol"]] = key
    return non_trading, carried


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    from utils import supabase_client as sb
    from utils.nse_calendar import is_trading_day
    if not sb.db.is_available():
        print("DB not available"); return 2
    rows = sb.db.fetch_all("SELECT symbol, trade_date, ce_iv, pe_iv FROM dore_iv_history")
    nt, ca = classify(rows, is_trading_day)
    print(f"{len(rows)} rows | non-trading-day rows: {len(nt)} | carried-forward copies: {len(ca)}")
    for r in (nt + ca)[:20]:
        print("  ", r["symbol"], r["trade_date"], r.get("ce_iv"), r.get("pe_iv"))
    if a.delete and (nt or ca):
        for r in nt + ca:
            sb.db.execute("DELETE FROM dore_iv_history WHERE symbol = %s AND trade_date = %s",
                          (r["symbol"], r["trade_date"]))
        print(f"deleted {len(nt) + len(ca)} row(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
