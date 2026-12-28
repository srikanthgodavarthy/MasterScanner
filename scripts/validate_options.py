"""Validation report for the option models (roadmap Phase 3). Read-only.

    python scripts/validate_options.py [--hold-days 2]

DORE picks are marked with DAILY CLOSES `hold-days` sessions after they were logged (candles of expired contracts
are not fetched, so run this at least weekly), less the entry ask; closes carry no bid, so results flatter."""
import argparse
import json
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-days", type=int, default=2)
    a = ap.parse_args()
    from utils import db, option_validation as ov, upstox_client as uc
    from utils.index_scalp_persistence import DbStore
    from utils.nse_calendar import is_trading_day

    def rows(kind):
        return db.fetch_all("SELECT at, payload FROM option_validation_log WHERE kind = %s", (kind,))

    def close_after(symbol, leg, strike, expiry, start):
        day, left = start, a.hold_days
        while left and day < date.fromisoformat(expiry):
            day += timedelta(days=1)
            left -= is_trading_day(day)
        if day >= date.today():
            return None
        c = uc.resolve_option_contract_leg(symbol, leg, strike, expiry)
        if not c:
            return None
        df = uc._fetch_candles(c["instrument_key"], day, day, unit="days", interval="1")
        return None if df.empty else float(df["close"].iloc[-1])

    ranking, spreads = [], []
    for r in rows("dore_pick"):
        p, start = r["payload"], r["at"].date()
        def px(strike):
            return close_after(p["symbol"], p["direction"], strike, p["expiry"], start)
        cur, shadow = p["current"], p["shadow"]
        now_px = px(cur["strike"])
        if now_px is None:
            continue
        base = (now_px / cur["debit"] - 1) * 100
        if shadow["debit"] and shadow["strike"] != cur["strike"] and (v := px(shadow["strike"])) is not None:
            ranking.append((base, (v / shadow["debit"] - 1) * 100))
        s = p.get("spread")
        if s and (v := px(s["short_strike"])) is not None:
            spreads.append((base, ((now_px - v) / s["debit"] - 1) * 100))
    print(json.dumps({
        "scalp_premium_forecast_error": ov.forecast_error([r["payload"] for r in rows("scalp_forecast")]),
        "scalp_probability_calibration": ov.calibration(DbStore().load_closed(100000)),
        "dore_ranking_vs_current (differing picks)": ov.compare(ranking),
        "debit_spread_vs_single": ov.compare(spreads),
    }, indent=2))


if __name__ == "__main__":
    main()
