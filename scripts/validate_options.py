"""Reconcile pending predictions, then report the validation metrics (roadmap Phase 3).

    python scripts/validate_options.py [--hold-sessions 2]

DORE picks are marked with DAILY CLOSES `hold-sessions` sessions after they were logged, less the entry ask.
Closes carry no bid, so results flatter. Candles of expired contracts are not fetched: run at least weekly, after
the close. Metrics below 30 observations say "insufficient data" and support no conclusion."""
import argparse
import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-sessions", type=int, default=2)
    a = ap.parse_args()
    from utils import option_validation as ov, position_accounting as pa, upstox_client as uc
    from utils.time_utils import now_ist

    def price(symbol, leg, strike, expiry, day: date):
        c = uc.resolve_option_contract_leg(symbol, leg, strike, expiry)
        if not c:
            return None
        df = uc._fetch_candles(c["instrument_key"], day, day, unit="days", interval="1")
        return None if df.empty else float(df["close"].iloc[-1])

    from utils.index_scalp_persistence import DbStore
    ov.sweep_scalp(DbStore(), now_ist().replace(tzinfo=None))
    dore_status = ov.reconcile_dore(now_ist().replace(tzinfo=None), price, a.hold_sessions)
    done = [r["outcome"] for r in ov.records("dore_pick") if r.get("outcome") and not r["outcome"].get("unavailable")]
    predictions = ov.records("scalp_prediction")
    print(json.dumps({
        "dore_picks": dore_status,
        "dore_ranked_vs_baseline (differing strikes)": ov.compare(
            [(o["baseline_return_pct"], o["ranked_return_pct"]) for o in done if o["differs"]]),
        "debit_spread_vs_single": ov.compare(
            [(o["single_for_spread_pct"], o["spread_return_pct"]) for o in done
             if o.get("spread_return_pct") is not None and o.get("single_for_spread_pct") is not None]),
        "scalp_predictions": ov.status_counts(predictions),
        "scalp_probability_calibration": ov.calibration(predictions),
        "scalp_premium_forecast_at_entry": ov.premium_forecast(ov.records("scalp_premium")),
        # uses the index level actually reached: tests the repricing model, not a forecast
        "scalp_premium_repricing_error": ov.forecast_error([r["payload"] for r in ov.records("scalp_forecast")]),
        "execution_slippage": ov.slippage(pa.load_fills()),
    }, indent=2))


if __name__ == "__main__":
    main()
