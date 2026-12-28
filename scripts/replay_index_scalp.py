"""Point-in-time replay of the Index Scalp lane over recent Upstox 5-minute history; CE and PE reported separately.

    python scripts/replay_index_scalp.py --days 15
    python scripts/replay_index_scalp.py --days 60 --compare-fvg --min-winner-retention N --csv fvg_compare.csv
    python scripts/replay_index_scalp.py --days 30 --indices NIFTY BANKNIFTY --cost-r 0.1 --csv replay.csv

Needs the same Upstox token/env as the app. Read utils/index_scalp_replay.py's docstring for the conventions
(entry at next bar's open, stop-first on ambiguous bars, no option premiums). It uses the nearest futures
contract only, so VWAP may be missing on earlier days -- the report says how many trades had it.
"""
from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=15, help="calendar days of history to fetch")
    ap.add_argument("--indices", nargs="+", default=["NIFTY", "BANKNIFTY", "SENSEX"])
    ap.add_argument("--cost-r", type=float, default=0.0, help="flat friction per trade, in R (stop distances)")
    ap.add_argument("--csv", default="")
    ap.add_argument("--no-fvg", action="store_true", help="replay without the opposing-FVG filter, for comparison")
    ap.add_argument("--fvg-buffer-atr", type=float, default=None, help="FVG target buffer, fraction of ATR")
    ap.add_argument("--fvg-buffer-gap", type=float, default=None, help="extra buffer, fraction of the gap width")
    ap.add_argument("--compare-fvg", action="store_true",
                    help="FVG off vs on per index and CE/PE, with rejected trades and gap buckets")
    ap.add_argument("--min-winner-retention", type=float, default=None,
                    help="%% of FVG-off winners the filter must keep; choose it BEFORE the final evaluation run")
    a = ap.parse_args()

    from utils import upstox_client as uc
    from dataclasses import replace

    from utils.index_scalp import DEFAULT_SETTINGS
    from utils.index_scalp_replay import (acceptance, compare_fvg, decision_table, replay_history, summarize,
                                          summarize_fvg)
    from utils.nse_calendar import ist_today

    to_date = ist_today()
    from_date = to_date - timedelta(days=a.days + 14)          # extra for EMA warm-up
    over = {"fvg_filter": not a.no_fvg}
    if a.fvg_buffer_atr is not None:
        over["fvg_buffer_atr"] = a.fvg_buffer_atr
    if a.fvg_buffer_gap is not None:
        over["fvg_buffer_gap_frac"] = a.fvg_buffer_gap
    settings = replace(DEFAULT_SETTINGS, **over)
    frames, comps = [], []
    for index in a.indices:
        key = uc._INDEX_INSTRUMENT_KEYS.get(index.upper())
        fkey = uc.resolve_futures_instrument_key(index)
        idx = uc._fetch_candles(key, from_date, to_date, unit="minutes", interval="5", keep_time=True) if key else pd.DataFrame()
        fut = uc._fetch_candles(fkey, from_date, to_date, unit="minutes", interval="5", keep_time=True) if fkey else pd.DataFrame()
        if idx.empty:
            print(f"{index}: no index bars returned -- skipped")
            continue
        sessions = [d for d in sorted({x for x in pd.DatetimeIndex(idx.index).date}) if d >= to_date - timedelta(days=a.days)]
        print(f"{index}: {len(idx)} index bars, {len(fut)} futures bars, {len(sessions)} sessions replayed")
        if a.compare_fvg:
            comp = compare_fvg(index, idx, fut if not fut.empty else None, settings, a.cost_r, sessions)
            if not comp.empty:
                comps.append(comp)
            continue
        tr = replay_history(index, idx, fut if not fut.empty else None, settings, a.cost_r, sessions)
        if not tr.empty:
            frames.append(tr)
            print(summarize(tr).to_string(), "\n")
    if a.compare_fvg:
        if not comps:
            print("No trades produced.")
            return 1
        comp = pd.concat(comps, ignore_index=True)
        pd.set_option("display.width", 200)
        print("\nFVG settings are EXPERIMENTAL. Index points only: live also applies a net R:R gate on option "
              "premiums, so it can reject more than this shows. Treat small groups as inconclusive.")
        print(f"cost per trade: {a.cost_r:g}R. Delayed signals count as retained.")
        for (index, direction), g in comp.groupby(["index", "direction"]):
            print(f"\n=== {index} {direction} ===")
            print(decision_table(g).to_string())
        print("\n=== ALL INDICES (pooled; the indices move together, so not independent samples) ===")
        print(decision_table(comp).to_string())
        print("\n" + acceptance(comp, a.min_winner_retention))
        for title, col in (("MITIGATION", "mitigation"), ("DISTANCE (ATR)", "distance_atr")):
            print(f"\n=== DIAGNOSTIC: {title} ===")
            cols = ["n_off", "n_on", "rej_winners", "rej_losers", "totR_T1_off", "totR_T1_on"]
            print(summarize_fvg(comp, ("index", "direction", col))[cols].to_string())
        if a.csv:
            comp.to_csv(a.csv, index=False)
            print(f"\nComparison written to {a.csv}")
        return 0
    if not frames:
        print("No trades produced.")
        return 1
    allt = pd.concat(frames, ignore_index=True)
    pd.set_option("display.width", 200)
    print("=== ALL INDICES: CE vs PE ===")
    print(summarize(allt).to_string())
    print("\n=== BY INDEX AND DIRECTION ===")
    print(summarize(allt, by=("index", "direction")).to_string())
    print("\n=== BY NEAREST OPPOSING FVG AGE (accepted trades only) ===")
    print(summarize(allt, by=("fvg_age", "direction")).to_string())
    if a.csv:
        allt.to_csv(a.csv, index=False)
        print(f"\nTrades written to {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
