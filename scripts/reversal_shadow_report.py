"""Score the shadow log on index points (no premiums or costs).   python scripts/reversal_shadow_report.py --days 20

Entry is the first 1-minute open AFTER the signal was seen. Two stops are compared with the same targets (1.5x and
3x 5m ATR): "atr" = 1x 5m ATR, "extreme" = just beyond the turning point. R is in units of each stop, i.e. the
same money at risk on both.
"""
import argparse
import os
import sys
from datetime import timedelta

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import index_scalp as sc                       # noqa: E402
from utils.index_scalp_replay import _simulate            # noqa: E402
from utils.index_scalp_shadow import TABLE                # noqa: E402

EXTREME_PAD_ATR = 0.1


def score(row: dict, bars: pd.DataFrame, S=sc.DEFAULT_SETTINGS) -> list:
    """Outcomes of one logged signal under both stops; empty when it cannot be scored."""
    d, seen = row["data"], pd.Timestamp(row["logged_at"])
    atr = d.get("atr_5m")
    after = bars[(bars.index >= seen) & (bars.index.date == seen.date())]
    if not atr or after.empty:
        return []
    sign, entry = (1.0 if row["direction"] == sc.CE else -1.0), float(after["open"].iloc[0])
    beyond = (entry - d["extreme"]) * sign + EXTREME_PAD_ATR * atr
    out = []
    for name, stop in (("atr", S.stop_atr * atr), ("extreme", beyond)):
        if stop <= 0:                                     # already through the turning point at entry
            continue
        levels = (entry - sign * stop, entry + sign * S.t1_atr * atr, entry + sign * S.t2_atr * atr)
        sim = _simulate(after, sign, entry, stop, S.t1_atr * atr, S.t2_atr * atr,
                        sc.slot_end(seen.to_pydatetime(), S), levels=levels)
        out.append({"index": row["index_name"], "direction": row["direction"], "stop": name,
                    "tradable": bool(d.get("in_entry_window") and not d.get("stretched")),
                    "r_t1": sim["r_t1"], "r_t2": sim["r_t2"], "t1_hit": sim["outcome_t1"] == "T1"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=20)
    args = ap.parse_args()
    from utils import db, upstox_client as uc
    from utils.nse_calendar import ist_today
    today = ist_today()
    start = today - timedelta(days=min(args.days, 28))        # Upstox caps a 1-minute request at about a month
    rows = db.fetch_all(f"SELECT * FROM {TABLE} WHERE kind = 'signal' AND logged_at >= %s ORDER BY logged_at", (start,))
    scored = []
    for index in sorted({r["index_name"] for r in rows}):
        key = uc._INDEX_INSTRUMENT_KEYS.get(index)
        past = uc._fetch_candles(key, start, today - timedelta(days=1), unit="minutes", interval="1", keep_time=True)
        bars = pd.concat([past, uc._fetch_intraday_candles(key, unit="minutes", interval="1")]).sort_index()
        bars = bars[~bars.index.duplicated(keep="last")]
        for r in (x for x in rows if x["index_name"] == index):
            scored += score(r, bars)
    print(f"{len(rows)} logged signals, {len(scored)} scored rows")
    if not scored:
        return 1
    t = pd.DataFrame(scored)
    for title, frame in (("ALL LOGGED", t), ("IN ENTRY WINDOW AND NOT STRETCHED", t[t["tradable"]])):
        if len(frame):
            print(f"\n=== {title} ===")
            print(frame.groupby(["index", "direction", "stop"])[["r_t1", "r_t2", "t1_hit"]]
                  .agg(["count", "mean"]).round(2).to_string())
    print("\nSmall groups are inconclusive.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
