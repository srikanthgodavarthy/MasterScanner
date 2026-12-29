"""Replay the 1-minute fast reversal path on index levels (no option premiums or costs; the trend engine's blocking
is not modelled).   python scripts/replay_reversal.py --days 20
"""
import argparse
import os
import sys
from datetime import timedelta

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import index_scalp as sc                       # noqa: E402
from utils import index_scalp_reversal as rev             # noqa: E402
from utils.index_scalp_replay import _simulate            # noqa: E402


def replay_day(idx_1m, fut_1m, atr_5m, day, S=sc.DEFAULT_SETTINGS):
    trades, seen = [], set()
    today = idx_1m[pd.DatetimeIndex(idx_1m.index).date == day]
    fut = fut_1m[pd.DatetimeIndex(fut_1m.index).date == day]
    session = rev.Session()                       # incremental: each minute processes one new bar
    for k, start in enumerate(today.index[:-1]):
        now = (start + rev.MINUTE).to_pydatetime()
        if not S.earliest_entry <= now.time() <= S.last_entry:
            continue
        sig = session.update(today.iloc[:k + 1], lambda: rev.completed_today(fut, now), now)["signal"]
        if not sig or sig["since"] in seen:
            continue
        seen.add(sig["since"])
        a = atr_5m[atr_5m.index + sc.BAR <= now]
        if a.empty or not a.iloc[-1] > 0:
            continue
        sign, atr = (1.0 if sig["direction"] == sc.CE else -1.0), float(a.iloc[-1])
        sim = _simulate(today.iloc[k + 1:], sign, float(today["open"].iloc[k + 1]),
                        S.stop_atr * atr, S.t1_atr * atr, S.t2_atr * atr, sc.slot_end(now, S))
        trades.append({"day": day, "at": f"{now:%H:%M}", "direction": sig["direction"], **sim})
    return trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=20)
    args = ap.parse_args()
    from utils import upstox_client as uc
    from utils.nse_calendar import ist_today
    end = ist_today() - timedelta(days=1)
    start = end - timedelta(days=min(args.days, 28))       # Upstox caps a 1-minute request at about a month
    for index in sc.DEFAULT_SETTINGS.indices:
        keys = uc._INDEX_INSTRUMENT_KEYS.get(index), uc.resolve_futures_instrument_key(index)
        idx1, fut1 = (uc._fetch_candles(x, start, end, unit="minutes", interval="1", keep_time=True) for x in keys)
        idx5 = uc._fetch_candles(keys[0], start, end, unit="minutes", interval="5", keep_time=True)
        if idx1.empty or fut1.empty or idx5.empty:
            print(index, "no data")
            continue
        atr = sc.atr_series(idx5, sc.DEFAULT_SETTINGS.atr_period)
        rows = [t for d in sorted(set(idx1.index.date)) for t in replay_day(idx1, fut1, atr, d)]
        t = pd.DataFrame(rows)
        print(f"\n{index}: {len(t)} reversal trades")
        if len(t):
            # _simulate counts bars; here a bar is one minute
            print(t.groupby("direction")[["r_t1", "r_t2", "mfe_r", "mae_r"]].mean().round(2))
            print(t.groupby("direction")["outcome_t1"].value_counts())


if __name__ == "__main__":
    main()
