"""utils/index_scalp_replay.py -- point-in-time replay and outcome evaluation of the Index Scalp lane.  [2026-12-23]

Walks a session bar by bar, calling utils.index_scalp.evaluate_direction() at the close of each completed 5-minute
bar -- the very function the live panel calls, with the same completed-bars-only rule -- so a replay sees exactly
what the live lane would have seen at that moment and nothing later.

CONVENTIONS (stated so the numbers can be audited)
  * One trade per signal: the first evaluation at which a signal (direction, `since`) is live. Re-evaluations of
    the same signal are ignored. A pullback re-arm opens a new window and is a new trade.
  * Entry at the OPEN of the bar after the decision bar (no look-ahead into the decision bar's own range).
  * Levels in INDEX POINTS from the 5-minute ATR at the decision: stop 1.0x, T1 1.5x, T2 3.0x (ScalpSettings).
  * Exit at the first of stop / target / the signal's own time stop (the close of the last bar before the
    deadline). If a bar's range touches both the stop and a target, the STOP is assumed first (conservative).
  * Two exit policies are reported side by side: "T1" (take everything at T1) and "T2" (run to T2). R is measured
    in stop-distances, so -1.0 is a full stop-out. `cost_r` subtracts a flat friction (in R) from every trade.
  * OPTION premiums are NOT replayed: Upstox gives no historical option quotes here, so premium estimates, spread
    and charges cannot be backtested from index bars. This evaluates the index-level signal, which is the part
    that decides CE vs PE and when.
  * Futures history for VWAP comes from the CURRENT nearest contract only (no roll adjustment), so earlier days
    may have no VWAP vote; the replay reports how many trades had it.
CE and PE are summarised independently.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Optional

import pandas as pd

from utils.index_scalp import (BAR, CE, DEFAULT_SETTINGS, PE, ScalpSettings, _today, evaluate_direction)


def _simulate(bars: pd.DataFrame, sign: float, entry: float, stop_pts: float, t1_pts: float, t2_pts: float,
              deadline: datetime) -> dict:
    stop, t1, t2 = entry - sign * stop_pts, entry + sign * t1_pts, entry + sign * t2_pts
    mfe = mae = 0.0
    out_t1 = out_t2 = None
    r_t1 = r_t2 = None
    ambiguous = False
    held = 0
    last_close = entry
    for ts, b in bars.iterrows():
        if ts >= deadline:
            break
        held += 1
        hi, lo = float(b["high"]), float(b["low"])
        fav = (hi - entry) if sign > 0 else (entry - lo)
        adv = (entry - lo) if sign > 0 else (hi - entry)
        mfe, mae = max(mfe, fav / stop_pts), max(mae, adv / stop_pts)
        hit_stop = (lo <= stop) if sign > 0 else (hi >= stop)
        hit_t1 = (hi >= t1) if sign > 0 else (lo <= t1)
        hit_t2 = (hi >= t2) if sign > 0 else (lo <= t2)
        if hit_stop and (hit_t1 or hit_t2) and (out_t1 is None or out_t2 is None):
            ambiguous = True
        if out_t1 is None:
            if hit_stop:
                out_t1, r_t1 = "STOP", -1.0
            elif hit_t1:
                out_t1, r_t1 = "T1", t1_pts / stop_pts
        if out_t2 is None:
            if hit_stop:
                out_t2, r_t2 = "STOP", -1.0
            elif hit_t2:
                out_t2, r_t2 = "T2", t2_pts / stop_pts
        last_close = float(b["close"])
        if out_t1 is not None and out_t2 is not None:
            break
    mtm = ((last_close - entry) * sign) / stop_pts
    if out_t1 is None:
        out_t1, r_t1 = "TIME", mtm
    if out_t2 is None:
        out_t2, r_t2 = "TIME", mtm
    return {"outcome_t1": out_t1, "r_t1": r_t1, "outcome_t2": out_t2, "r_t2": r_t2,
            "mfe_r": mfe, "mae_r": mae, "bars_held": held, "ambiguous_bar": ambiguous}


def replay_day(index: str, idx_df: pd.DataFrame, fut_df: Optional[pd.DataFrame], day: date,
               settings: ScalpSettings = DEFAULT_SETTINGS, cost_r: float = 0.0) -> list:
    """All fresh-signal trades the lane would have produced on `day` (point in time)."""
    S = settings
    today = _today(idx_df.sort_index(), day)
    trades, seen = [], set()
    for k, start in enumerate(today.index):
        now = start + BAR                                   # decision at the close of this bar
        dr = evaluate_direction(idx_df, fut_df, now, S)
        if dr["direction"] is None:
            continue
        key = (dr["direction"], dr["since"])
        if key in seen or k + 1 >= len(today):
            continue
        atr = dr["atr"]
        stop_pts, t1_pts, t2_pts = S.stop_atr * atr, S.t1_atr * atr, S.t2_atr * atr
        gap = dr["fvg"]                                     # same cap and gross gate as build_levels()
        if gap is not None and gap["pts"] < t2_pts:
            t1_pts, t2_pts = min(t1_pts, gap["pts"]), max(min(t1_pts, gap["pts"]), gap["pts"])
            if t1_pts / stop_pts < S.min_rr:
                continue
        seen.add(key)
        sign = 1.0 if dr["direction"] == CE else -1.0
        entry = float(today["open"].iloc[k + 1])
        sim = _simulate(today.iloc[k + 1:], sign, entry, stop_pts, t1_pts, t2_pts,
                        dr["time_stop"])
        sim["r_t1"] -= cost_r
        sim["r_t2"] -= cost_r
        trades.append({"index": index, "day": day, "direction": dr["direction"], "since": dr["since"],
                       "decided_at": now, "entry": entry, "atr": round(atr, 2), "score": dr["score"],
                       "vwap": dr["vwap_available"], "fvg_capped": gap is not None and gap["pts"] < S.t2_atr * atr, **sim})
    return trades


def replay_history(index: str, idx_df: pd.DataFrame, fut_df: Optional[pd.DataFrame],
                   settings: ScalpSettings = DEFAULT_SETTINGS, cost_r: float = 0.0,
                   days: Optional[list] = None) -> pd.DataFrame:
    sessions = days or sorted({d for d in pd.DatetimeIndex(idx_df.index).date})
    rows: list = []
    for d in sessions:
        rows.extend(replay_day(index, idx_df, fut_df, d, settings, cost_r))
    return pd.DataFrame(rows)


def summarize(trades: pd.DataFrame, by: tuple = ("direction",)) -> pd.DataFrame:
    """Per-group (default: CE and PE independently) trade statistics."""
    if trades is None or trades.empty:
        return pd.DataFrame()

    def agg(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        return pd.Series({
            "trades": n,
            "T1_hit_%": round(100.0 * (g["outcome_t1"] == "T1").mean(), 1),
            "stop_%": round(100.0 * (g["outcome_t1"] == "STOP").mean(), 1),
            "time_%": round(100.0 * (g["outcome_t1"] == "TIME").mean(), 1),
            "avg_R_exit_T1": round(g["r_t1"].mean(), 3),
            "avg_R_run_T2": round(g["r_t2"].mean(), 3),
            "avg_MFE_R": round(g["mfe_r"].mean(), 2),
            "avg_MAE_R": round(g["mae_r"].mean(), 2),
            "avg_bars_held": round(g["bars_held"].mean(), 1),
            "same_bar_stop_and_target": int(g["ambiguous_bar"].sum()),
            "with_VWAP_vote": int(g["vwap"].sum()),
        })
    return trades.groupby(list(by)).apply(agg, include_groups=False)
