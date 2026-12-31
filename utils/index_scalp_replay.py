"""utils/index_scalp_replay.py -- point-in-time replay and outcome evaluation of the Index Scalp lane.  [2026-12-23]

Walks a session bar by bar, calling utils.index_scalp.evaluate_direction() at the close of each completed 5-minute
bar -- the very function the live panel calls, with the same completed-bars-only rule -- so a replay sees exactly
what the live lane would have seen at that moment and nothing later.

CONVENTIONS (stated so the numbers can be audited)
  * One trade per signal: the first evaluation at which a signal (direction, `since`) is live. Re-evaluations of
    the same signal are ignored. A pullback re-arm opens a new window and is a new trade.
  * Entry at the OPEN of the bar after the decision bar (no look-ahead into the decision bar's own range).
  * INDEX levels come from utils.index_scalp.apply_fvg_target_cap(), the helper the live lane uses: absolute
    prices anchored at the DECISION bar's close (stop 1.0x, T1 1.5x, T2 3.0x of 5m ATR, FVG-adjusted). The fill
    is at the next open; if that open is already past a level, the exit is at the fill (0R), never a phantom gain
    or loss. R = (exit - entry) / planned stop distance, so a stop-out is not always exactly -1.0.
  * When T2 is unavailable the "T2" policy exits at T1, as a live plan does.
  * Exit at the first of stop / target / the trade's time stop, slot_end(decision time) (the close of the last bar before the
    deadline). If a bar's range touches both the stop and a target, the STOP is assumed first (conservative).
  * Two exit policies are reported side by side: "T1" (take everything at T1) and "T2" (run to T2). R is measured
    in planned stop-distances. `cost_r` subtracts a flat friction (in R) from every trade.
  * OPTION premiums are NOT replayed: Upstox gives no historical option quotes here, so premium estimates, spread
    and charges cannot be backtested from index bars. This evaluates the index-level signal, which is the part
    that decides CE vs PE and when.
  * Futures history for VWAP comes from the CURRENT nearest contract only (no roll adjustment), so earlier days
    may have no VWAP vote; the replay reports how many trades had it.
CE and PE are summarised independently.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from utils import index_scalp as sc
from utils.index_scalp import (BAR, CE, DEFAULT_SETTINGS, PE, ScalpSettings, _today, apply_fvg_target_cap,
                               evaluate_direction, slot_end)


FVG_FIELDS = ("formed", "age_bars", "age_sessions", "gap_width", "remaining_width", "fill_pct", "distance_atr")


def _simulate(bars: pd.DataFrame, sign: float, entry: float, stop_pts: float, t1_pts: float,
              t2_pts: Optional[float], deadline: datetime, levels: Optional[tuple] = None) -> dict:
    """Stop / T1 / T2 are `*_pts` from the entry, or the absolute `levels` when given; R is measured from the
    entry in units of stop_pts. No T2 means the run policy ends where the T1 policy does. A fill that opens at or
    past a level is closed at the fill (0R) before the bar's range is looked at: the open comes first."""
    if levels is None:
        levels = (entry - sign * stop_pts, entry + sign * t1_pts,
                  None if t2_pts is None else entry + sign * t2_pts)
    stop, t1, t2 = levels
    stop_r = min((stop - entry) * sign, 0.0) / stop_pts
    t1_r = max((t1 - entry) * sign, 0.0) / stop_pts
    t2_r = None if t2 is None else max((t2 - entry) * sign, 0.0) / stop_pts
    beyond = ("STOP" if (entry - stop) * sign <= 0 else
              "T2" if t2 is not None and (entry - t2) * sign >= 0 else
              "T1" if (entry - t1) * sign >= 0 else None)
    mfe = mae = 0.0
    out_t1 = out_t2 = None
    r_t1 = r_t2 = None
    ambiguous = False
    held = 0
    last_close = entry
    if beyond == "STOP":
        out_t1 = out_t2 = "STOP"
        r_t1 = r_t2 = 0.0
    elif beyond is not None:
        out_t1, r_t1 = "T1", 0.0
        if beyond == "T2":
            out_t2, r_t2 = "T2", 0.0
    for ts, b in bars.iterrows():
        if ts + BAR > deadline or (out_t1 is not None and (out_t2 is not None or t2 is None)):
            break
        held += 1
        be = out_t1 == "T1" and beyond is None   # T1 reached on an earlier bar: the run stop is now the entry
        hi, lo = float(b["high"]), float(b["low"])
        fav = (hi - entry) if sign > 0 else (entry - lo)
        adv = (entry - lo) if sign > 0 else (hi - entry)
        mfe, mae = max(mfe, fav / stop_pts), max(mae, adv / stop_pts)
        hit_stop = (lo <= stop) if sign > 0 else (hi >= stop)
        hit_t1 = (hi >= t1) if sign > 0 else (lo <= t1)
        hit_t2 = t2 is not None and ((hi >= t2) if sign > 0 else (lo <= t2))
        if hit_stop and (hit_t1 or hit_t2) and (out_t1 is None or out_t2 is None):
            ambiguous = True
        if out_t1 is None:
            if hit_stop:
                out_t1, r_t1 = "STOP", stop_r
            elif hit_t1:
                out_t1, r_t1 = "T1", t1_r
        if out_t2 is None:
            if be and ((lo <= entry) if sign > 0 else (hi >= entry)):
                out_t2, r_t2 = "BREAKEVEN", 0.0
            elif hit_stop and not be:
                out_t2, r_t2 = "STOP", stop_r
            elif hit_t2:
                out_t2, r_t2 = "T2", t2_r
        last_close = float(b["close"])
        if out_t1 is not None and (out_t2 is not None or t2 is None):
            break
    mtm = ((last_close - entry) * sign) / stop_pts
    if out_t1 is None:
        out_t1, r_t1 = "TIME", mtm
    if t2 is None:
        out_t2, r_t2 = out_t1, r_t1
    elif out_t2 is None:
        out_t2, r_t2 = "TIME", mtm
    return {"entry_beyond": beyond, "outcome_t1": out_t1, "r_t1": r_t1, "outcome_t2": out_t2, "r_t2": r_t2,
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
        atr, gap = dr["atr"], dr["fvg"]
        lv, _ = apply_fvg_target_cap(dr["direction"], dr["close"], atr, gap, S)
        if lv is None:
            continue
        seen.add(key)
        sign = 1.0 if dr["direction"] == CE else -1.0
        entry = float(today["open"].iloc[k + 1])
        sim = _simulate(today.iloc[k + 1:], sign, entry, lv["stop_dist"], lv["t1_dist"], lv["t2_dist"],
                        slot_end(now, S), levels=(lv["stop"], lv["t1"], lv["t2"]))
        sim["r_t1"] -= cost_r
        sim["r_t2"] -= cost_r
        trades.append({"index": index, "day": day, "direction": dr["direction"], "since": dr["since"],
                       "decided_at": now, "entry": entry, "atr": round(atr, 2), "atr_raw": atr, "close_raw": dr["close"], "score": dr["score"],
                       "vwap": dr["vwap_available"], "ref": lv["ref"], "stop": lv["stop"], "t1": lv["t1"],
                       "t2": lv["t2"], "t2_available": lv["t2"] is not None,
                       "fvg_capped": lv["t1_fvg_adjusted"] or lv["t2"] is None or lv["t2_fvg_adjusted"],
                       "fvg_age": ("none" if gap is None else "same_session" if gap["age_sessions"] == 0
                                   else "older"),
                       **{f"fvg_{f}": (gap or {}).get(f) for f in FVG_FIELDS}, **sim})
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
            "T2_unavailable": int((~g["t2_available"]).sum()) if "t2_available" in g else 0,
        })
    return trades.groupby(list(by)).apply(agg, include_groups=False)


# ── FVG on vs off ─────────────────────────────────────────────────
# The filter can only drop or delay a signal, so every FVG-off trade is matched to its FVG-on fate. A rejected
# trade's FVG-off result is what the filter gave up (or saved).
_KEY = ["index", "day", "direction", "since"]
MITIGATION_BUCKETS = ([-0.1, 0.0, 25.0, 50.0, 100.0], ["untouched", "0-25%", "25-50%", "50-100%"])
DISTANCE_BUCKETS = ([-float("inf"), 1.2, 1.5, 2.0, 3.0, float("inf")],
                    ["<1.2", "1.2-1.5", "1.5-2.0", "2.0-3.0", ">=3.0"])


def compare_fvg(index: str, idx_df: pd.DataFrame, fut_df: Optional[pd.DataFrame],
                settings: ScalpSettings = DEFAULT_SETTINGS, cost_r: float = 0.0,
                days: Optional[list] = None) -> pd.DataFrame:
    """One row per FVG-off trade. fate: kept (same entry, same targets), capped (same entry, targets changed),
    delayed (taken later in the same window), rejected. off_* / on_* are the two results (on_* NaN if rejected).
    Gap fields and buckets describe the nearest opposing gap at the FVG-off decision time."""
    off = replay_history(index, idx_df, fut_df, replace(settings, fvg_filter=False), cost_r, days)
    if off.empty:
        return off
    on = replay_history(index, idx_df, fut_df, replace(settings, fvg_filter=True), cost_r, days)
    taken = {} if on.empty else {tuple(t[k] for k in _KEY): t for t in on.to_dict("records")}
    rows = []
    for t in off.to_dict("records"):
        now = pd.Timestamp(t["decided_at"]).to_pydatetime()
        gap = sc.opposing_fvg(idx_df, t["direction"], t["close_raw"], t["atr_raw"], settings, now)
        u = taken.get(tuple(t[k] for k in _KEY))
        fate = ("rejected" if u is None else "delayed" if u["decided_at"] != t["decided_at"]
                else "capped" if (u["t1"], u["t2"]) != (t["t1"], t["t2"]) else "kept")
        rows.append({**{k: t[k] for k in _KEY}, "decided_at": t["decided_at"], "fate": fate,
                     **{f"off_{f}": t[f] for f in ("outcome_t1", "r_t1", "r_t2")},
                     **{f"on_{f}": np.nan if u is None else u[f] for f in ("outcome_t1", "r_t1", "r_t2")},
                     **{f"fvg_{f}": (gap or {}).get(f) for f in FVG_FIELDS}})
    out = pd.DataFrame(rows)
    fill, dist = out["fvg_fill_pct"].astype(float), out["fvg_distance_atr"].astype(float)
    out["mitigation"] = pd.cut(fill, MITIGATION_BUCKETS[0], labels=MITIGATION_BUCKETS[1]).astype(object).fillna("no gap")
    out["distance_atr"] = pd.cut(dist, DISTANCE_BUCKETS[0], labels=DISTANCE_BUCKETS[1],
                                 right=False).astype(object).fillna("no gap")
    return out


def _matched(g: pd.DataFrame) -> dict:
    """Both sides over the SAME signals. "per signal" divides by every FVG-off signal and scores a rejected one
    0R (no trade, no cost); "retained" compares only the signals both sides traded."""
    kept = g["fate"] != "rejected"
    on, rej = g[kept], g[~kept]
    n = len(g)
    won = g["off_r_t1"] > 0
    out = {"n_off": n, "n_on": len(on), "retained_%": 100.0 * len(on) / n,
           "winner_retained_%": 100.0 * (won & kept).sum() / won.sum() if won.any() else np.nan,
           "capped": int((g["fate"] == "capped").sum()), "delayed": int((g["fate"] == "delayed").sum()),
           "rejected": len(rej), "rej_winners": int((rej["off_r_t1"] > 0).sum()),
           "rej_losers": int((rej["off_r_t1"] < 0).sum()), "rej_flat": int((rej["off_r_t1"] == 0).sum()),
           "rej_avgR_T1": rej["off_r_t1"].mean(), "rej_avgR_T2": rej["off_r_t2"].mean()}
    for side, taken in (("off", g), ("on", on)):
        for x in ("t1", "t2"):
            out[f"totR_{x.upper()}_{side}"] = taken[f"{side}_r_{x}"].sum()
            out[f"avgR_{x.upper()}_per_signal_{side}"] = taken[f"{side}_r_{x}"].sum() / n
        out[f"avgR_T1_retained_{side}"] = on[f"{side}_r_t1"].mean()
        out[f"T1_hit_%_per_signal_{side}"] = 100.0 * (taken[f"{side}_outcome_t1"] == "T1").sum() / n
        out[f"T1_hit_%_retained_{side}"] = (100.0 * (on[f"{side}_outcome_t1"] == "T1").mean()
                                            if len(on) else np.nan)
    return out


def summarize_fvg(comp: pd.DataFrame, by: tuple = ("index", "direction")) -> pd.DataFrame:
    """Matched FVG off / on statistics per group (see _matched)."""
    if comp is None or comp.empty:
        return pd.DataFrame()
    return comp.groupby(list(by)).apply(lambda g: pd.Series(_matched(g)), include_groups=False).round(3)


def decision_table(g: pd.DataFrame) -> pd.DataFrame:
    """The compact FVG off / on table for one group of compare_fvg() rows."""
    m = _matched(g)

    def num(v, spec="{:+.3f}"):
        return "—" if pd.isna(v) else spec.format(v)

    def pair(key, spec="{:+.3f}"):
        return num(m[f"{key}_off"], spec), num(m[f"{key}_on"], spec)

    pct = "{:.1f}%"
    rows = [
        ("Signals", (str(m["n_off"]), str(m["n_on"]))),
        ("Retention", ("100%", num(m["retained_%"], pct))),
        ("Winner retention", ("100%", num(m["winner_retained_%"], pct))),
        ("Average T1 R per signal (rejected = 0R)", pair("avgR_T1_per_signal")),
        ("Average T1 R, retained signals only", pair("avgR_T1_retained")),
        ("Total T1 R", pair("totR_T1", "{:+.2f}")),
        ("T1 hit rate per signal", pair("T1_hit_%_per_signal", pct)),
        ("T1 hit rate, retained signals only", pair("T1_hit_%_retained", pct)),
        ("Rejected winners", ("—", str(m["rej_winners"]))),
        ("Rejected losers", ("—", str(m["rej_losers"]))),
        ("Rejected flat (0R)", ("—", str(m["rej_flat"]))),
        ("Delayed trades", ("—", str(m["delayed"]))),
    ]
    return pd.DataFrame([v for _, v in rows], index=[k for k, _ in rows], columns=["FVG off", "FVG on"])


def acceptance(comp: pd.DataFrame, min_winner_retention: Optional[float]) -> str:
    """Verdict on the pooled sample against a threshold chosen BEFORE the run. Both must hold: total T1 R is
    higher with the filter, and at least that % of the FVG-off winners are still traded."""
    if min_winner_retention is None:
        return "No --min-winner-retention given: exploratory run, no verdict."
    m = _matched(comp)
    if pd.isna(m["winner_retained_%"]):
        return "No verdict: the FVG-off sample has no winners."
    better = m["totR_T1_on"] > m["totR_T1_off"]
    kept = m["winner_retained_%"] >= min_winner_retention
    worse = [f"{i} {d}" for (i, d), g in comp.groupby(["index", "direction"])
             if _matched(g)["totR_T1_on"] < _matched(g)["totR_T1_off"]]
    return (f"{'PASS' if better and kept else 'FAIL'}: total T1 R {m['totR_T1_off']:+.2f} -> {m['totR_T1_on']:+.2f} "
            f"({'higher' if better else 'not higher'}); winner retention {m['winner_retained_%']:.1f}% "
            f"(required {min_winner_retention:g}%). Groups with lower total T1 R: {', '.join(worse) or 'none'}.")
