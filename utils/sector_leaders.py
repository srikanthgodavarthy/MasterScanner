"""Stock discovery funnel for the Sectors page, on a Daily or Weekly view.

  1. Sector rotation : sector is Leading or Improving on the RRG
  2. Rising stocks   : up, above its EMA and beating Nifty
  3. CV4             : passes the Actionable floors (utils.trade_priority)
  4. Trade plan      : trigger, stop, target, liquidity and risk/reward
  Final              : survivors, ranked by Trade Priority

Stages 1-2 use COMPLETED bars only, over the whole universe (not just the
scanned rows). Stages 3-4 use the latest scan. CV5 is shadow and unvalidated,
so it is shown for reference and never gates. Nothing here is backtested.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from utils.cv5_shadow import MIN_TURNOVER_RS
from utils.market_session import last_scan_time
from utils.nse_calendar import is_trading_day
from utils.sector_map import get_sector
from utils.sector_rotation import _normalize_date_index, _stock_close_series, compute_sector_rrg
from utils.sector_weekly import strength_from_rrg
from utils.setup_persistence import derive_trigger_label
from utils.trade_priority import trade_priority

VIEWS = {
    "Daily":  dict(tf="D", window=5, ema=20, last="1D %", trend="5D %"),
    "Weekly": dict(tf="W", window=4, ema=10, last="1W %", trend="4W %"),
}
PHASES = ("Leading", "Improving")
DEFAULT_MIN_RR_PLANNED = 1.5      # quality of the setup: (T1 - entry) / (entry - SL)
DEFAULT_MIN_RR_REMAINING = 1.0    # still worth entering: (T1 - price) / (price - SL)
MIN_COVERAGE = 0.8                # share of a sector's members with usable history
MIN_MEMBERS = 3                   # and at least this many of them
_UNMAPPED = {"", "Diversified", "Others", "Other", "Unknown"}
_DEAD = ("T1_HIT", "CLOSED", "EXPIRED")
STOCK_COLUMNS = ["Sector", "SectorStrength", "Phase", "Stock", "Close", "LastChg", "TrendChg",
                 "VsNifty", "VsSector", "SectorCoverage", "TurnoverCr"]
PLAN_COLUMNS = ["Priority", "Price", "Trigger", "Entry", "SL", "T1", "RRPlanned", "RRRemaining",
                "L", "C", "EQ", "L5", "C5", "EQ5"]


# ── completed bars ──────────────────────────────────────────────────
def completed_cutoff(view: str, now: datetime) -> pd.Timestamp:
    """Date of the last completed daily bar, or of the last session of the last
    completed week. `now` is IST. Holidays come from utils.nse_calendar."""
    d = now.date()
    if not (is_trading_day(d) and now.time() >= last_scan_time(d)):
        d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    if VIEWS[view]["tf"] == "W":
        rest_of_week = (d + timedelta(days=i) for i in range(1, 5 - d.weekday()))
        if any(is_trading_day(x) for x in rest_of_week):
            d -= timedelta(days=d.weekday() + 1)        # back to last week
            while not is_trading_day(d):
                d -= timedelta(days=1)
    return pd.Timestamp(d)


# ── stages 1 and 2 (price history only) ─────────────────────────────
def build_rising_stocks(symbols: list, history: dict, nifty: pd.Series, view: str,
                        cutoff: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rising stocks in every mapped sector, one row per sector with its phase)."""
    cfg, n = VIEWS[view], VIEWS[view]["window"]
    empty = (pd.DataFrame(columns=STOCK_COLUMNS),
             pd.DataFrame(columns=["Sector", "Phase", "SectorStrength", "Used", "Members", "Covered"]))
    if not symbols or not history or nifty is None:
        return empty

    def _bars(s: pd.Series) -> pd.Series:
        return s.resample("W-FRI").last().dropna() if cfg["tf"] == "W" else s

    bench_daily = _normalize_date_index(pd.Series(nifty)).loc[:cutoff]
    if len(bench_daily) < 2 or len(_bars(bench_daily)) <= n:
        return empty
    bench = _bars(bench_daily)

    symbols = list(dict.fromkeys(str(s) for s in symbols))
    closes, turnover = {}, {}
    for sym in symbols:
        s = _stock_close_series(history, sym)
        if s is None:
            continue
        s = _normalize_date_index(s).loc[:cutoff]
        # A series that stopped early would compare an old move with today's Nifty.
        if s.empty or s.index[-1] < bench_daily.index[-1]:
            continue
        closes[sym] = s
        raw = history[sym]
        if isinstance(raw, pd.DataFrame) and "volume" in raw.columns:
            vol = _normalize_date_index(raw["volume"]).reindex(s.index)
            turnover[sym] = float((s * vol).tail(20).mean()) / 1e7

    rrg = compute_sector_rrg(pd.DataFrame({"Stock": symbols}), timeframe=cfg["tf"],
                             history={k: v.to_frame("close") for k, v in closes.items()},
                             nifty=bench_daily)
    sectors = pd.DataFrame(
        [{"Sector": r.Sector, "Phase": r.Quadrant,
          "SectorStrength": strength_from_rrg(r.RsRatio, r.RsMomentum)}
         for r in rrg.itertuples() if r.Sector not in _UNMAPPED],
        columns=["Sector", "Phase", "SectorStrength"])

    # A thin sector's phase and average are not representative of the sector.
    total = pd.Series([get_sector(s) for s in symbols]).value_counts()
    used = pd.Series([get_sector(s) for s, c in closes.items() if len(_bars(c)) > n],
                     dtype=object).value_counts()
    sectors["Members"] = sectors["Sector"].map(total).fillna(0).astype(int)
    sectors["Used"] = sectors["Sector"].map(used).fillna(0).astype(int)
    sectors["Covered"] = ((sectors["Used"] >= MIN_MEMBERS)
                          & (sectors["Used"] >= MIN_COVERAGE * sectors["Members"]))

    rows = []
    for sym, s in closes.items():
        bars = _bars(s)
        if len(bars) <= n:
            continue
        price = float(bars.iloc[-1])
        rows.append({
            "Sector": get_sector(sym), "Stock": sym, "Close": price,
            "LastChg": (price / bars.iloc[-2] - 1) * 100,
            "TrendChg": (price / bars.iloc[-1 - n] - 1) * 100,
            "_above": (len(bars) > cfg["ema"]
                       and price > bars.ewm(span=cfg["ema"], adjust=False).mean().iloc[-1]),
            "TurnoverCr": turnover.get(sym),
        })
    if not rows:
        return empty[0], sectors

    out = pd.DataFrame(rows)
    # Sector average: every member with enough bars, rising or not.
    out["VsSector"] = out["TrendChg"] - out.groupby("Sector")["TrendChg"].transform("mean")
    out["SectorCoverage"] = out["Sector"].map(lambda s: f"{used[s]}/{total[s]}")
    out["VsNifty"] = out["TrendChg"] - (bench.iloc[-1] / bench.iloc[-1 - n] - 1) * 100
    out = out.merge(sectors.loc[sectors["Covered"].astype(bool), ["Sector", "Phase", "SectorStrength"]],
                    on="Sector", how="inner")
    out = out[(out["LastChg"] > 0) & (out["TrendChg"] > 0) & (out["VsNifty"] > 0) & out["_above"]]
    return out[STOCK_COLUMNS].reset_index(drop=True), sectors


# ── stages 3 and 4 (latest scan) ────────────────────────────────────
def _pos(row: dict, *keys) -> float | None:
    for k in keys:
        try:
            v = float(row.get(k))
        except (TypeError, ValueError):
            continue
        if v > 0:
            return v
    return None


def check_trade_plan(row: dict, turnover_cr: float | None, min_rr_planned: float,
                     min_rr_remaining: float) -> tuple[dict, str]:
    """(plan fields, "") when the plan is valid now, else (fields, first failure).

    ACTIVE only records that entry was crossed at some earlier time, so it
    stands in for a named trigger but never for the current price checks."""
    price = _pos(row, "LTP", "CMP", "Price")
    entry, sl = _pos(row, "EntryLocked", "Entry"), _pos(row, "SLLocked", "SL")
    t1 = _pos(row, "T1Locked", "T1")
    status = str(row.get("PlanStatus") or "").upper()
    trigger = derive_trigger_label(row)
    planned = (t1 - entry) / (entry - sl) if entry and sl and t1 and entry > sl else None
    remaining = (t1 - price) / (price - sl) if price and sl and t1 and price > sl else None
    plan = {"Price": price, "Entry": entry, "SL": sl, "T1": t1,
            "Trigger": trigger or ("Plan active" if status == "ACTIVE" else ""),
            "RRPlanned": None if planned is None else round(planned, 2),
            "RRRemaining": None if remaining is None else round(remaining, 2)}

    if status in _DEAD:
        return plan, f"Plan already {status}"
    if not (price and entry and sl and t1) or not sl < entry < t1:
        return plan, "Missing or inconsistent price, entry, stop or target"
    if status == "WAITING":
        return plan, "Waiting for entry"
    if status != "ACTIVE" and not trigger:
        return plan, "No entry trigger yet"
    if price <= sl:
        return plan, "Price is at or below the stop"
    if price < entry:
        return plan, "Price is below entry"
    if price >= t1:
        return plan, "Price is at or past target 1"
    if turnover_cr is None or not turnover_cr * 1e7 >= MIN_TURNOVER_RS:
        return plan, f"20-bar traded value under Rs {MIN_TURNOVER_RS / 1e7:.0f} crore"
    if planned < min_rr_planned:
        return plan, f"Planned R:R {planned:.2f} is under {min_rr_planned:.2f}"
    if remaining < min_rr_remaining:
        return plan, f"Remaining R:R {remaining:.2f} is under {min_rr_remaining:.2f}"
    return plan, ""


def apply_funnel(rising: pd.DataFrame, sectors: pd.DataFrame, scan: pd.DataFrame,
                 settings: dict | None = None, phases=PHASES,
                 min_rr_planned: float = DEFAULT_MIN_RR_PLANNED,
                 min_rr_remaining: float = DEFAULT_MIN_RR_REMAINING) -> dict:
    """{"final": frame, "dropped": frame (with Stage, Reason), "counts": {...}}."""
    in_phase = rising[rising["Phase"].isin(phases)]
    records = ({str(r["Stock"]): r for r in scan.to_dict("records")}
               if scan is not None and "Stock" in scan.columns else {})
    final, dropped, passed_cv = [], [], 0
    for stock in in_phase.to_dict("records"):
        row = records.get(stock["Stock"])
        score, why = trade_priority(row, settings)
        row = row or {}
        base = {**stock, "Priority": score,
                **{new: row.get(old) for new, old in (
                    ("L", "CV1_Leadership"), ("C", "CV1_Conviction"), ("EQ", "CV1_EntryQuality"),
                    ("L5", "cv5_leadership"), ("C5", "cv5_conviction"), ("EQ5", "cv5_entry_quality"))}}
        if score is None:
            dropped.append({**base, "Stage": "3. CV4", "Reason": why})
            continue
        passed_cv += 1
        plan, problem = check_trade_plan(row, stock["TurnoverCr"], min_rr_planned, min_rr_remaining)
        if problem:
            dropped.append({**base, **plan, "Stage": "4. Trade plan", "Reason": problem})
        else:
            final.append({**base, **plan})

    cols = STOCK_COLUMNS + PLAN_COLUMNS
    final_df = pd.DataFrame(final, columns=cols).sort_values(
        ["Priority", "VsNifty"], ascending=False).reset_index(drop=True)
    return {
        "final": final_df,
        "dropped": pd.DataFrame(dropped, columns=cols + ["Stage", "Reason"]),
        "counts": {"sectors": int((sectors["Phase"].isin(phases) & sectors["Covered"].astype(bool)).sum()), "rising": len(in_phase),
                   "cv": passed_cv, "final": len(final_df)},
    }
