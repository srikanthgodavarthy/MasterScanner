"""
utils/sector_rotation.py
─────────────────────────
Sector Rotation Analysis — turns the daily per-sector aggregates persisted
in `sector_snapshots` (see utils/supabase_client.py) into the momentum /
direction / suggested-action / timeline views used by the Sector Rotation
Analysis block on the Dashboard page.

This is the first real day-over-day sector feed in the app — everything
in utils/sector_map.py (build_sector_stats) is single-scan-only. That
function is still used here to build TODAY's row before it's persisted;
this module is what turns a run of those daily rows into multi-day
momentum.

PROXIES, NOT LIVE FEEDS — same honesty convention as sector_map.py:
  - "Money flow" / NetInflowCr is a vol_ratio-weighted proxy, not real
    traded value (no price*volume feed exists in the scanner).
  - Rotation Strength is a composite of available proxies (20D momentum,
    leadership-momentum delta, opportunity-score delta) — not a
    published index-relative-strength calculation.
  - Momentum (5D/20D) is the cumulative sum of daily AvgChg over the
    trailing N *persisted scan dates*, not N calendar days — if fewer
    than N scans have been saved yet, it's computed over what exists,
    which under-states true N-day momentum until history accumulates.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from utils.sector_map import get_sector

# ── StockEdge-style breadth & momentum-score classification ───────────
# StockEdge's Sector Rotation screen (Breadth tab) reports, per sector,
# the *percentage of constituent stocks* clearing a set of technical
# filters (RS>0, RSI>50, price above SMA20/50/100) — a cross-sectional
# breadth read, not a single day-over-day %Chg average. Its Scores tab
# then buckets a 0-100 momentum score per lookback window (1M/3M/6M)
# into Bearish (0-40) / Neutral (41-60) / Bullish (61-100).
#
# We don't have a live SMA50/100-above/below flag per stock wired into
# df_aug, so this is built from the three breadth proxies the scanner
# does carry per stock: RSI, rs_composite (RS proxy), and the trend-up
# flag (SMA/price-structure proxy). Same "proxy, not a published
# relative-strength index" honesty convention as the rest of this file.
_SE_BULLISH = 61.0
_SE_BEARISH = 40.0


def _se_score_bucket(score: float) -> str:
    if score >= _SE_BULLISH:
        return "Bullish"
    if score <= _SE_BEARISH:
        return "Bearish"
    return "Neutral"


def compute_sector_breadth(df_aug: pd.DataFrame, symbol_col: str = "Stock") -> pd.DataFrame:
    """
    One row per sector: Sector, PctRsiAbove50, PctRsPositive, PctTrendUp,
    BreadthScore (mean of the three, 0-100), BreadthBucket
    (Bullish/Neutral/Bearish per the StockEdge 61/40 cutoffs), StockCount.

    Mirrors StockEdge's "MCap Above" breadth grid (% of stocks per
    sector clearing RS55>0 / RSI>50 / SMA20/50/100) using the closest
    equivalents available in df_aug:
      - RSI>50            -> _rsi / RSI column
      - RS55>0             -> RScomp > 0 (composite RS, not a
                               published RS-vs-index rating)
      - price above SMA20  -> _trend_up / TrendPhase != NONE

    This is the fast, single-column-per-metric version with no extra
    price-history fetch — kept as the default input to
    compute_rotation_metrics() so Direction/Suggested Action don't pay
    for a per-stock history re-fetch on every dashboard render. For a
    breadth grid that actually splits SMA20/50/100 into three real
    columns and uses a genuine 55-bar RS, see compute_stockedge_breadth().
    """
    empty = pd.DataFrame(columns=["Sector", "PctRsiAbove50", "PctRsPositive",
                                   "PctTrendUp", "BreadthScore", "BreadthBucket",
                                   "StockCount"])
    if df_aug is None or df_aug.empty or symbol_col not in df_aug.columns:
        return empty

    work = df_aug.copy()
    work["_sector"] = work[symbol_col].astype(str).map(get_sector)

    rsi_col = "RSI" if "RSI" in work.columns else ("_rsi" if "_rsi" in work.columns else None)
    # 2026-07-27 fix: df_aug exposes the composite RS column as "RScomp"
    # (see scanner_engine.py's result dict) — "rs_composite" is the
    # canonical/lifecycle-snapshot name, not a df_aug column, so this
    # lookup previously always missed and PctRsPositive silently read as
    # 0.0% for every sector. Checks both so this also works if a caller
    # ever passes a canonicalized frame instead of raw df_aug.
    rs_col = next((c for c in ("RScomp", "rs_composite") if c in work.columns), None)
    if "_trend_up" in work.columns:
        trend_up = work["_trend_up"].astype(bool)
    elif "TrendPhase" in work.columns:
        trend_up = work["TrendPhase"].astype(str).str.upper() != "NONE"
    else:
        trend_up = None

    rows = []
    for sector, grp in work.groupby("_sector"):
        n = len(grp)
        if n == 0:
            continue
        pct_rsi = float((pd.to_numeric(grp[rsi_col], errors="coerce") > 50).mean() * 100) if rsi_col else 0.0
        pct_rs = float((pd.to_numeric(grp[rs_col], errors="coerce") > 0).mean() * 100) if rs_col else 0.0
        pct_trend = float(trend_up.loc[grp.index].mean() * 100) if trend_up is not None else 0.0
        breadth = round((pct_rsi + pct_rs + pct_trend) / 3.0, 1)
        rows.append({
            "Sector": sector,
            "PctRsiAbove50": round(pct_rsi, 1),
            "PctRsPositive": round(pct_rs, 1),
            "PctTrendUp": round(pct_trend, 1),
            "BreadthScore": breadth,
            "BreadthBucket": _se_score_bucket(breadth),
            "StockCount": n,
        })
    return pd.DataFrame(rows, columns=["Sector", "PctRsiAbove50", "PctRsPositive",
                                        "PctTrendUp", "BreadthScore", "BreadthBucket",
                                        "StockCount"])


# ── Real SMA20/50/100 + 55-bar RS breadth (StockEdge Breadth tab match) ──
# The fast compute_sector_breadth() above collapses "price above
# SMA20/50/100" into a single trend_up flag because df_aug doesn't carry
# per-stock SMA20/50/100 flags. This version computes the real thing —
# each symbol's own cached OHLCV (same RAM cache the scanner itself just
# populated, via history_store.get_live_history_cached — no extra network
# hit in the common case) gives us actual SMA20/50/100 and a genuine
# 55-trading-day excess-return-vs-Nifty (RS55), matching StockEdge's
# Breadth grid columns one-for-one instead of approximating them.
#
# Still a proxy in one sense: StockEdge's own "RS 55" rating formula
# isn't published, so ours is the same excess-return-vs-benchmark math
# the scanner already uses for RS1m/RS3m/RS6m (utils/scoring_core.py's
# _rs()), just evaluated at a 55-bar window instead of 21/63/126. The
# RSI>50 and SMA20/50/100 columns are exact, not proxies.
_RS_LOOKBACK_BARS = 55


def _stock_close_series(history: dict, symbol: str) -> "pd.Series | None":
    df = history.get(symbol)
    if df is None or df.empty:
        return None
    close_col = "close" if "close" in df.columns else ("Close" if "Close" in df.columns else None)
    if close_col is None:
        return None
    s = df[close_col].dropna()
    return s if not s.empty else None


def _sma_above_flags(closes: "pd.Series") -> dict:
    """{'above_sma20': bool, 'above_sma50': bool, 'above_sma100': bool} —
    a span is simply omitted if there isn't enough history for it yet."""
    if closes is None or closes.empty:
        return {}
    last = float(closes.iloc[-1])
    out = {}
    for span in (20, 50, 100):
        if len(closes) >= span:
            sma = float(closes.tail(span).mean())
            out[f"above_sma{span}"] = last >= sma
    return out


def _rs55(closes: "pd.Series", nifty: "pd.Series", bars: int = _RS_LOOKBACK_BARS) -> "float | None":
    """Stock return minus Nifty return over the trailing `bars` trading
    days — same excess-return-vs-benchmark math as scoring_core.py's
    _rs(), just at StockEdge's 55-bar window instead of 21/63/126."""
    if closes is None or nifty is None or len(closes) <= bars:
        return None
    aligned = nifty.reindex(closes.index).ffill().dropna()
    if len(aligned) <= bars:
        return None
    c_now, c_ago = float(closes.iloc[-1]), float(closes.iloc[-1 - bars])
    n_now, n_ago = float(aligned.iloc[-1]), float(aligned.iloc[-1 - bars])
    if c_ago <= 0 or n_ago <= 0:
        return None
    return (c_now / c_ago - 1) - (n_now / n_ago - 1)


def compute_stockedge_breadth(df_aug: pd.DataFrame, symbol_col: str = "Stock",
                               source: str = "yfinance") -> pd.DataFrame:
    """
    StockEdge-matching Breadth grid: one row per sector with
    PctRs55Positive, PctRsiAbove50, PctAboveSma20, PctAboveSma50,
    PctAboveSma100, BreadthScore (mean of the five, 0-100), BreadthBucket,
    StockCount.

    Reuses the scanner's own RAM history cache (history_store.
    get_live_history_cached) and Nifty benchmark (scanner_engine.
    fetch_nifty) — both already warm from the scan that produced df_aug in
    the common case, so this doesn't re-fetch price data from the network
    on every dashboard render.
    """
    cols = ["Sector", "PctRs55Positive", "PctRsiAbove50", "PctAboveSma20",
            "PctAboveSma50", "PctAboveSma100", "BreadthScore", "BreadthBucket", "StockCount"]
    empty = pd.DataFrame(columns=cols)
    if df_aug is None or df_aug.empty or symbol_col not in df_aug.columns:
        return empty

    from utils.history_store import get_live_history_cached
    from utils.scanner_engine import fetch_nifty

    rsi_col = "RSI" if "RSI" in df_aug.columns else ("_rsi" if "_rsi" in df_aug.columns else None)
    work = df_aug[[c for c in (symbol_col, rsi_col) if c]].copy()
    work["_sector"] = work[symbol_col].astype(str).map(get_sector)

    symbols = work[symbol_col].astype(str).unique().tolist()
    try:
        history = get_live_history_cached(symbols, years=1.0, source=source)
    except Exception:
        history = {}
    nifty = fetch_nifty(period="1y", source=source)
    nifty = nifty if nifty is not None and not nifty.empty else None

    per_stock = {}
    for sym in symbols:
        closes = _stock_close_series(history, sym)
        flags = _sma_above_flags(closes)
        rs55 = _rs55(closes, nifty) if closes is not None else None
        per_stock[sym] = {**flags, "rs55": rs55}

    rows = []
    for sector, grp in work.groupby("_sector"):
        n = len(grp)
        if n == 0:
            continue
        syms = grp[symbol_col].astype(str).tolist()
        pct_rsi = float((pd.to_numeric(grp[rsi_col], errors="coerce") > 50).mean() * 100) if rsi_col else 0.0

        def _pct(key):
            vals = [per_stock[s].get(key) for s in syms if per_stock.get(s, {}).get(key) is not None]
            return round(float(sum(1 for v in vals if v) / len(vals) * 100), 1) if vals else None

        rs55_vals = [per_stock[s]["rs55"] for s in syms if per_stock.get(s, {}).get("rs55") is not None]
        pct_rs55 = round(float(sum(1 for v in rs55_vals if v > 0) / len(rs55_vals) * 100), 1) if rs55_vals else 0.0
        pct_sma20 = _pct("above_sma20") or 0.0
        pct_sma50 = _pct("above_sma50") or 0.0
        pct_sma100 = _pct("above_sma100") or 0.0

        breadth = round((pct_rsi + pct_rs55 + pct_sma20 + pct_sma50 + pct_sma100) / 5.0, 1)
        rows.append({
            "Sector": sector,
            "PctRs55Positive": pct_rs55,
            "PctRsiAbove50": round(pct_rsi, 1),
            "PctAboveSma20": pct_sma20,
            "PctAboveSma50": pct_sma50,
            "PctAboveSma100": pct_sma100,
            "BreadthScore": breadth,
            "BreadthBucket": _se_score_bucket(breadth),
            "StockCount": n,
        })
    return pd.DataFrame(rows, columns=cols)


# ── 1M/3M/6M Momentum Scores (StockEdge Scores tab match) ────────────
# The scanner already computes per-stock RS1m/RS3m/RS6m (excess return
# vs Nifty over 21/63/126 bars — see scoring_core.py's _rs()), so no new
# price-history fetch is needed here at all; this just aggregates those
# existing columns per sector and rescales them onto StockEdge's 0-100
# score scale.
#
# The 0-100 SCALE itself is our own — StockEdge doesn't publish the
# formula behind its Momentum Score, so a sector averaging +8% excess
# return over a window being called "score 70" is a judgment call, not a
# reproduction of their math. The Bearish(0-40)/Neutral(41-60)/
# Bullish(61-100) bucket cutoffs are StockEdge's own and are reused as-is.
_MOMENTUM_SCALE_PCT = 20.0  # a sector at +/-20% avg excess return maps to the 0/100 ends


def _pct_to_score(pct: float) -> float:
    return round(max(0.0, min(100.0, 50.0 + (pct / _MOMENTUM_SCALE_PCT) * 50.0)), 1)


def compute_sector_momentum_scores(df_aug: pd.DataFrame, symbol_col: str = "Stock") -> pd.DataFrame:
    """
    One row per sector: Sector, Momentum1M/3M/6M (0-100 scores) and their
    Bucket columns (Bearish/Neutral/Bullish), StockCount. Built entirely
    from df_aug's existing RS1m/RS3m/RS6m columns (already computed by
    the scanner for every stock) — no extra fetch or computation needed.
    """
    cols = ["Sector", "Momentum1M", "Momentum1MBucket", "Momentum3M", "Momentum3MBucket",
            "Momentum6M", "Momentum6MBucket", "StockCount"]
    empty = pd.DataFrame(columns=cols)
    if df_aug is None or df_aug.empty or symbol_col not in df_aug.columns:
        return empty
    needed = ("RS1m", "RS3m", "RS6m")
    if not any(c in df_aug.columns for c in needed):
        return empty

    work = df_aug.copy()
    work["_sector"] = work[symbol_col].astype(str).map(get_sector)

    rows = []
    for sector, grp in work.groupby("_sector"):
        n = len(grp)
        if n == 0:
            continue
        row = {"Sector": sector, "StockCount": n}
        for label, col in (("Momentum1M", "RS1m"), ("Momentum3M", "RS3m"), ("Momentum6M", "RS6m")):
            if col in grp.columns:
                avg_pct = float(pd.to_numeric(grp[col], errors="coerce").mean())
                score = _pct_to_score(avg_pct)
            else:
                score = 50.0
            row[label] = score
            row[f"{label}Bucket"] = _se_score_bucket(score)
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


_DIRECTION_DEADBAND = 3.0
# Below this 20D momentum, an "Out" sector is severe enough to say EXIT
# rather than REDUCE.
_EXIT_THRESHOLD = -15.0
# Rotation Strength composite at/above which an "In" sector is a BUY
# rather than ACCUMULATE.
_BUY_THRESHOLD = 75.0


def build_sector_snapshot_rows(sector_stats: pd.DataFrame, scan_date) -> list[dict]:
    """
    Convert one day's build_sector_stats() output into rows ready for
    save_sector_snapshot(). `scan_date` is a date or ISO string.
    """
    if sector_stats is None or sector_stats.empty:
        return []
    if hasattr(scan_date, "isoformat"):
        scan_date = scan_date.isoformat()

    rows = []
    for _, r in sector_stats.iterrows():
        actionable = int(r.get("EliteCount", 0)) + int(r.get("ExecuteCount", 0)) + int(r.get("Leaders", 0))
        rows.append({
            "sector": str(r["Sector"]),
            "scan_date": scan_date,
            "avg_chg": float(r.get("AvgChg", 0.0)),
            # [Wired 2026-09-07] utils/sector_map.build_sector_stats() now
            # computes this (CV1_Leadership mean per sector, same fallback
            # chain as everywhere else). Previously always None here — see
            # that function's comments for what that silently zeroed out
            # in this module's own leadership_delta / RotationStrength.
            "avg_leadership": (
                float(r["AvgLeadership"])
                if "AvgLeadership" in r and pd.notna(r["AvgLeadership"])
                else None
            ),
            "opp_score": float(r.get("OppScore", 0.0)),
            "elite_count": int(r.get("EliteCount", 0)),
            "execute_count": int(r.get("ExecuteCount", 0)),
            "watch_count": int(r.get("WatchCount", 0)),
            "actionable_count": actionable,
            "stock_count": int(r.get("StockCount", 0)),
            "net_inflow_cr": float(r.get("NetInflowCr", 0.0)),
        })
    return rows


def _trailing(history: pd.DataFrame, sector: str, n_dates: int, col: str) -> float:
    """Sum of `col` over the trailing n_dates persisted scan dates for one sector."""
    g = history[history["sector"] == sector].sort_values("scan_date")
    if g.empty:
        return 0.0
    vals = g[col].tail(n_dates)
    return float(pd.to_numeric(vals, errors="coerce").fillna(0.0).sum())


def _delta(history: pd.DataFrame, sector: str, n_dates: int, col: str) -> float:
    """today's value minus the value n_dates snapshots ago, for one sector."""
    g = history[history["sector"] == sector].sort_values("scan_date")
    if g.empty:
        return 0.0
    series = pd.to_numeric(g[col], errors="coerce").fillna(0.0)
    today_val = float(series.iloc[-1])
    ago_val = float(series.iloc[-n_dates]) if len(series) >= n_dates else float(series.iloc[0])
    return today_val - ago_val


def _direction(mom20d: float) -> str:
    if mom20d >= _DIRECTION_DEADBAND:
        return "Rotating In"
    if mom20d <= -_DIRECTION_DEADBAND:
        return "Rotating Out"
    return "Stable"


def _suggested_action(direction: str, mom20d: float, strength: float) -> str:
    if direction == "Stable":
        return "WATCH"
    if direction == "Rotating In":
        return "BUY" if strength >= _BUY_THRESHOLD else "ACCUMULATE"
    return "EXIT" if mom20d <= _EXIT_THRESHOLD else "REDUCE"


def compute_rotation_metrics(history: pd.DataFrame, today_stats: pd.DataFrame,
                              breadth: pd.DataFrame = None) -> pd.DataFrame:
    """
    One row per sector: Sector, Mom5D, Mom20D, Direction, RotationStrength,
    SuggestedAction, NetInflow5D, DaysOfHistory (how many persisted scan
    dates back this sector's momentum actually covers), plus
    BreadthScore/BreadthBucket when `breadth` (compute_sector_breadth()
    output) is supplied.

    `history` — load_sector_snapshot_history() output (may be empty on a
    fresh install; every sector then falls back to today's single-day
    AvgChg as both Mom5D and Mom20D, Direction defaulting to Stable unless
    that single day already clears the deadband).

    StockEdge alignment: direction and RotationStrength now weight in
    cross-sectional breadth (BreadthScore, see compute_sector_breadth())
    rather than relying on the day-over-day AvgChg composite alone —
    matching StockEdge's approach of classifying a sector primarily off
    the % of its constituents confirming strength (RSI/RS/trend), with
    price momentum as a secondary input.
    """
    cols = ["Sector", "Mom5D", "Mom20D", "Direction", "RotationStrength",
            "SuggestedAction", "NetInflow5D", "DaysOfHistory",
            "BreadthScore", "BreadthBucket"]
    if today_stats is None or today_stats.empty:
        return pd.DataFrame(columns=cols)

    breadth_map = {}
    if breadth is not None and not breadth.empty:
        breadth_map = breadth.set_index("Sector")[["BreadthScore", "BreadthBucket"]].to_dict("index")

    has_history = history is not None and not history.empty and "sector" in history.columns

    rows = []
    for _, r in today_stats.iterrows():
        sector = str(r["Sector"])
        if has_history:
            n_days = int((history["sector"] == sector).sum())
            mom5d = _trailing(history, sector, 5, "avg_chg")
            mom20d = _trailing(history, sector, 20, "avg_chg")
            net_inflow_5d = _trailing(history, sector, 5, "net_inflow_cr")
            leadership_delta = _delta(history, sector, 20, "avg_leadership") if "avg_leadership" in history.columns else 0.0
            oppscore_delta = _delta(history, sector, 20, "opp_score")
        else:
            n_days = 1
            mom5d = float(r.get("AvgChg", 0.0))
            mom20d = mom5d
            net_inflow_5d = float(r.get("NetInflowCr", 0.0))
            leadership_delta = 0.0
            oppscore_delta = 0.0

        b = breadth_map.get(sector, {})
        breadth_score = b.get("BreadthScore")
        breadth_bucket = b.get("BreadthBucket")

        # Breadth (when available) is the primary strength signal, as in
        # StockEdge — the price-momentum composite is the fallback /
        # secondary weight so behaviour is unchanged when no breadth data
        # is passed in (backward compatible with existing call sites).
        strength = round(max(0.0, min(100.0,
            50.0 + 0.4 * mom20d + 0.3 * leadership_delta + 0.3 * oppscore_delta)), 1)
        if breadth_score is not None:
            strength = round(max(0.0, min(100.0, 0.6 * breadth_score + 0.4 * strength)), 1)

        direction = _direction(mom20d)
        if breadth_bucket == "Bullish" and direction != "Rotating Out":
            direction = "Rotating In"
        elif breadth_bucket == "Bearish" and direction != "Rotating In":
            direction = "Rotating Out"
        action = _suggested_action(direction, mom20d, strength)

        rows.append({
            "Sector": sector, "Mom5D": round(mom5d, 1), "Mom20D": round(mom20d, 1),
            "Direction": direction, "RotationStrength": strength,
            "SuggestedAction": action, "NetInflow5D": round(net_inflow_5d, 1),
            "DaysOfHistory": n_days,
            "BreadthScore": breadth_score, "BreadthBucket": breadth_bucket,
        })

    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("BreadthScore", ascending=False, na_position="last").reset_index(drop=True)


def compute_rotation_timeline(history: pd.DataFrame, n_snapshots: int = 5, top_n: int = 5) -> dict:
    """
    Top `top_n` sectors by AvgChg for each of the last `n_snapshots`
    persisted scan dates. Returns {"dates": [...], "ranks": [[sector,...], ...]}
    — ranks[i] is the top-N sector list for dates[i], oldest first.
    Empty dict if fewer than 2 persisted scan dates exist yet.
    """
    if history is None or history.empty or "scan_date" not in history.columns:
        return {}
    dates = sorted(history["scan_date"].unique())[-n_snapshots:]
    if len(dates) < 2:
        return {}
    ranks = []
    for d in dates:
        day = history[history["scan_date"] == d].sort_values("avg_chg", ascending=False)
        ranks.append(list(day["sector"].head(top_n)))
    return {"dates": dates, "ranks": ranks}


def compute_sector_flow(today_stats: pd.DataFrame, top_n: int = 3) -> dict:
    """Top inflow / outflow sectors today by NetInflowCr, plus the total."""
    if today_stats is None or today_stats.empty or "NetInflowCr" not in today_stats.columns:
        return {"inflow": [], "outflow": [], "net": 0.0}
    ordered = today_stats.sort_values("NetInflowCr", ascending=False)
    inflow = ordered.head(top_n)[["Sector", "NetInflowCr"]].values.tolist()
    outflow = ordered.tail(top_n).sort_values("NetInflowCr")[["Sector", "NetInflowCr"]].values.tolist()
    return {"inflow": inflow, "outflow": outflow, "net": round(float(today_stats["NetInflowCr"].sum()), 1)}


# ── Relative Rotation Graph (RRG) ─────────────────────────────────────
# JdK-INSPIRED PROXY, not the licensed RRG feed and not a live sectoral
# index: each sector is a synthetic equal-weighted composite of its
# constituents' daily returns (compounded to a 100-based index), divided by
# Nifty 50, smoothed, then z-score normalised around 100:
#   RS-Ratio    = 100 + rolling z-score of smoothed relative strength
#   RS-Momentum = 100 + rolling z-score of the smoothed RS's rate of change
# Reuses the same RAM-cached helpers as compute_stockedge_breadth()
# (history_store.get_live_history_cached + scanner_engine.fetch_nifty), so the
# common case adds no network fetch.
_RRG_COLUMNS = ["Sector", "RsRatio", "RsMomentum", "Quadrant", "PrevQuadrant",
                "Distance", "HeadingDeg", "StockCount", "Trail"]
_RRG_QUADRANT_ORDER = ("Leading", "Weakening", "Lagging", "Improving")


def _normalize_date_index(series: pd.Series) -> pd.Series:
    """Index -> naive midnight timestamps; NaT/NaN dropped, duplicate dates keep
    the last value, sorted ascending."""
    if series is None:
        return pd.Series(dtype=float)
    s = series.copy()
    idx = pd.to_datetime(s.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.isna()].dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _rrg_quadrant(rs_ratio: float, rs_momentum: float) -> str:
    if rs_ratio >= 100.0:
        return "Leading" if rs_momentum >= 100.0 else "Weakening"
    return "Improving" if rs_momentum >= 100.0 else "Lagging"


def _build_equal_weight_sector_index(history: dict, symbols: list[str],
                                      index_dates: pd.DatetimeIndex) -> "tuple[pd.Series | None, int]":
    """Equal-weighted composite: mean daily return across symbols (series with
    < 10 bars skipped), compounded to a 100-based index on `index_dates`. A date
    with no constituent return counts as a flat day. Returns (index, constituents used)."""
    rets = []
    for sym in symbols:
        closes = _stock_close_series(history, sym)
        if closes is None:
            continue
        closes = _normalize_date_index(closes)
        if len(closes) < 10:
            continue
        rets.append(closes.pct_change().reindex(index_dates))
    if not rets:
        return None, 0
    mean_ret = pd.concat(rets, axis=1).mean(axis=1, skipna=True).fillna(0.0)
    return (1.0 + mean_ret).cumprod() * 100.0, len(rets)


def _zscore_centered(s: pd.Series, window: int) -> pd.Series:
    sd = s.rolling(window, min_periods=window).std(ddof=0).replace(0.0, np.nan)
    return 100.0 + (s - s.rolling(window, min_periods=window).mean()) / sd


def compute_sector_rrg(df_aug: pd.DataFrame, symbol_col: str = "Stock", timeframe: str = "W",
                        trail_len: int = 5, rs_window: "int | None" = None,
                        mom_window: "int | None" = None, source: str = "yfinance",
                        history: "dict | None" = None, nifty: "pd.Series | None" = None) -> pd.DataFrame:
    """One row per sector: Sector, RsRatio, RsMomentum (latest point), Quadrant,
    PrevQuadrant (quadrant one point earlier), Distance (from 100,100),
    HeadingDeg (direction of the last segment, 0 = east / +RS-Ratio, 90 = north /
    +RS-Momentum, counter-clockwise, 0-360), StockCount, Trail (oldest -> newest
    list of {"date","rs_ratio","rs_momentum"}). Sorted Leading, Weakening, Lagging,
    Improving, then Distance descending. Empty frame (exact columns) on empty
    input or insufficient history."""
    empty = pd.DataFrame(columns=_RRG_COLUMNS)
    tf = "D" if str(timeframe).upper().startswith("D") else "W"
    trail_len = max(2, int(trail_len))
    rs_w = int(rs_window) if rs_window else (10 if tf == "W" else 20)
    mom_w = int(mom_window) if mom_window else 10
    smooth_span = 3 if tf == "W" else 5
    roc_step = 1 if tf == "W" else 5

    if df_aug is None or df_aug.empty or symbol_col not in df_aug.columns:
        return empty
    work = df_aug[[symbol_col]].copy()   # only the symbol column is needed -- don't copy the whole scan frame
    work["_sector"] = work[symbol_col].astype(str).map(get_sector)
    symbols = work[symbol_col].astype(str).unique().tolist()

    if history is None:
        try:
            from utils.history_store import get_live_history_cached
            history = get_live_history_cached(symbols, years=1.0, source=source)
        except Exception:
            history = {}
    if not history:
        return empty
    if nifty is None:
        try:
            from utils.scanner_engine import fetch_nifty
            nifty = fetch_nifty(period="1y", source=source)
        except Exception:
            nifty = None
    if isinstance(nifty, pd.DataFrame):
        col = next((c for c in ("close", "Close") if c in nifty.columns), None)
        nifty = nifty[col] if col else None
    if nifty is None or len(nifty) == 0:
        return empty
    bench = _normalize_date_index(pd.Series(nifty))
    if len(bench) < 2:
        return empty
    bench_tf = bench.resample("W-FRI").last().dropna() if tf == "W" else bench

    rows = []
    for sector, grp in work.groupby("_sector"):
        syms = grp[symbol_col].astype(str).tolist()
        idx, n_used = _build_equal_weight_sector_index(history, syms, bench.index)
        if idx is None:
            continue
        sec_tf = idx.resample("W-FRI").last().dropna() if tf == "W" else idx
        common = sec_tf.index.intersection(bench_tf.index)
        if len(common) < 2:
            continue
        rs_smooth = (100.0 * (sec_tf.loc[common] / bench_tf.loc[common])
                     ).ewm(span=smooth_span, adjust=False).mean()
        rs_ratio = _zscore_centered(rs_smooth, rs_w)
        rs_mom = _zscore_centered(rs_smooth.pct_change(roc_step), mom_w)
        pts = (pd.DataFrame({"rr": rs_ratio, "rm": rs_mom})
               .replace([np.inf, -np.inf], np.nan).dropna().tail(trail_len))
        if len(pts) < 2:
            continue
        trail = [{"date": d.strftime("%Y-%m-%d"), "rs_ratio": round(float(r.rr), 3),
                  "rs_momentum": round(float(r.rm), 3)} for d, r in pts.iterrows()]
        last, prev = trail[-1], trail[-2]
        dx, dy = last["rs_ratio"] - prev["rs_ratio"], last["rs_momentum"] - prev["rs_momentum"]
        rows.append({
            "Sector": str(sector),
            "RsRatio": round(last["rs_ratio"], 2), "RsMomentum": round(last["rs_momentum"], 2),
            "Quadrant": _rrg_quadrant(last["rs_ratio"], last["rs_momentum"]),
            "PrevQuadrant": _rrg_quadrant(prev["rs_ratio"], prev["rs_momentum"]),
            "Distance": round(math.hypot(last["rs_ratio"] - 100.0, last["rs_momentum"] - 100.0), 2),
            "HeadingDeg": round(math.degrees(math.atan2(dy, dx)) % 360.0, 1),
            "StockCount": int(n_used), "Trail": trail,
        })
    if not rows:
        return empty
    out = pd.DataFrame(rows, columns=_RRG_COLUMNS)
    out["_q"] = out["Quadrant"].map({q: i for i, q in enumerate(_RRG_QUADRANT_ORDER)})
    return (out.sort_values(["_q", "Distance"], ascending=[True, False])
            .drop(columns="_q").reset_index(drop=True))
