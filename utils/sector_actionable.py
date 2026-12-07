"""Sector board: sector strength scores + executable/actionable stocks.

The three score columns are the sector-level scores already shown elsewhere
on the Sectors page, not new formulas:
    STRENGTH = RotationStrength (Sector Rotation Dashboard: 60% breadth +
               40% momentum/leadership/opportunity composite, 0-100)
    BREADTH  = StockEdge-style BreadthScore (mean % of stocks clearing
               RS55>0 / RSI>50 / SMA20 / SMA50 / SMA100, 0-100)
    MOMENTUM = StockEdge-style 3M momentum score (0-100; 61+ Bullish,
               40- Bearish)

Stock chips are tagged with the scanner's own tier:
    Execute / Elite -> "EXECUTABLE"   (ready to trade now)
    Actionable      -> "ACTIONABLE"   (qualifies, wait for the trigger)
"""
from __future__ import annotations

import html

import pandas as pd

from utils.sector_map import get_sector

EXECUTABLE_TIERS = ("Elite", "Execute")
ACTIONABLE_TIERS = ("Actionable",)
_TIER_BADGE = {
    "Elite":      ("ELITE", "#3fb950"),
    "Execute":    ("EXECUTABLE", "#3fb950"),
    "Actionable": ("ACTIONABLE", "#d29922"),
}
_LEADERSHIP_COLS = ("CV1_Leadership", "Legacy_Leadership", "DE_Leadership")


def _first_col(df: pd.DataFrame, names) -> str | None:
    return next((c for c in names if c in df.columns), None)


def _num(df: pd.DataFrame, col: str | None) -> pd.Series:
    if col is None:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def _score_map(frame, col) -> dict:
    if frame is None or frame.empty or col not in frame.columns or "Sector" not in frame.columns:
        return {}
    vals = pd.to_numeric(frame[col], errors="coerce")
    return {str(k): (None if pd.isna(v) else round(float(v), 0))
            for k, v in zip(frame["Sector"], vals)}


def build_sector_actionable(df: pd.DataFrame, rotation_metrics: pd.DataFrame = None,
                            se_breadth: pd.DataFrame = None, se_momentum: pd.DataFrame = None,
                            max_chips: int = 3) -> pd.DataFrame:
    """One row per sector: Sector, Strength, Breadth, Momentum, AdvancingPct,
    ExecutableCount, ActionableCount, Stocks (chip dicts, executable first,
    then best Leadership). Score columns come from the already-computed
    rotation / StockEdge frames and are None when a frame isn't supplied."""
    cols = ["Sector", "Strength", "Breadth", "Momentum", "AdvancingPct",
            "ExecutableCount", "ActionableCount", "Stocks"]
    if df is None or df.empty or "Stock" not in df.columns:
        return pd.DataFrame(columns=cols)

    strength = _score_map(rotation_metrics, "RotationStrength")
    breadth = _score_map(se_breadth, "BreadthScore") or _score_map(rotation_metrics, "BreadthScore")
    momentum = _score_map(se_momentum, "Momentum3M")

    w = df.copy()
    w["_sector"] = w["Stock"].astype(str).map(get_sector)
    w["_L"] = _num(w, _first_col(w, _LEADERSHIP_COLS))
    w["_chg"] = _num(w, "%Chg" if "%Chg" in w.columns else None)
    w["_px"] = _num(w, _first_col(w, ("LTP", "CMP", "Entry")))
    rec = w["Recommendation"] if "Recommendation" in w.columns else pd.Series("", index=w.index)

    rows = []
    for sector, g in w.groupby("_sector"):
        r = rec.loc[g.index]
        qual = g[r.isin(EXECUTABLE_TIERS + ACTIONABLE_TIERS)].copy()
        qual["_rec"] = r.loc[qual.index]
        qual["_rank"] = qual["_rec"].isin(EXECUTABLE_TIERS).map({True: 0, False: 1})
        qual = qual.sort_values(["_rank", "_L"], ascending=[True, False])
        chips = [{
            "symbol": str(x["Stock"]), "tier": x["_rec"],
            "price": None if pd.isna(x["_px"]) else float(x["_px"]),
            "chg": None if pd.isna(x["_chg"]) else float(x["_chg"]),
        } for _, x in qual.head(max_chips).iterrows()]
        n = len(g)
        has_chg = g["_chg"].notna().any()
        rows.append({
            "Sector": sector,
            "Strength": strength.get(str(sector)),
            "Breadth": breadth.get(str(sector)),
            "Momentum": momentum.get(str(sector)),
            "AdvancingPct": round(100.0 * float((g["_chg"] > 0).sum()) / n, 0) if (n and has_chg) else None,
            "ExecutableCount": int(r.isin(EXECUTABLE_TIERS).sum()),
            "ActionableCount": int(r.isin(ACTIONABLE_TIERS).sum()),
            "Stocks": chips,
        })
    out = pd.DataFrame(rows, columns=cols)
    # Strongest sectors first; ties broken by executable then actionable count
    return out.sort_values(["Strength", "ExecutableCount", "ActionableCount"],
                           ascending=[False, False, False], na_position="last").reset_index(drop=True)


def _score_color(v) -> str:
    if v is None or pd.isna(v):
        return "#8b949e"
    return "#3fb950" if v >= 60 else "#d29922" if v >= 45 else "#f85149"


def _chip_html(c: dict) -> str:
    label, color = _TIER_BADGE.get(c["tier"], (str(c["tier"]).upper(), "#8b949e"))
    px = "—" if c["price"] is None else f'{c["price"]:,.0f}'
    chg = c["chg"]
    chg_txt = "—" if chg is None else f'{"+" if chg >= 0 else ""}{chg:.1f}%'
    chg_cls = "sr-pos" if (chg or 0) >= 0 else "sr-neg"
    return (
        f'<span class="sr-chip" style="border-color:{color}">'
        f'<b>{html.escape(c["symbol"])}</b> '
        f'<span class="sr-chip-badge" style="color:{color};border-color:{color}">{label}</span><br>'
        f'<span class="sr-chip-sub">{px} <span class="{chg_cls}">{chg_txt}</span></span></span>'
    )


def sector_actionable_html(board: pd.DataFrame) -> str:
    """Table matching the layout: SECTOR | STRENGTH | BREADTH | MOMENTUM | ADVANCING | EXECUTABLE / ACTIONABLE STOCKS."""
    if board is None or board.empty:
        return ""
    body = ""
    for _, r in board.iterrows():
        def cell(v):
            return (f'<td style="color:{_score_color(v)};font-weight:700;text-align:right;">'
                    f'{"—" if v is None or pd.isna(v) else f"{v:.0f}"}</td>')
        adv = r["AdvancingPct"]
        adv_cell = ('—' if adv is None or pd.isna(adv) else
                    f'<span style="color:{"#3fb950" if adv >= 60 else "#d29922" if adv >= 40 else "#f85149"}">{adv:.0f}%</span>')
        chips = "".join(_chip_html(c) for c in r["Stocks"]) or '<span class="sr-chip-sub">none qualifying</span>'
        counts = (f'<span class="sr-chip-sub">{r["ExecutableCount"]} exec · {r["ActionableCount"]} act</span>')
        body += (f'<tr><td><b>{html.escape(str(r["Sector"]))}</b><br>{counts}</td>'
                 f'{cell(r["Strength"])}{cell(r["Breadth"])}{cell(r["Momentum"])}'
                 f'<td style="text-align:right;">{adv_cell}</td><td>{chips}</td></tr>')
    return (
        '<div class="sr-panel"><div class="sr-panel-title">SECTORS — EXECUTABLE &amp; ACTIONABLE</div>'
        '<table class="sr-table sr-act-table"><tr><th>SECTOR</th>'
        '<th title="Rotation Strength (0-100)">STRENGTH</th>'
        '<th title="StockEdge-style breadth score (0-100)">BREADTH</th>'
        '<th title="StockEdge-style 3M momentum score (0-100)">MOMENTUM</th><th>ADVANCING</th>'
        '<th>EXECUTABLE / ACTIONABLE STOCKS</th></tr>'
        f'{body}</table>'
        '<div style="font-size:0.65rem;color:#8b949e;margin-top:8px;">'
        'STRENGTH = Rotation Strength; BREADTH / MOMENTUM = StockEdge-style breadth and 3M momentum scores (all 0-100, 61+ bullish). '
        'EXECUTABLE = Execute/Elite tier; ACTIONABLE = Actionable tier. '
        'Advancing = % of sector stocks up today.</div></div>'
    )
