"""Sector board: per-sector L / C / EQ, breadth, and executable/actionable stocks.

Replaces the old READY / PCA / EM columns with the three CV4 scores the rest
of the app already ranks on:
    L  = mean Leadership      (CV1_Leadership    -> Legacy_ -> DE_ fallback)
    C  = mean Conviction      (CV1_Conviction    -> Legacy_ -> DE_ fallback)
    EQ = mean Entry Quality   (CV1_EntryQuality  -> Legacy_ -> DE_ fallback)

Stock chips are tagged with the scanner's own tier instead of STR/BUY:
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
_COLS = {
    "L":  ("CV1_Leadership", "Legacy_Leadership", "DE_Leadership"),
    "C":  ("CV1_Conviction", "Legacy_Conviction", "DE_Conviction"),
    "EQ": ("CV1_EntryQuality", "Legacy_EntryQuality", "DE_EntryQuality"),
}


def _first_col(df: pd.DataFrame, names) -> str | None:
    return next((c for c in names if c in df.columns), None)


def _num(df: pd.DataFrame, col: str | None) -> pd.Series:
    if col is None:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def build_sector_actionable(df: pd.DataFrame, max_chips: int = 3) -> pd.DataFrame:
    """One row per sector: Sector, L, C, EQ, AdvancingPct, ExecutableCount,
    ActionableCount, Stocks (list of chip dicts, best Leadership first)."""
    cols = ["Sector", "L", "C", "EQ", "AdvancingPct", "ExecutableCount",
            "ActionableCount", "Stocks"]
    if df is None or df.empty or "Stock" not in df.columns:
        return pd.DataFrame(columns=cols)

    w = df.copy()
    w["_sector"] = w["Stock"].astype(str).map(get_sector)
    for key, names in _COLS.items():
        w[f"_{key}"] = _num(w, _first_col(w, names))
    w["_chg"] = _num(w, "%Chg" if "%Chg" in w.columns else None)
    price_col = _first_col(w, ("LTP", "CMP", "Entry"))
    w["_px"] = _num(w, price_col)
    rec = w["Recommendation"] if "Recommendation" in w.columns else pd.Series("", index=w.index)

    rows = []
    for sector, g in w.groupby("_sector"):
        r = rec.loc[g.index]
        qual = g[r.isin(EXECUTABLE_TIERS + ACTIONABLE_TIERS)].copy()
        qual["_rec"] = r.loc[qual.index]
        # Executable first, then by Leadership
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
            "L":  None if g["_L"].dropna().empty else round(float(g["_L"].mean()), 0),
            "C":  None if g["_C"].dropna().empty else round(float(g["_C"].mean()), 0),
            "EQ": None if g["_EQ"].dropna().empty else round(float(g["_EQ"].mean()), 0),
            "AdvancingPct": round(100.0 * float((g["_chg"] > 0).sum()) / n, 0) if (n and has_chg) else None,
            "ExecutableCount": int(r.isin(EXECUTABLE_TIERS).sum()),
            "ActionableCount": int(r.isin(ACTIONABLE_TIERS).sum()),
            "Stocks": chips,
        })
    out = pd.DataFrame(rows, columns=cols)
    # Sectors with executable setups first, then actionable, then Leadership
    return out.sort_values(["ExecutableCount", "ActionableCount", "L"],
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
    """Table matching the layout: SECTOR | L | C | EQ | ADVANCING | EXECUTABLE / ACTIONABLE STOCKS."""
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
                 f'{cell(r["L"])}{cell(r["C"])}{cell(r["EQ"])}'
                 f'<td style="text-align:right;">{adv_cell}</td><td>{chips}</td></tr>')
    return (
        '<div class="sr-panel"><div class="sr-panel-title">SECTORS — EXECUTABLE &amp; ACTIONABLE</div>'
        '<table class="sr-table sr-act-table"><tr><th>SECTOR</th>'
        '<th title="Avg Leadership">L</th><th title="Avg Conviction">C</th>'
        '<th title="Avg Entry Quality">EQ</th><th>ADVANCING</th>'
        '<th>EXECUTABLE / ACTIONABLE STOCKS</th></tr>'
        f'{body}</table>'
        '<div style="font-size:0.65rem;color:#8b949e;margin-top:8px;">'
        'L / C / EQ = sector average Leadership / Conviction / Entry Quality. '
        'EXECUTABLE = Execute/Elite tier; ACTIONABLE = Actionable tier. '
        'Advancing = % of sector stocks up today.</div></div>'
    )
