"""Sector Rotation Command Center — one consolidated view of the Sectors page.

Everything here is a *roll-up of numbers the Sectors page already computes*;
nothing is re-derived from price history and no scoring/threshold in the
scanner is touched. Inputs are the frames pages/sectors.py already has:

    df               scan result frame (df_aug)
    sector_stats     utils.sector_map.build_sector_stats(df)
    history          load_sector_snapshot_history() (may be empty)
    rotation_metrics utils.sector_rotation.compute_rotation_metrics(...)
    se_breadth       utils.sector_rotation.compute_stockedge_breadth(df)
    se_momentum      utils.sector_rotation.compute_sector_momentum_scores(df)

Page metric  ->  where it lands here
    Rotation Strength / Direction / Suggested Action / 5D+20D momentum
                                             -> master table (rotation_metrics)
    Breadth: RS55>0, RSI>50, SMA20/50/100    -> master table (se_breadth)
    1M / 3M / 6M momentum scores             -> master table + rotation map (se_momentum)
    Today's Sector Flow (proxy, Cr)          -> master table + KPI card
    Rotation Timeline (rank vs prev scan)    -> master table "Rank Δ"
    Executable / Actionable board            -> full per-sector stock lists with trade plan

NEW (derived, display-only — see _phase / _alignment):
    Phase     Leading / Weakening / Improving / Lagging, an RRG-style read built
              from the 3M momentum score (level, 50 = in line with Nifty) and
              1M-minus-3M (is that strength accelerating or fading).
    Signal    whether Phase and the page's Direction agree (Confirmed / Mixed).
    Alignment per stock: sector Tailwind / Neutral / Headwind.

Same honesty convention as sector_rotation.py: Phase and the 0-100 momentum
scores are proxies built from excess-return-vs-Nifty, not a published index.
"""
from __future__ import annotations

import html

import pandas as pd

from utils.sector_actionable import ACTIONABLE_TIERS, EXECUTABLE_TIERS, _LEADERSHIP_COLS
from utils.sector_map import get_sector

_CONVICTION_COLS = ("CV1_Conviction", "Legacy_Conviction", "DE_Conviction")
_EQ_COLS = ("CV1_EntryQuality", "Legacy_EntryQuality", "DE_EntryQuality")
_PRICE_COLS = ("LTP", "CMP", "Price", "Entry")
_DEAD_PLAN_STATES = ("T1_HIT", "CLOSED", "EXPIRED")

_TIER_ORDER = {"Elite": 0, "Execute": 1, "Actionable": 2}
_ALIGN_ORDER = {"Tailwind": 0, "Neutral": 1, "Headwind": 2}
_PHASE_ORDER = ("Leading", "Improving", "Weakening", "Lagging")
_PHASE_STYLE = {          # colour, one-line meaning
    "Leading":   ("#3fb950", "Strong & accelerating"),
    "Improving": ("#58a6ff", "Weak but accelerating"),
    "Weakening": ("#d29922", "Strong but fading"),
    "Lagging":   ("#f85149", "Weak & fading"),
    "n/a":       ("#8b949e", "No momentum data"),
}
_DIR_COLOR = {"Rotating In": "#3fb950", "Stable": "#d29922", "Rotating Out": "#f85149"}

MASTER_COLUMNS = [
    "Sector", "Stocks", "Phase", "Signal", "Direction", "Action", "Strength",
    "Breadth", "Rs55", "Rsi50", "Sma20", "Sma50", "Sma100",
    "Mom1M", "Mom3M", "Mom6M", "Mom5D", "Mom20D",
    "AvgChg", "AdvancingPct", "FlowToday", "Flow5D",
    "RankToday", "RankPrev", "RankChg", "AvgLeadership", "OppScore",
    "Executable", "Actionable",
]


# ── small helpers ───────────────────────────────────────────────────
def _first_col(df: pd.DataFrame, names) -> str | None:
    return next((c for c in names if c in df.columns), None)


def _num(df: pd.DataFrame, col: str | None) -> pd.Series:
    if col is None:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def _pos(s: pd.Series) -> pd.Series:
    """Numeric series where non-positive values (unset plan levels are 0) become NaN."""
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s > 0)


def _lookup(frame: pd.DataFrame | None, col: str) -> dict:
    """{sector: value-or-None} for one column of a per-sector frame."""
    if frame is None or frame.empty or col not in frame.columns or "Sector" not in frame.columns:
        return {}
    vals = pd.to_numeric(frame[col], errors="coerce") if col not in (
        "Direction", "SuggestedAction") else frame[col]
    out = {}
    for k, v in zip(frame["Sector"].astype(str), vals):
        out[k] = None if (not isinstance(v, str) and pd.isna(v)) else v
    return out


def _nz(v):
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


# ── derived labels ──────────────────────────────────────────────────
def _phase(mom3m, mom1m) -> str:
    """RRG-style quadrant from the page's own momentum scores.
    Level  = 3M score vs 50 (50 == in line with Nifty).
    Trend  = 1M score minus 3M score (>= 0 -> strength is accelerating)."""
    if mom3m is None or mom1m is None:
        return "n/a"
    strong = mom3m >= 50.0
    rising = (mom1m - mom3m) >= 0.0
    if strong:
        return "Leading" if rising else "Weakening"
    return "Improving" if rising else "Lagging"


def _signal(phase: str, direction: str | None) -> str:
    """Do the RS-based Phase and the page's breadth/price Direction agree?"""
    bull = phase in ("Leading", "Improving") and direction == "Rotating In"
    bear = phase in ("Lagging", "Weakening") and direction == "Rotating Out"
    if bull:
        return "Confirmed ↑"
    if bear:
        return "Confirmed ↓"
    return "Mixed"


def _alignment(phase: str, direction: str | None) -> str:
    score = (1 if direction == "Rotating In" else -1 if direction == "Rotating Out" else 0)
    score += (1 if phase == "Leading" else -1 if phase == "Lagging" else 0)
    return "Tailwind" if score >= 1 else "Headwind" if score <= -1 else "Neutral"


def _rank_maps(history: pd.DataFrame, sector_stats: pd.DataFrame) -> tuple[dict, dict]:
    """(today_rank, prev_rank) by AvgChg, 1 = best. Uses persisted history when it has
    >= 2 scan dates (same basis as the Rotation Timeline); otherwise today's
    sector_stats only and no previous rank."""
    def _ranks(frame, sector_col, chg_col):
        f = frame.sort_values(chg_col, ascending=False)
        return {str(s): i for i, s in enumerate(f[sector_col], start=1)}

    if history is not None and not history.empty and {"scan_date", "sector", "avg_chg"} <= set(history.columns):
        dates = sorted(history["scan_date"].unique())
        if len(dates) >= 2:
            today = history[history["scan_date"] == dates[-1]]
            prev = history[history["scan_date"] == dates[-2]]
            return _ranks(today, "sector", "avg_chg"), _ranks(prev, "sector", "avg_chg")
        if len(dates) == 1:
            return _ranks(history, "sector", "avg_chg"), {}
    if sector_stats is not None and not sector_stats.empty and "AvgChg" in sector_stats.columns:
        return _ranks(sector_stats, "Sector", "AvgChg"), {}
    return {}, {}


# ── master sector table ─────────────────────────────────────────────
def build_sector_master(df: pd.DataFrame, sector_stats: pd.DataFrame = None,
                        history: pd.DataFrame = None, rotation_metrics: pd.DataFrame = None,
                        se_breadth: pd.DataFrame = None, se_momentum: pd.DataFrame = None) -> pd.DataFrame:
    """One row per sector carrying every metric on the Sectors page (see MASTER_COLUMNS),
    ordered strongest first (Rotation Strength, then executable count)."""
    if df is None or df.empty or "Stock" not in df.columns:
        return pd.DataFrame(columns=MASTER_COLUMNS)

    w = df.copy()
    w["_sector"] = w["Stock"].astype(str).map(get_sector)
    rec = w["Recommendation"] if "Recommendation" in w.columns else pd.Series("", index=w.index)

    st_ = sector_stats if sector_stats is not None else pd.DataFrame()
    rm, sb, sm = rotation_metrics, se_breadth, se_momentum
    strength, direction, action = _lookup(rm, "RotationStrength"), _lookup(rm, "Direction"), _lookup(rm, "SuggestedAction")
    mom5, mom20, flow5 = _lookup(rm, "Mom5D"), _lookup(rm, "Mom20D"), _lookup(rm, "NetInflow5D")
    breadth = _lookup(sb, "BreadthScore") or _lookup(rm, "BreadthScore")
    rs55, rsi50 = _lookup(sb, "PctRs55Positive"), _lookup(sb, "PctRsiAbove50")
    sma20, sma50, sma100 = _lookup(sb, "PctAboveSma20"), _lookup(sb, "PctAboveSma50"), _lookup(sb, "PctAboveSma100")
    m1, m3, m6 = _lookup(sm, "Momentum1M"), _lookup(sm, "Momentum3M"), _lookup(sm, "Momentum6M")
    avg_chg, flow_today = _lookup(st_, "AvgChg"), _lookup(st_, "NetInflowCr")
    avg_lead, opp = _lookup(st_, "AvgLeadership"), _lookup(st_, "OppScore")
    adv, n_stk = _lookup(st_, "Advancing"), _lookup(st_, "StockCount")
    rank_today, rank_prev = _rank_maps(history, st_)

    rows = []
    for sector, g in w.groupby("_sector"):
        s = str(sector)
        r = rec.loc[g.index]
        n = len(g)
        phase = _phase(_nz(m3.get(s)), _nz(m1.get(s)))
        d = direction.get(s)
        rt, rp = rank_today.get(s), rank_prev.get(s)
        rows.append({
            "Sector": s, "Stocks": int(n_stk.get(s) or n),
            "Phase": phase, "Signal": _signal(phase, d), "Direction": d, "Action": action.get(s),
            "Strength": strength.get(s), "Breadth": breadth.get(s),
            "Rs55": rs55.get(s), "Rsi50": rsi50.get(s),
            "Sma20": sma20.get(s), "Sma50": sma50.get(s), "Sma100": sma100.get(s),
            "Mom1M": m1.get(s), "Mom3M": m3.get(s), "Mom6M": m6.get(s),
            "Mom5D": mom5.get(s), "Mom20D": mom20.get(s),
            "AvgChg": avg_chg.get(s),
            "AdvancingPct": (round(100.0 * float(adv[s]) / float(n_stk.get(s) or n), 0)
                              if adv.get(s) is not None else None),
            "FlowToday": flow_today.get(s), "Flow5D": flow5.get(s),
            "RankToday": rt, "RankPrev": rp,
            "RankChg": (rp - rt) if (rt is not None and rp is not None) else None,  # + = moved up
            "AvgLeadership": avg_lead.get(s), "OppScore": opp.get(s),
            "Executable": int(r.isin(EXECUTABLE_TIERS).sum()),
            "Actionable": int(r.isin(ACTIONABLE_TIERS).sum()),
        })
    out = pd.DataFrame(rows, columns=MASTER_COLUMNS)
    return out.sort_values(["Strength", "Executable", "Actionable"], ascending=[False, False, False],
                           na_position="last").reset_index(drop=True)


# ── executable / actionable stock lists ─────────────────────────────
PICK_COLUMNS = [
    "Sector", "Stock", "Status", "Tier", "Alignment", "Setup", "PlanStatus",
    "Price", "ChgPct", "Entry", "SL", "T1", "T2", "RiskPct", "RR",
    "Leadership", "Conviction", "EntryQuality", "Composite",
    "RS", "RSI", "VolRatio", "SectorPhase", "SectorDirection", "SectorStrength",
]


def build_sector_picks(df: pd.DataFrame, master: pd.DataFrame, hide_dead_plans: bool = True) -> pd.DataFrame:
    """Every Elite / Execute / Actionable stock, tagged with its sector's state and its
    trade plan. Plan levels prefer the frozen setup-persistence levels
    (EntryLocked/SLLocked/T1Locked/T2Locked) and fall back to the live scan columns
    (Entry/SL/T1/T2). R:R and Risk% are computed from the levels shown (R:R is to T1).
    Sorted: tier (Elite > Execute > Actionable), sector tailwind, composite."""
    if df is None or df.empty or "Stock" not in df.columns or "Recommendation" not in df.columns:
        return pd.DataFrame(columns=PICK_COLUMNS)

    w = df.copy()
    keep = w["Recommendation"].isin(EXECUTABLE_TIERS + ACTIONABLE_TIERS)
    w = w[keep]
    if w.empty:
        return pd.DataFrame(columns=PICK_COLUMNS)

    def _level(locked: str, live: str) -> pd.Series:
        a = _pos(w[locked]) if locked in w.columns else pd.Series(float("nan"), index=w.index)
        b = _pos(w[live]) if live in w.columns else pd.Series(float("nan"), index=w.index)
        return a.fillna(b)

    entry, sl = _level("EntryLocked", "Entry"), _level("SLLocked", "SL")
    t1, t2 = _level("T1Locked", "T1"), _level("T2Locked", "T2")
    risk = (entry - sl).where(entry > sl)
    plan = (w["PlanStatus"].astype(str).str.upper() if "PlanStatus" in w.columns
            else pd.Series("", index=w.index))
    comp = _num(w, "CV1_Composite" if "CV1_Composite" in w.columns else None)

    mi = master.set_index("Sector") if master is not None and not master.empty else pd.DataFrame()
    sector = w["Stock"].astype(str).map(get_sector)

    def _m(col, default=None):
        return sector.map(lambda s: mi[col].get(s, default) if (col in mi.columns and s in mi.index) else default)

    phase, direction = _m("Phase", "n/a"), _m("Direction")
    out = pd.DataFrame({
        "Sector": sector,
        "Stock": w["Stock"].astype(str),
        "Status": w["Recommendation"].map(lambda t: "EXECUTABLE" if t in EXECUTABLE_TIERS else "ACTIONABLE"),
        "Tier": w["Recommendation"],
        "Alignment": [_alignment(p, d) for p, d in zip(phase, direction)],
        "Setup": w["Setup"].astype(str) if "Setup" in w.columns else "",
        "PlanStatus": plan,
        "Price": _num(w, _first_col(w, _PRICE_COLS)),
        "ChgPct": _num(w, "%Chg" if "%Chg" in w.columns else None),
        "Entry": entry, "SL": sl, "T1": t1, "T2": t2,
        "RiskPct": (risk / entry * 100.0).round(2),
        "RR": ((t1 - entry) / risk).where(t1 > entry).round(2),
        "Leadership": _num(w, _first_col(w, _LEADERSHIP_COLS)),
        "Conviction": _num(w, _first_col(w, _CONVICTION_COLS)),
        "EntryQuality": _num(w, _first_col(w, _EQ_COLS)),
        "Composite": comp,
        "RS": _num(w, "RScomp" if "RScomp" in w.columns else None),
        "RSI": _num(w, "RSI" if "RSI" in w.columns else ("_rsi" if "_rsi" in w.columns else None)),
        "VolRatio": _num(w, "VolRatio" if "VolRatio" in w.columns else ("_vol_ratio" if "_vol_ratio" in w.columns else None)),
        "SectorPhase": phase,
        "SectorDirection": direction,
        "SectorStrength": _m("Strength"),
    }, index=w.index)

    if hide_dead_plans:
        out = out[~out["PlanStatus"].isin(_DEAD_PLAN_STATES)]
    out = out.assign(
        _t=out["Tier"].map(_TIER_ORDER).fillna(9),
        _a=out["Alignment"].map(_ALIGN_ORDER).fillna(9),
    ).sort_values(["_t", "_a", "Composite"], ascending=[True, True, False], na_position="last")
    return out.drop(columns=["_t", "_a"])[PICK_COLUMNS].reset_index(drop=True)


# ── KPIs ────────────────────────────────────────────────────────────
def build_kpis(master: pd.DataFrame, picks: pd.DataFrame) -> dict:
    if master is None or master.empty:
        return {}
    flow_total = pd.to_numeric(master["FlowToday"], errors="coerce").sum()
    top = master.iloc[0]
    return {
        "rotating_in": int((master["Direction"] == "Rotating In").sum()),
        "rotating_out": int((master["Direction"] == "Rotating Out").sum()),
        "executable": int(master["Executable"].sum()),
        "actionable": int(master["Actionable"].sum()),
        "tailwind_picks": int((picks["Alignment"] == "Tailwind").sum()) if picks is not None and not picks.empty else 0,
        "net_flow": round(float(flow_total), 1),
        "top_sector": str(top["Sector"]),
        "top_strength": None if pd.isna(top["Strength"]) else float(top["Strength"]),
        "leading": int((master["Phase"] == "Leading").sum()),
    }


# ── HTML builders (pure strings; no streamlit) ──────────────────────
TOOL_CSS = """
<style>
.srt-cards { display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin:10px 0 14px; }
.srt-card { background:#111826; border:1px solid #1e293b; border-radius:10px; padding:12px 14px; }
.srt-card-label { font-size:0.64rem; letter-spacing:0.06em; color:#8b949e; }
.srt-card-num { font-size:1.5rem; font-weight:800; margin-top:4px; }
.srt-card-sub { font-size:0.64rem; color:#8b949e; margin-top:2px; }
.srt-phases { display:grid; grid-template-columns:repeat(2,1fr); gap:10px; }
.srt-phase { border:1px solid #1e293b; border-radius:8px; padding:10px 12px; background:#0d1421; }
.srt-phase-title { font-size:0.72rem; font-weight:700; letter-spacing:0.04em; }
.srt-phase-sub { font-size:0.6rem; color:#8b949e; margin-bottom:6px; }
.srt-sec { display:flex; justify-content:space-between; font-size:0.74rem; padding:3px 0;
           border-bottom:1px solid #161d2c; }
.srt-sec:last-child { border-bottom:none; }
@media (max-width: 640px) {
  .srt-cards { grid-template-columns:repeat(2,1fr); }
  .srt-phases { grid-template-columns:1fr; }
  .srt-card-num { font-size:1.2rem; }
}
.srt-tag { font-size:0.58rem; font-weight:700; border:1px solid; border-radius:3px; padding:0 4px; margin-left:6px; }
</style>
"""


def kpi_cards_html(k: dict) -> str:
    if not k:
        return ""
    net = k["net_flow"]

    def card(label, num, sub, color="#e6edf3"):
        return (f'<div class="srt-card"><div class="srt-card-label">{label}</div>'
                f'<div class="srt-card-num" style="color:{color}">{num}</div>'
                f'<div class="srt-card-sub">{sub}</div></div>')

    strength = "—" if k["top_strength"] is None else f'{k["top_strength"]:.0f}/100'
    return ('<div class="srt-cards">'
            + card("ROTATING IN", k["rotating_in"], f'{k["leading"]} in Leading phase', "#3fb950")
            + card("ROTATING OUT", k["rotating_out"], "sectors losing breadth", "#f85149")
            + card("EXECUTABLE", k["executable"], "Execute / Elite tier", "#3fb950")
            + card("ACTIONABLE", k["actionable"], f'{k["tailwind_picks"]} with sector tailwind', "#d29922")
            + card("NET FLOW (PROXY)", f'{"+" if net >= 0 else ""}{net:.0f} Cr', "vol-weighted, not traded value",
                   "#3fb950" if net >= 0 else "#f85149")
            + card("TOP SECTOR", html.escape(k["top_sector"]), f"Rotation Strength {strength}", "#58a6ff")
            + "</div>")


def phase_board_html(master: pd.DataFrame, icons: dict | None = None) -> str:
    if master is None or master.empty:
        return ""
    icons = icons or {}
    blocks = ""
    for ph in _PHASE_ORDER:
        color, meaning = _PHASE_STYLE[ph]
        g = master[master["Phase"] == ph].sort_values("Strength", ascending=False, na_position="last")
        rows = ""
        for _, r in g.iterrows():
            dcol = _DIR_COLOR.get(r["Direction"], "#8b949e")
            st_txt = "—" if pd.isna(r["Strength"]) else f'{r["Strength"]:.0f}'
            rows += (f'<div class="srt-sec"><span>{icons.get(r["Sector"], "")} {html.escape(r["Sector"])}'
                     f'<span class="srt-tag" style="color:{dcol};border-color:{dcol}">{html.escape(str(r["Action"] or "—"))}</span></span>'
                     f'<span style="color:#8b949e">{st_txt} · {int(r["Executable"])}E/{int(r["Actionable"])}A</span></div>')
        rows = rows or '<div class="srt-sec" style="color:#8b949e">none</div>'
        blocks += (f'<div class="srt-phase" style="border-top:2px solid {color}">'
                   f'<div class="srt-phase-title" style="color:{color}">{ph.upper()} ({len(g)})</div>'
                   f'<div class="srt-phase-sub">{meaning}</div>{rows}</div>')
    return f'<div class="srt-phases">{blocks}</div>'


def _place_labels(points: list[dict], width_px: float = 420.0, height_px: float = 440.0) -> dict:
    """Greedy, collision-free label placement in pixel space (assumes a phone-width plot so
    a label that fits there fits everywhere). `points`: dicts with name, px, py (0-1 plot
    fractions), r (dot radius px), prio (higher = placed first). Returns {name: textposition}
    for the labels that found a free slot; the rest are left to hover/tap so nothing overlaps."""
    placed: list[tuple[float, float, float, float]] = []      # label rects
    dots = [(p["px"] * width_px, (1 - p["py"]) * height_px, p["r"]) for p in points]
    out: dict = {}

    def hit(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    for p in sorted(points, key=lambda q: -q["prio"]):
        x, y, r = p["px"] * width_px, (1 - p["py"]) * height_px, p["r"]
        w, h = len(p["name"]) * 5.8 + 4, 12.0
        cands = (("top center", (x - w / 2, y - r - 2 - h, x + w / 2, y - r - 2)),
                 ("bottom center", (x - w / 2, y + r + 2, x + w / 2, y + r + 2 + h)),
                 ("middle right", (x + r + 3, y - h / 2, x + r + 3 + w, y + h / 2)),
                 ("middle left", (x - r - 3 - w, y - h / 2, x - r - 3, y + h / 2)))
        for pos, rect in cands:
            if rect[0] < 0 or rect[2] > width_px or rect[1] < 0 or rect[3] > height_px:
                continue
            if any(hit(rect, q) for q in placed):
                continue
            if any(hit(rect, (dx - dr, dy - dr, dx + dr, dy + dr)) for dx, dy, dr in dots):
                continue
            placed.append(rect)
            out[p["name"]] = pos
            break
    return out


def rotation_map_figure(master: pd.DataFrame):
    """Responsive quadrant map. x = 3M momentum score (50 = in line with Nifty),
    y = 1M minus 3M (accelerating when > 0). Axes auto-fit the cluster (outliers are pinned
    to the edge as diamonds, true values in the tooltip); labels are collision-free and the
    rest are tap/hover. Dot colour = Direction, size = executable + actionable count."""
    import plotly.graph_objects as go

    if master is None or master.empty:
        return None
    m = master.dropna(subset=["Mom3M", "Mom1M"]).copy()
    if m.empty:
        return None
    m["_x"] = m["Mom3M"].astype(float)
    m["_y"] = (m["Mom1M"] - m["Mom3M"]).astype(float)

    xl, xh = float(m["_x"].quantile(0.05)), float(m["_x"].quantile(0.95))
    pad = max(5.0, (xh - xl) * 0.2)
    x_lo, x_hi = max(0.0, min(xl, 50.0) - pad), min(100.0, max(xh, 50.0) + pad)
    y_half = max(5.0, float(max(abs(m["_y"].quantile(0.05)), abs(m["_y"].quantile(0.95)))) * 1.25)

    m["_cx"] = m["_x"].clip(x_lo, x_hi)
    m["_cy"] = m["_y"].clip(-y_half, y_half)
    m["_off"] = (m["_cx"] != m["_x"]) | (m["_cy"] != m["_y"])
    m["_n"] = m["Executable"].fillna(0).astype(int) + m["Actionable"].fillna(0).astype(int)
    m["_r"] = 5 + m["_n"].clip(upper=10) * 0.7

    pts = [{"name": str(r["Sector"]), "px": (r["_cx"] - x_lo) / (x_hi - x_lo),
            "py": (r["_cy"] + y_half) / (2 * y_half), "r": r["_r"],
            "prio": r["_n"] * 100 + abs(r["_cx"] - 50) + abs(r["_cy"])} for _, r in m.iterrows()]
    pos = _place_labels(pts)

    fig = go.Figure()
    for x0, x1, y0, y1, col, lab, ax, ay in (
            (50, x_hi, 0, y_half, "#3fb950", "LEADING", "right", "top"),
            (x_lo, 50, 0, y_half, "#58a6ff", "IMPROVING", "left", "top"),
            (50, x_hi, -y_half, 0, "#d29922", "WEAKENING", "right", "bottom"),
            (x_lo, 50, -y_half, 0, "#f85149", "LAGGING", "left", "bottom")):
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=col, opacity=0.07,
                      line={"width": 0}, layer="below")
        fig.add_annotation(x=x1 if ax == "right" else x0, y=y1 if ay == "top" else y0, text=f"<b>{lab}</b>",
                           showarrow=False, xanchor=ax, yanchor=ay, xshift=-4 if ax == "right" else 4,
                           yshift=-3 if ay == "top" else 3, font={"color": col, "size": 10})
    fig.add_hline(y=0, line={"color": "#3a4660", "dash": "dash", "width": 1})
    fig.add_vline(x=50, line={"color": "#3a4660", "dash": "dash", "width": 1})

    hover = [
        f"<b>{r['Sector']}</b><br>{r['Phase']} · {r['Direction'] or '—'} · {r['Action'] or '—'}"
        f"<br>3M {r['_x']:.0f} · 1M {r['Mom1M']:.0f} · accel {r['_y']:+.0f}"
        f"<br>{int(r['Executable'])} executable · {int(r['Actionable'])} actionable"
        + ("<br><i>(off-scale, pinned to edge)</i>" if r["_off"] else "")
        for _, r in m.iterrows()]
    fig.add_trace(go.Scatter(
        x=m["_cx"], y=m["_cy"], mode="markers+text", hovertext=hover, hoverinfo="text",
        text=[pos.get(str(sct), "") and str(sct) for sct in m["Sector"]],
        textposition=[pos.get(str(sct), "top center") for sct in m["Sector"]],
        textfont={"color": "#e6edf3", "size": 10},
        marker={"size": (m["_r"] * 2).tolist(), "symbol": ["diamond" if o else "circle" for o in m["_off"]],
                "color": [_DIR_COLOR.get(d, "#8b949e") for d in m["Direction"]], "opacity": 0.85,
                "line": {"color": "#0a0e1a", "width": 1}}))
    fig.update_layout(
        height=440, margin={"l": 44, "r": 10, "t": 8, "b": 44}, showlegend=False,
        paper_bgcolor="#111826", plot_bgcolor="#111826", font={"color": "#c9d1d9"},
        dragmode=False, hoverlabel={"bgcolor": "#0d1421", "font": {"size": 11}},
        xaxis={"title": {"text": "3M momentum score (50 = in line with Nifty)", "font": {"size": 10}},
               "range": [x_lo, x_hi], "gridcolor": "#1e293b", "zeroline": False, "fixedrange": True},
        yaxis={"title": {"text": "1M − 3M (accelerating ↑)", "font": {"size": 10}},
               "range": [-y_half, y_half], "gridcolor": "#1e293b", "zeroline": False, "fixedrange": True})
    return fig


# ── streamlit renderer (streamlit imported lazily so the module is test-importable) ──
def _master_display(master: pd.DataFrame) -> pd.DataFrame:
    d = master.copy()
    d["RankChg"] = d["RankChg"].map(lambda v: None if v is None or pd.isna(v) else int(v))
    return d


def render_sector_rotation_tool(df: pd.DataFrame, sector_stats: pd.DataFrame, history: pd.DataFrame,
                                rotation_metrics: pd.DataFrame, se_breadth: pd.DataFrame,
                                se_momentum: pd.DataFrame, icons: dict | None = None) -> None:
    import streamlit as st

    icons = icons or {}
    master = build_sector_master(df, sector_stats, history, rotation_metrics, se_breadth, se_momentum)
    if master.empty:
        return
    picks_all = build_sector_picks(df, master, hide_dead_plans=False)
    kpis = build_kpis(master, build_sector_picks(df, master, hide_dead_plans=True))

    st.markdown(TOOL_CSS, unsafe_allow_html=True)
    st.markdown('<div class="sr-panel-title" style="font-size:1rem;">🧭 SECTOR ROTATION COMMAND CENTER</div>'
                '<div style="font-size:0.78rem;color:#8b949e;margin-bottom:2px;">'
                'Where money is rotating, how strong each sector really is, and the executable / actionable '
                'stocks to trade inside it.</div>', unsafe_allow_html=True)
    st.markdown(kpi_cards_html(kpis), unsafe_allow_html=True)

    st.markdown('<div class="sr-panel-title">ROTATION MAP '
                '<span style="color:#8b949e;font-weight:400;">— tap a dot for details · green in, amber stable, '
                'red out · bigger dot = more executable/actionable stocks</span></div>', unsafe_allow_html=True)
    fig = rotation_map_figure(master)
    if fig is not None:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False})
    else:
        st.caption("Rotation map needs RS1m/RS3m from a completed scan.")
    st.markdown('<div class="sr-panel"><div class="sr-panel-title">SECTORS BY PHASE '
                '<span style="color:#8b949e;font-weight:400;">(strength · executable/actionable)</span></div>'
                f'{phase_board_html(master, icons)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="sr-panel-title" style="margin-top:16px;">MASTER SECTOR TABLE '
                '<span style="color:#8b949e;font-weight:400;">— every metric on this page, one row per sector '
                '(click a header to sort)</span></div>', unsafe_allow_html=True)
    cc = st.column_config
    score = lambda label, help_=None: cc.ProgressColumn(label, min_value=0, max_value=100, format="%.0f", help=help_)
    st.dataframe(
        _master_display(master), hide_index=True, width="stretch", key="srt_master",
        column_config={
            "Sector": cc.TextColumn("Sector"), "Stocks": cc.NumberColumn("Stocks", format="%d"),
            "Phase": cc.TextColumn("Phase", help="RRG-style: 3M score vs 50 (level) × 1M−3M (accelerating?)"),
            "Signal": cc.TextColumn("Signal", help="Confirmed = Phase and Direction agree; Mixed = they disagree"),
            "Direction": cc.TextColumn("Direction"), "Action": cc.TextColumn("Action"),
            "Strength": score("Strength", "Rotation Strength composite (0-100)"),
            "Breadth": score("Breadth", "Mean % of stocks clearing RS55/RSI/SMA20/50/100"),
            "Rs55": cc.NumberColumn("RS55>0 %", format="%.0f"), "Rsi50": cc.NumberColumn("RSI>50 %", format="%.0f"),
            "Sma20": cc.NumberColumn("SMA20 %", format="%.0f"), "Sma50": cc.NumberColumn("SMA50 %", format="%.0f"),
            "Sma100": cc.NumberColumn("SMA100 %", format="%.0f"),
            "Mom1M": score("1M"), "Mom3M": score("3M"), "Mom6M": score("6M"),
            "Mom5D": cc.NumberColumn("5D Mom %", format="%+.1f"), "Mom20D": cc.NumberColumn("20D Mom %", format="%+.1f"),
            "AvgChg": cc.NumberColumn("Avg %Chg", format="%+.2f"),
            "AdvancingPct": cc.NumberColumn("Advancing %", format="%.0f"),
            "FlowToday": cc.NumberColumn("Flow today (Cr)", format="%+.0f", help="Volume-weighted proxy, not traded value"),
            "Flow5D": cc.NumberColumn("Flow 5D (Cr)", format="%+.0f"),
            "RankToday": cc.NumberColumn("Rank", format="%d"), "RankPrev": cc.NumberColumn("Prev rank", format="%d"),
            "RankChg": cc.NumberColumn("Rank Δ", format="%+d", help="Places gained vs previous persisted scan date"),
            "AvgLeadership": cc.NumberColumn("Avg Leadership", format="%.0f"),
            "OppScore": cc.NumberColumn("Opp score", format="%.0f"),
            "Executable": cc.NumberColumn("Exec", format="%d"), "Actionable": cc.NumberColumn("Act", format="%d"),
        })

    st.markdown('<div class="sr-panel-title" style="margin-top:16px;">EXECUTABLE &amp; ACTIONABLE STOCKS BY SECTOR</div>',
                unsafe_allow_html=True)

    def _picks_ui():
        f1, f2, f3, f4 = st.columns([1.2, 2, 1.1, 1])
        tiers = f1.multiselect("Status", ["EXECUTABLE", "ACTIONABLE"], default=["EXECUTABLE", "ACTIONABLE"], key="srt_f_status")
        sectors = f2.multiselect("Sectors (empty = all)", list(master["Sector"]), key="srt_f_sectors")
        hide_dead = f3.checkbox("Hide plans at T1 / closed", value=True, key="srt_f_dead",
                                help="Drops plans whose PlanStatus is T1_HIT, CLOSED or EXPIRED — not fresh entries.")
        hide_hw = f3.checkbox("Hide sector headwinds", value=False, key="srt_f_hw")
        min_rr = f4.number_input("Min R:R (T1)", min_value=0.0, max_value=5.0, value=0.0, step=0.5, key="srt_f_rr")

        p = picks_all.copy()
        if hide_dead:
            p = p[~p["PlanStatus"].isin(_DEAD_PLAN_STATES)]
        if tiers:
            p = p[p["Status"].isin(tiers)]
        if sectors:
            p = p[p["Sector"].isin(sectors)]
        if hide_hw:
            p = p[p["Alignment"] != "Headwind"]
        if min_rr > 0:
            p = p[p["RR"].fillna(0) >= min_rr]

        if p.empty:
            st.info("No stocks match these filters.")
            return
        pc = st.column_config
        cfg = {
            "Price": pc.NumberColumn("Price", format="%.2f"), "ChgPct": pc.NumberColumn("%Chg", format="%+.2f"),
            "Entry": pc.NumberColumn("Entry", format="%.2f"), "SL": pc.NumberColumn("SL", format="%.2f"),
            "T1": pc.NumberColumn("T1", format="%.2f"), "T2": pc.NumberColumn("T2", format="%.2f"),
            "RiskPct": pc.NumberColumn("Risk %", format="%.2f"), "RR": pc.NumberColumn("R:R (T1)", format="%.2f"),
            "Leadership": pc.NumberColumn("L", format="%.0f", help="Leadership"),
            "Conviction": pc.NumberColumn("C", format="%.0f", help="Conviction"),
            "EntryQuality": pc.NumberColumn("EQ", format="%.0f", help="Entry Quality"),
            "Composite": pc.NumberColumn("Composite", format="%.0f"),
            "RS": pc.NumberColumn("RS", format="%.1f"), "RSI": pc.NumberColumn("RSI", format="%.0f"),
            "VolRatio": pc.NumberColumn("Vol×", format="%.2f"),
            "SectorStrength": pc.NumberColumn("Sector str.", format="%.0f"),
            "PlanStatus": pc.TextColumn("Plan"),
        }
        t_in, t_all = st.tabs(["By sector", f"All picks, ranked ({len(p)})"])
        with t_in:
            order = {s: i for i, s in enumerate(master["Sector"])}
            for sector in sorted(p["Sector"].unique(), key=lambda s: order.get(s, 99)):
                g = p[p["Sector"] == sector].drop(columns=["Sector"])
                mr = master[master["Sector"] == sector].iloc[0]
                n_e, n_a = int((g["Status"] == "EXECUTABLE").sum()), int((g["Status"] == "ACTIONABLE").sum())
                label = (f'{icons.get(sector, "🏷️")} {sector} — {n_e} exec · {n_a} act · {mr["Phase"]} · '
                         f'{mr["Direction"] or "—"} · {mr["Action"] or "—"}')
                with st.expander(label, expanded=(order.get(sector, 99) < 3)):
                    st.dataframe(g, hide_index=True, width="stretch", column_config=cfg,
                                 key=f"srt_df_{sector}")
        with t_all:
            st.dataframe(p, hide_index=True, width="stretch", column_config=cfg, key="srt_df_all")
            st.download_button("⬇️ Download picks (CSV)", p.to_csv(index=False).encode("utf-8"),
                               file_name="sector_picks.csv", mime="text/csv", key="srt_dl")

    frag = getattr(st, "fragment", None)      # st.fragment needs streamlit >= 1.37; plain call otherwise
    (frag(_picks_ui) if frag else _picks_ui)()

    st.markdown(
        '<div style="font-size:0.65rem;color:#8b949e;margin-top:8px;">'
        '<b>Phase</b>: Leading = 3M score ≥ 50 and 1M ≥ 3M; Weakening = ≥ 50 but 1M &lt; 3M; Improving = &lt; 50 and 1M ≥ 3M; '
        'Lagging = &lt; 50 and 1M &lt; 3M. <b>Signal</b>: Confirmed when Phase and Direction agree. '
        '<b>Alignment</b>: Tailwind = sector Rotating In and/or Leading; Headwind = Rotating Out and/or Lagging. '
        'Trade levels are the frozen setup-plan levels when a plan exists, else the live scan levels. '
        'All scores are the Sectors page proxies — see “How sector rotation is calculated”.</div>',
        unsafe_allow_html=True)
