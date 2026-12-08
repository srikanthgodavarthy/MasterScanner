"""Sectors page — Sector Rotation Analysis.

[Dashboard/Sectors split, 2026-07-31] Everything sector-related that used
to live inside pages/dashboard.py's "📊 Sector Rotation Analysis" expander
now lives here, on its own page: the summary cards, the main Sector
Rotation Dashboard table, Today's Sector Flow (full version), the Sector
Rotation Timeline, the StockEdge-style Breadth/Momentum grids, "How It's
Calculated", and the footer.

Dashboard keeps only a compact "Today's Sector Flow" card (top inflow /
outflow sectors + net figure) with a link back here for the full picture
— see pages/dashboard.py's _today_sector_flow_compact_html().

This page is self-contained: like every other st.Page in app.py's
st.navigation (which supports direct URL routing to any page), a session
that deep-links straight here — never having rendered the Dashboard first
— still needs a completed scan + sector snapshot to show anything. So
render() below does its own "load latest completed scan from Supabase,
build sector_stats, persist today's sector snapshot, load history" cycle
rather than assuming pages/dashboard.py's render() already populated
st.session_state this session. It reuses the SAME st.session_state keys
(dash_scan_df / dash_scan_run_at / dash_scan_version) Dashboard uses, so
whichever page happens to run first in a given session does the
synchronous Supabase read, and the other one just reads what's already
there — no double-fetch when both pages are visited in the same session.
"""
import logging

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.time_utils import now_ist as _now_ist, today_ist, IST as _IST
from utils.sector_map import build_sector_stats
from utils.sector_colors import sector_color, with_alpha, darken
from utils.pct_change import freshen_scan_df as _freshen_scan_df

logger = logging.getLogger(__name__)


_SR_SECTOR_ICON = {
    "Healthcare": "❤️", "Pharma": "💊", "Textiles": "🧵", "Banking": "🏦",
    "Financials": "🏛️", "Media": "📺", "Chemicals": "🧪", "Engineering": "⚙️",
    "IT": "💻", "Power": "⚡", "Auto": "🚗", "FMCG": "🛒", "Realty": "🏗️",
    "Metals": "⛏️", "Oil & Gas": "🛢️", "Defence": "🛡️", "Cement": "🧱",
    "Telecom": "📡", "Diversified": "🔀", "Capital Goods": "🏭",
    "Consumer Durables": "🛋️",
}

_RRG_QUADRANT_STYLE = {
    # colour, background tint, corner label
    "Leading":   {"color": "#3fb950", "fill": "rgba(63,185,80,0.07)",   "label": "LEADING"},
    "Weakening": {"color": "#d29922", "fill": "rgba(210,153,34,0.07)",  "label": "WEAKENING"},
    "Lagging":   {"color": "#f85149", "fill": "rgba(248,81,73,0.07)",   "label": "LAGGING"},
    "Improving": {"color": "#58a6ff", "fill": "rgba(88,166,255,0.07)",  "label": "IMPROVING"},
}

_SR_CSS = """

<style>
.sr-wrap { font-family:'JetBrains Mono',monospace; color:#e6edf3; }
.sr-cards { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin:12px 0 16px; }
.sr-card  { background:#111826; border:1px solid #1e293b; border-radius:10px; padding:14px 16px; }
.sr-card-label { font-size:0.68rem; letter-spacing:0.06em; color:#8b949e; display:flex; align-items:center; gap:6px; }
.sr-card-num   { font-size:1.7rem; font-weight:800; margin-top:6px; }
.sr-card-sub   { font-size:0.68rem; color:#8b949e; margin-top:2px; }
.sr-card-opp   { font-size:1.15rem; font-weight:700; margin-top:8px; }
.sr-card-delta.up   { color:#3fb950; }
.sr-card-delta.down { color:#f85149; }

.sr-panel { background:#111826; border:1px solid #1e293b; border-radius:10px; padding:16px; }
.sr-panel-title { font-size:0.82rem; font-weight:700; letter-spacing:0.03em; margin-bottom:10px; }

.sr-pos { color:#3fb950; } .sr-neg { color:#f85149; }

.sr-flow-col-title { font-size:0.7rem; font-weight:700; margin-bottom:8px; }
.sr-flow-row { display:flex; justify-content:space-between; font-size:0.78rem; padding:4px 0; }

/* 2026-07-27: table-layout:fixed + equal-width th/td so every column
   (1D Ago / Today / etc.) takes the SAME width regardless of how long
   the sector name + arrow glyph in any one cell happens to be. Before
   this, the browser auto-sized each column to its widest pill (e.g.
   "Diversified ↑" vs "IT"), so the "Today" column visibly drifted
   wider/narrower than "1D Ago" and the grid read as crooked instead of
   tabular. Pill itself now fills the fixed-width cell (width:100% +
   box-sizing:border-box) and clips gracefully instead of stretching it. */
.sr-timeline table { width:100%; table-layout:fixed; border-collapse:collapse; font-size:0.72rem; }
.sr-timeline th { color:#8b949e; font-weight:600; text-align:center; padding:4px; }
.sr-timeline td { text-align:center; padding:3px; }
.sr-tl-pill { display:inline-block; box-sizing:border-box; width:100%; padding:3px 9px;
              border-radius:5px; font-size:0.68rem; font-weight:600;
              overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }

.sr-calc-row { display:flex; justify-content:space-between; gap:8px; margin-top:10px; }
.sr-calc-item { flex:1; text-align:center; font-size:0.65rem; color:#8b949e; }
.sr-calc-icon { font-size:1.1rem; }

.sr-footer { display:flex; justify-content:space-between; font-size:0.72rem; color:#8b949e;
             border-top:1px solid #1e293b; margin-top:16px; padding-top:10px; }

table.sr-act-table th:nth-child(n), table.sr-act-table td:nth-child(n) { text-align:left; }
table.sr-act-table th:nth-child(2), table.sr-act-table th:nth-child(3), table.sr-act-table th:nth-child(4),
table.sr-act-table th:nth-child(5), table.sr-act-table td:nth-child(2), table.sr-act-table td:nth-child(3),
table.sr-act-table td:nth-child(4), table.sr-act-table td:nth-child(5) { text-align:right; font-variant-numeric:tabular-nums; }
.sr-chip { display:inline-block; border:1px solid; border-radius:6px; padding:3px 8px; margin:2px 6px 2px 0; font-size:0.72rem; }
.sr-chip-badge { font-size:0.58rem; font-weight:700; border:1px solid; border-radius:3px; padding:0 4px; }
.sr-chip-sub { font-size:0.62rem; color:#8b949e; }
</style>
"""


def _build_rrg_figure(rrg_df: pd.DataFrame, selected_sectors: list[str] | None = None) -> go.Figure:
    """Relative Rotation Graph: one trail per sector around the (100, 100)
    crosshair. x = RS-Ratio, y = RS-Momentum (see utils.sector_rotation.
    compute_sector_rrg — a JdK-inspired proxy, not the licensed RRG feed)."""
    fig = go.Figure()
    df = rrg_df if rrg_df is not None else pd.DataFrame()
    if selected_sectors:
        df = df[df["Sector"].isin(selected_sectors)]

    devs = [0.0]
    for trail in df["Trail"] if not df.empty else []:
        for pt in trail:
            devs += [abs(pt["rs_ratio"] - 100.0), abs(pt["rs_momentum"] - 100.0)]
    half = max(3.0, max(devs) * 1.15 + 0.5)          # symmetric around (100, 100)
    lo, hi = 100.0 - half, 100.0 + half

    for q, st_ in _RRG_QUADRANT_STYLE.items():
        x0, x1 = (100.0, hi) if q in ("Leading", "Weakening") else (lo, 100.0)
        y0, y1 = (100.0, hi) if q in ("Leading", "Improving") else (lo, 100.0)
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=st_["fill"],
                      line={"width": 0}, layer="below")
        fig.add_annotation(x=(hi - 0.02 * half) if x1 == hi else (lo + 0.02 * half),
                           y=(hi - 0.03 * half) if y1 == hi else (lo + 0.03 * half),
                           text=st_["label"], showarrow=False, font={"color": st_["color"], "size": 11},
                           xanchor="right" if x1 == hi else "left",
                           yanchor="top" if y1 == hi else "bottom")
    fig.add_hline(y=100.0, line={"color": "#3a4660", "dash": "dash", "width": 1})
    fig.add_vline(x=100.0, line={"color": "#3a4660", "dash": "dash", "width": 1})

    for _, r in df.iterrows():
        trail = r["Trail"]
        xs = [p["rs_ratio"] for p in trail]
        ys = [p["rs_momentum"] for p in trail]
        qcolor = _RRG_QUADRANT_STYLE.get(r["Quadrant"], {"color": "#8b949e"})["color"]
        color = sector_color(r["Sector"])                # [2026-12-08] one colour per sector, not per quadrant
        trail_line, trail_dot, arrow_col = with_alpha(color, 0.38), with_alpha(color, 0.55), darken(color, 0.40)
        hover = [
            f"<b>{r['Sector']}</b><br>{r['PrevQuadrant']} → {r['Quadrant']}<br>"
            f"RS-Ratio: {p['rs_ratio']:.2f}<br>RS-Momentum: {p['rs_momentum']:.2f}<br>"
            f"Stocks: {int(r['StockCount'])}<br>{p['date']}"
            for p in trail
        ]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=r["Sector"], legendgroup=r["Sector"],
                                 line={"color": trail_line, "width": 1.2}, marker={"size": 4, "color": trail_dot},
                                 text=hover, hoverinfo="text", showlegend=False))
        if len(trail) >= 2:   # arrowhead on the final segment, pointing along its direction
            fig.add_trace(go.Scatter(x=xs[-2:], y=ys[-2:], mode="markers", legendgroup=r["Sector"],
                                     marker={"symbol": "arrow", "size": [0, 14], "color": arrow_col,
                                             "angleref": "previous"},
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[xs[-1]], y=[ys[-1]], mode="markers+text", legendgroup=r["Sector"],
                                 marker={"size": 10, "color": color, "line": {"color": qcolor, "width": 2}},
                                 text=[r["Sector"]], textposition="top center",
                                 textfont={"color": "#e6edf3", "size": 10},
                                 hovertext=[hover[-1]], hoverinfo="text", showlegend=False))

    fig.update_layout(
        height=560, margin={"l": 40, "r": 20, "t": 10, "b": 40},
        paper_bgcolor="#111826", plot_bgcolor="#111826", font={"color": "#c9d1d9"},
        xaxis={"title": "RS-Ratio (relative strength vs Nifty 50)", "range": [lo, hi],
               "gridcolor": "#1e293b", "zeroline": False},
        yaxis={"title": "RS-Momentum", "range": [lo, hi], "gridcolor": "#1e293b", "zeroline": False},
    )
    return fig


def _render_rrg_section(df_aug: pd.DataFrame, default_rrg: pd.DataFrame | None = None) -> None:
    """Relative Rotation Graph panel: controls, chart, 4-column quadrant strip."""
    from utils.sector_rotation import compute_sector_rrg

    st.markdown('<div class="sr-panel-title" style="font-size:0.9rem;margin-top:16px;">'
                '🔄 WHERE MONEY IS ROTATING <span style="color:#8b949e;font-weight:400;">&mdash; Relative Rotation Graph</span></div>'
                '<div style="font-size:0.7rem;color:#8b949e;margin-bottom:6px;">'
                'Equal-weighted sector composites vs Nifty 50, z-score normalised around 100 &mdash; a '
                'JdK-inspired proxy built from constituent closes, not a live sectoral index feed. '
                'Clockwise rotation: Improving &rarr; Leading &rarr; Weakening &rarr; Lagging.</div>',
                unsafe_allow_html=True)

    def _body():
        c1, c2, c3, c4 = st.columns([1, 1.3, 1.6, 2])
        tf_label = c1.radio("Timeframe", ["Weekly", "Daily"], horizontal=True, key="rrg_tf")
        trail_len = c2.slider("Trail points", 3, 10, 5, key="rrg_trail")
        quads = c3.multiselect("Quadrants", list(_RRG_QUADRANT_STYLE), default=list(_RRG_QUADRANT_STYLE),
                               key="rrg_quads")
        if default_rrg is not None and tf_label == "Weekly" and trail_len == 5:
            rrg_df = default_rrg             # same weekly/5-point read the sector table's Phase uses
        else:
            rrg_df = compute_sector_rrg(df_aug, timeframe="W" if tf_label == "Weekly" else "D",
                                        trail_len=trail_len)
        if rrg_df.empty:
            st.caption("RRG needs per-stock price history and the Nifty benchmark — not enough data yet "
                       "(run a scan, or wait for history to accumulate).")
            return
        focus = c4.multiselect("Focus sectors (empty = all)", sorted(rrg_df["Sector"]), key="rrg_focus")
        view = rrg_df[rrg_df["Quadrant"].isin(quads)] if quads else rrg_df.iloc[0:0]
        if focus:
            view = view[view["Sector"].isin(focus)]
        if view.empty:
            st.caption("No sectors match the selected quadrants / focus.")
            return
        st.plotly_chart(_build_rrg_figure(view), width="stretch", config={"displayModeBar": False})

        cols = st.columns(4)
        for col, q in zip(cols, ("Leading", "Weakening", "Lagging", "Improving")):
            sty = _RRG_QUADRANT_STYLE[q]
            g = view[view["Quadrant"] == q]
            rows = "".join(
                f'<div class="sr-flow-row"><span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;'
                f'background:{sector_color(r["Sector"])};margin-right:6px;"></span>'
                f'{_SR_SECTOR_ICON.get(r["Sector"], "")} {r["Sector"]}'
                + (f' <span class="sr-chip-badge" style="color:{sty["color"]};border-color:{sty["color"]}">NEW</span>'
                   if r["PrevQuadrant"] != r["Quadrant"] else "")
                + f'</span><span style="color:#8b949e">{r["RsRatio"]:.1f} / {r["RsMomentum"]:.1f}</span></div>'
                for _, r in g.iterrows()
            ) or '<div style="color:#8b949e;font-size:0.75rem;">—</div>'
            col.markdown(f'<div class="sr-panel"><div class="sr-flow-col-title" style="color:{sty["color"]}">'
                         f'{sty["label"]} ({len(g)})</div>{rows}</div>', unsafe_allow_html=True)

    frag = getattr(st, "fragment", None)   # st.fragment: streamlit >= 1.37; plain call otherwise
    (frag(_body) if frag else _body)()


def _rrg_default(df_aug: pd.DataFrame, run_at: str) -> pd.DataFrame:
    """Weekly / 5-point RRG, memoised per scan so the sector table's Phase column and the RRG
    panel share one computation (and one definition of Leading/Weakening/Lagging/Improving)."""
    key = f"_rrg_default::{run_at}::{len(df_aug)}"
    if key not in st.session_state:
        for k in [k for k in st.session_state if str(k).startswith("_rrg_default::")]:
            del st.session_state[k]
        from utils.sector_rotation import compute_sector_rrg
        try:
            st.session_state[key] = compute_sector_rrg(df_aug, timeframe="W", trail_len=5)
        except Exception:
            logger.exception("RRG default compute failed (non-fatal — Phase falls back to score proxy)")
            st.session_state[key] = pd.DataFrame()
    return st.session_state[key]


def _timeline_html(timeline: dict) -> str:
    """Rank-by-date grid for the top sectors (needs >= 2 persisted scan dates)."""
    if not timeline:
        return ('<div style="color:#8b949e;font-size:0.75rem;">Builds up as more scan days are '
                'persisted — needs at least 2.</div>')
    dates, ranks = timeline["dates"], timeline["ranks"]
    n_rows = max(len(r) for r in ranks)
    prior_ranks = {s: idx for idx, s in enumerate(ranks[-2])} if len(ranks) >= 2 else {}
    n_cols = len(dates)
    header = "".join(f"<th>{'Today' if (n_cols - 1 - i) == 0 else f'{n_cols - 1 - i}D Ago'}</th>"
                     for i in range(n_cols))
    body_rows = ""
    for row_i in range(n_rows):
        cells = ""
        for col_i, day_list in enumerate(ranks):
            if row_i >= len(day_list):
                cells += "<td>—</td>"
                continue
            sector = day_list[row_i]
            is_today = (col_i == n_cols - 1)
            arrow, acol = "", "#8b949e"
            if is_today and sector in prior_ranks:
                if prior_ranks[sector] > row_i:
                    arrow, acol = " ↑", "#3fb950"
                elif prior_ranks[sector] < row_i:
                    arrow, acol = " ↓", "#f85149"
            pill = "#3fb95022" if is_today else "#58a6ff22"
            txt = "#3fb950" if is_today else "#58a6ff"
            cells += (f'<td><span class="sr-tl-pill" style="background:{pill};color:{txt}">'
                      f'{sector}<span style="color:{acol}">{arrow}</span></span></td>')
        body_rows += f"<tr>{cells}</tr>"
    return (f'<div class="sr-timeline"><table><tr>{header}</tr>{body_rows}</table></div>'
            '<div style="font-size:0.65rem;color:#8b949e;margin-top:8px;">'
            '↑ Moved Up &nbsp; ↓ Moved Down &nbsp; — No Change (vs previous persisted scan date)</div>')


_CALC_ROW_HTML = """
<div class="sr-calc-row">
  <div class="sr-calc-item"><div class="sr-calc-icon">📈</div>Leadership Momentum<br>vs 20D ago</div>
  <div class="sr-calc-item"><div class="sr-calc-icon">📋</div>Entry Quality Momentum<br>vs 20D ago</div>
  <div class="sr-calc-item"><div class="sr-calc-icon">📊</div>New Opportunities<br>Increase in actionable setups</div>
  <div class="sr-calc-item"><div class="sr-calc-icon">💰</div>Money Flow<br>5D Net Inflow/Outflow</div>
</div>
""".strip()


def _sector_rotation_analysis_section(df_aug: pd.DataFrame, sector_stats: pd.DataFrame,
                                       sector_history: pd.DataFrame, as_of, run_at: str) -> None:
    """Sectors page body, one view per fact:
        KPI cards -> RRG (where money is rotating) -> sector table -> stocks to trade by sector
        -> collapsed: rotation timeline, how it's calculated -> footer."""
    from utils.sector_rotation import (compute_rotation_metrics, compute_rotation_timeline,
                                        compute_sector_breadth, compute_stockedge_breadth,
                                        compute_sector_momentum_scores)
    from utils.sector_rotation_tool import GLOSSARY_HTML, render_sector_rotation_tool

    st.markdown(_SR_CSS, unsafe_allow_html=True)

    sector_breadth = compute_sector_breadth(df_aug)
    rotation_metrics = compute_rotation_metrics(sector_history, sector_stats, sector_breadth)
    timeline = compute_rotation_timeline(sector_history)
    se_breadth = compute_stockedge_breadth(df_aug)
    se_momentum = compute_sector_momentum_scores(df_aug)
    rrg = _rrg_default(df_aug, run_at)

    st.markdown('<div class="sr-wrap">', unsafe_allow_html=True)
    render_sector_rotation_tool(df_aug, sector_stats, sector_history, rotation_metrics,
                                se_breadth, se_momentum, icons=_SR_SECTOR_ICON, rrg=rrg,
                                rrg_slot=lambda: _render_rrg_section(df_aug, rrg))

    with st.expander("📅 Rotation timeline — sector rank by scan date", expanded=False):
        st.markdown(_timeline_html(timeline), unsafe_allow_html=True)
    with st.expander("ℹ️ How it's calculated", expanded=False):
        st.markdown(_CALC_ROW_HTML, unsafe_allow_html=True)
        st.markdown(GLOSSARY_HTML, unsafe_allow_html=True)

    # ── footer ────────────────────────────────────────
    scanned = len(df_aug)
    scan_time = as_of.strftime("%H:%M:%S IST") if run_at else "—"
    st.markdown(f"""
      <div class="sr-footer">
        <div>Universe: NIFTY 500 &nbsp;&middot;&nbsp; Scanned: {scanned} / 500 &nbsp;&middot;&nbsp; Data Source: Scanner (MasterScanner)</div>
        <div>Last Scan: {scan_time}</div>
      </div>
    </div>
    """.strip(), unsafe_allow_html=True)


def render(settings: dict | None = None) -> None:
    """Sectors page entry point (app.py's st.Page target). Loads the
    latest completed scan (same Supabase-backed session_state cache as
    Dashboard — see module docstring), builds/persists today's sector
    snapshot, loads recent history, and renders the full Sector Rotation
    Analysis section."""
    settings = settings or {}
    st.markdown(_SR_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div style="font-size:1.3rem;font-weight:800;margin-bottom:2px;">🧭 Sector Rotation</div>'
        '<div style="font-size:0.8rem;color:#8b949e;margin-bottom:14px;">'
        'Where money is rotating, which sectors are strongest, and the executable stocks inside them.</div>',
        unsafe_allow_html=True,
    )

    ctrl1, _ctrl2 = st.columns([1, 5])
    with ctrl1:
        _refresh = st.button("🔄 Refresh", key="btn_sectors_refresh",
                              help="Reload the latest completed scan from Supabase")

    if _refresh or "dash_scan_df" not in st.session_state:
        from utils.snapshot_cache import get_snapshot, get_snapshot_df
        _full = get_snapshot("live_scanner")
        if _full:
            st.session_state["dash_scan_df"] = get_snapshot_df("live_scanner")
            st.session_state["dash_scan_run_at"] = _full.get("created_at", "")
            st.session_state["dash_scan_version"] = _full.get("version")
        else:
            st.session_state["dash_scan_df"] = pd.DataFrame()
            st.session_state["dash_scan_run_at"] = ""

    df_aug = _freshen_scan_df(st.session_state.get("dash_scan_df", pd.DataFrame()))
    run_at = st.session_state.get("dash_scan_run_at", "")

    if df_aug.empty:
        st.info("No completed scan found yet — run one on the Scanner page, then come back here.")
        return

    sector_stats = build_sector_stats(df_aug)

    from utils.supabase_client import save_sector_snapshot, load_sector_snapshot_history
    from utils.sector_rotation import build_sector_snapshot_rows

    sector_history = pd.DataFrame()
    # [2026-08-07] Market-hours gate — see pages/dashboard.py's matching
    # save_sector_snapshot() call for the full rationale: this write is a
    # page-render side effect (not a scheduler loop), so should_scheduler_run()
    # never covered it. Skip the write after-hours; sector_history (loaded
    # below, unconditionally) still lets this panel render from the last
    # persisted snapshot.
    # [2026-09-09, SG request] Settings-aware — was is_market_hours_ist()
    # directly, ignoring the Settings market-hours checkbox.
    from utils.system_state import market_hours_pause_active
    if not market_hours_pause_active():
        try:
            _scan_date = pd.to_datetime(run_at).tz_convert(_IST).date() if run_at else today_ist()
            save_sector_snapshot(build_sector_snapshot_rows(sector_stats, _scan_date))
        except Exception:
            logger.exception("Sector Rotation persistence (save) failed (non-fatal — "
                              "panel falls back to single-day figures)")
    try:
        sector_history = load_sector_snapshot_history(days=60)
    except Exception:
        logger.exception("Sector Rotation persistence (load) failed (non-fatal)")

    _as_of = pd.to_datetime(run_at).tz_convert(_IST) if run_at else _now_ist()
    _sector_rotation_analysis_section(df_aug, sector_stats, sector_history, _as_of, run_at)
