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

import time

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from utils.time_utils import now_ist as _now_ist, today_ist, IST as _IST
from utils.sector_map import build_sector_stats
from utils.rrg_embed import build_rrg_payload, rrg_embed_html, sector_day_change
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


def _embed_html(html: str, height: int) -> None:
    """Embed a self-contained HTML document. st.iframe is the supported API (st.components.v1.html is
    deprecated and slated for removal); older Streamlit builds fall back to the components call."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height, scrolling=False)


# Process-wide (not per-session) memo of the two history-walking computations. Both used to rerun for every
# session, widget change and Streamlit rerun; the inputs only change when a new scan lands. `_df` is excluded
# from the cache key (leading underscore) -- run_at + row count identify the scan. Empty results raise so a
# not-yet-warm history cache is never remembered.
class _NotReady(Exception):
    pass


@st.cache_data(ttl=900, max_entries=4, show_spinner=False)
def _rrg_cached(run_at: str, symbols: tuple, timeframe: str, trail_len: int, _df: pd.DataFrame) -> pd.DataFrame:
    from utils.sector_rotation import compute_sector_rrg
    out = compute_sector_rrg(_df, timeframe=timeframe, trail_len=trail_len)
    if out.empty:
        raise _NotReady
    return out


def _rrg(run_at: str, df: pd.DataFrame, timeframe: str, trail_len: int) -> pd.DataFrame:
    try:
        return _rrg_cached(run_at, tuple(sorted(df.get("Stock", pd.Series(dtype=str)).astype(str))),
                           timeframe, trail_len, df)
    except _NotReady:
        return pd.DataFrame()
    except Exception:
        logger.exception("RRG compute failed (non-fatal — Phase falls back to score proxy)")
        return pd.DataFrame()


@st.cache_data(ttl=300, max_entries=2, show_spinner=False)
def _stockedge_breadth_cached(run_at: str, n_rows: int, _df: pd.DataFrame) -> pd.DataFrame:
    from utils.sector_rotation import compute_stockedge_breadth
    return compute_stockedge_breadth(_df)


def _render_rrg_section(df_aug: pd.DataFrame, run_at: str) -> None:
    """Relative Rotation Graph panel. Timeframe / trail length recompute the RRG on the server; everything else
    (sector checkboxes, Fit / Center / Max, zoom, Play, labels, colour mode) runs in the browser inside one
    embedded Plotly.js component, so it never triggers a Streamlit rerun. See utils/rrg_embed.py."""
    st.markdown('<div class="sr-panel-title" style="font-size:0.9rem;margin-top:16px;">'
                '🔄 WHERE MONEY IS ROTATING <span style="color:#8b949e;font-weight:400;">&mdash; Relative Rotation Graph</span></div>'
                '<div style="font-size:0.7rem;color:#8b949e;margin-bottom:6px;">'
                'Equal-weighted sector composites vs Nifty 50, z-score normalised around 100 &mdash; a '
                'JdK-inspired proxy built from constituent closes, not a live sectoral index feed. '
                'x = RS-Ratio, y = RS-Momentum. Clockwise rotation: Improving &rarr; Leading &rarr; '
                'Weakening &rarr; Lagging.</div>',
                unsafe_allow_html=True)

    def _body():
        c1, c2, _ = st.columns([1, 1.3, 3])
        tf_label = c1.radio("Timeframe", ["Weekly", "Daily"], horizontal=True, key="rrg_tf")
        trail_len = c2.slider("Trail points", 3, 10, 5, key="rrg_trail")
        rrg_df = _rrg(run_at, df_aug, "W" if tf_label == "Weekly" else "D", trail_len)
        if rrg_df.empty:
            st.caption("RRG needs per-stock price history and the Nifty benchmark — not enough data yet "
                       "(run a scan, or wait for history to accumulate).")
            return
        payload = build_rrg_payload(rrg_df, sector_day_change(df_aug), "W" if tf_label == "Weekly" else "D")
        _embed_html(rrg_embed_html(payload), 720)

    frag = getattr(st, "fragment", None)   # st.fragment: streamlit >= 1.37; plain call otherwise
    (frag(_body) if frag else _body)()


def _render_rising_section(df_aug: pd.DataFrame, settings: dict | None = None) -> None:
    """Sector rotation -> rising stocks -> CV4 -> trade plan -> shortlist."""
    st.markdown('<div class="sr-panel-title" style="margin-top:16px;">STOCK DISCOVERY AND SELECTION</div>',
                unsafe_allow_html=True)

    def _body():
        from utils.sector_leaders import (DEFAULT_MIN_RR_PLANNED, DEFAULT_MIN_RR_REMAINING,
                                          MIN_COVERAGE, MIN_MEMBERS, PHASES, VIEWS, apply_funnel,
                                          completed_cutoff)
        from utils.scanner_engine import NIFTY500_SYMBOLS
        c1, c2, c3, c4 = st.columns([1, 2, 1, 1])
        view = c1.radio("Timeframe", list(VIEWS), horizontal=True, key="srl_view")
        phases = c2.multiselect("Sector phases", ["Leading", "Improving", "Weakening", "Lagging"],
                                default=list(PHASES), key="srl_phases")
        min_planned = c3.number_input("Min planned R:R", 0.0, 5.0, DEFAULT_MIN_RR_PLANNED, 0.25,
                                      key="srl_rr_plan", help="(T1 - entry) / (entry - stop)")
        min_remaining = c4.number_input("Min remaining R:R", 0.0, 5.0, DEFAULT_MIN_RR_REMAINING, 0.25,
                                        key="srl_rr_now", help="(T1 - price) / (price - stop)")
        cfg = VIEWS[view]
        cutoff = completed_cutoff(view, _now_ist())
        # Universe = full Nifty 500 plus anything else in the scan.
        symbols = tuple(sorted(set(NIFTY500_SYMBOLS) | set(df_aug["Stock"].astype(str))))
        try:
            rising, sectors, load = _rising_cached(symbols, view, cutoff)
        except _NotReady:
            st.caption("Price history or Nifty data is not available yet. Try Refresh.")
            return
        except Exception:
            logger.exception("Stock discovery failed (non-fatal)")
            st.caption("The list could not be built. See the logs.")
            return
        # Not cached: always reflects the scan and settings on screen.
        result = apply_funnel(rising, sectors, df_aug, settings, phases, min_planned, min_remaining)
        final, dropped, n = result["final"], result["dropped"], result["counts"]

        for col, label, value in zip(st.columns(4), ("1. Sectors in phase", "2. Rising stocks",
                                                     "3. Passed CV4", "4. Executable candidates"),
                                     (n["sectors"], n["rising"], n["cv"], n["final"])):
            col.metric(label, value)
        st.caption(f"Stages 1-2 use completed {view.lower()} bars up to {cutoff:%d %b %Y}: up over "
                   f"{cfg['last'][:2]} and {cfg['trend'][:2]}, above the {cfg['ema']}-bar EMA, ahead of Nifty. "
                   "Stages 3-4 use the latest scan. Phase sets eligibility; strength (0-100) only describes "
                   "position, so 50 or more does not mean Leading. These phases can differ from the chart "
                   "above, which includes the current bar. CV5 is shadow only and never filters. Not backtested.")
        st.caption(f"History loaded for {load['loaded']} of {load['requested']} symbols "
                   f"in {load['seconds']:.1f}s (when this view was last built).")
        thin = sectors[~sectors["Covered"].astype(bool)]
        if not thin.empty:
            st.caption(f"Left out for thin coverage (under {MIN_COVERAGE:.0%} or {MIN_MEMBERS} members): "
                       + ", ".join(f"{r.Sector} {r.Used}/{r.Members}" for r in thin.itertuples()))

        pc = st.column_config
        num = lambda label, fmt="%.2f": pc.NumberColumn(label, format=fmt)
        cols = {"SectorStrength": num("Sector str.", "%.0f"), "Close": num("Bar close"),
                "LastChg": num(cfg["last"], "%+.2f"), "TrendChg": num(cfg["trend"], "%+.2f"),
                "VsNifty": num("vs Nifty %", "%+.2f"), "VsSector": num("vs Sector %", "%+.2f"),
                "SectorCoverage": pc.TextColumn("Sector coverage", help="Members with data / members"),
                "TurnoverCr": num("Traded value (Cr)", "%.1f"),
                "Priority": num("Trade priority", "%.1f"), "Price": num("Price"),
                "RRPlanned": num("Planned R:R"), "RRRemaining": num("Remaining R:R"),
                "Entry": num("Entry"), "SL": num("SL"), "T1": num("T1"),
                "L": num("L (CV4)", "%.0f"), "C": num("C (CV4)", "%.0f"), "EQ": num("EQ (CV4)", "%.0f"),
                "L5": num("L (CV5 shadow)", "%.0f"), "C5": num("C (CV5 shadow)", "%.0f"),
                "EQ5": num("EQ (CV5 shadow)", "%.0f")}

        st.markdown("**Final: executable candidates**")
        if final.empty:
            st.info("No stock passes all four stages on this view.")
        else:
            first = ["Stock", "Sector", "Priority", "Price", "Trigger", "Entry", "SL", "T1", "RRPlanned", "RRRemaining"]
            st.dataframe(final, hide_index=True, width="stretch", column_config=cols, key="srl_final",
                         column_order=first + [c for c in final.columns if c not in first])
            st.download_button("⬇️ Download (CSV)", final.to_csv(index=False).encode("utf-8"),
                               file_name=f"candidates_{view.lower()}.csv", mime="text/csv", key="srl_dl")
        with st.expander(f"Rising stocks that did not pass ({len(dropped)})", expanded=False):
            first = ["Stock", "Sector", "Stage", "Reason"]
            st.dataframe(dropped, hide_index=True, width="stretch", column_config=cols, key="srl_dropped",
                         column_order=first + [c for c in dropped.columns if c not in first])

    frag = getattr(st, "fragment", None)
    (frag(_body) if frag else _body)()


@st.cache_data(ttl=900, max_entries=4, show_spinner=False)
def _rising_cached(symbols: tuple, view: str, cutoff: pd.Timestamp) -> tuple:
    """Stages 1-2. Every input that changes the result is part of the cache key."""
    from utils.history_store import get_live_history_cached
    from utils.scanner_engine import fetch_nifty
    from utils.sector_leaders import build_rising_stocks

    started = time.perf_counter()
    history = get_live_history_cached(list(symbols), years=1.0, source="yfinance")
    nifty = fetch_nifty(period="1y", source="yfinance")
    if isinstance(nifty, pd.DataFrame):
        col = next((c for c in ("close", "Close") if c in nifty.columns), None)
        nifty = nifty[col] if col else None
    if not history or nifty is None or len(nifty) == 0:
        raise _NotReady   # not cached, so the next run retries
    rising, sectors = build_rising_stocks(list(symbols), history, nifty, view, cutoff)
    if sectors.empty:
        raise _NotReady
    load = {"requested": len(symbols), "loaded": len(history), "seconds": time.perf_counter() - started}
    logger.info("[stock discovery] %s: history %d/%d symbols, %.1fs", view, load["loaded"],
                load["requested"], load["seconds"])
    return rising, sectors, load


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
                                       sector_history: pd.DataFrame, as_of, run_at: str,
                                       settings: dict | None = None) -> None:
    """Sectors page body, one view per fact:
        KPI cards -> RRG (where money is rotating) -> sector table -> stock discovery funnel
        -> collapsed: rotation timeline, how it's calculated -> footer."""
    from utils.sector_rotation import (compute_rotation_metrics, compute_rotation_timeline,
                                        compute_sector_breadth,
                                        compute_sector_momentum_scores)
    from utils.sector_rotation_tool import GLOSSARY_HTML, render_sector_rotation_tool

    st.markdown(_SR_CSS, unsafe_allow_html=True)

    sector_breadth = compute_sector_breadth(df_aug)
    rotation_metrics = compute_rotation_metrics(sector_history, sector_stats, sector_breadth)
    timeline = compute_rotation_timeline(sector_history)
    se_breadth = _stockedge_breadth_cached(run_at, len(df_aug), df_aug)
    se_momentum = compute_sector_momentum_scores(df_aug)
    rrg = _rrg(run_at, df_aug, "W", 5)   # same weekly/5-point read the RRG panel opens with

    st.markdown('<div class="sr-wrap">', unsafe_allow_html=True)
    render_sector_rotation_tool(df_aug, sector_stats, sector_history, rotation_metrics,
                                se_breadth, se_momentum, icons=_SR_SECTOR_ICON, rrg=rrg,
                                rrg_slot=lambda: _render_rrg_section(df_aug, run_at),
                                stocks_slot=lambda: _render_rising_section(df_aug, settings))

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
        'Where money is rotating, which sectors are strongest, and the rising stocks inside them.</div>',
        unsafe_allow_html=True,
    )

    ctrl1, _ctrl2 = st.columns([1, 5])
    with ctrl1:
        _refresh = st.button("🔄 Refresh", key="btn_sectors_refresh",
                              help="Reload the latest completed scan from Supabase")

    if _refresh:
        _rising_cached.clear()
        _rrg_cached.clear()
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
    _sector_rotation_analysis_section(df_aug, sector_stats, sector_history, _as_of, run_at, settings)
