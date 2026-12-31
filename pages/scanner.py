"""
pages/scanner.py — Live Scanner (Dashboard/Scanner split, 2026-07)

Stock-discovery only: Run Scan controls + the Elite/Execute/Actionable/
Developing/Watch/Skip/Fib Pullback/Active Setups tables & tabs. Everything
else that used to live on this page (Market Overview, Option Flow, Market
Health, Sector Rotation, News Impact, Signal Class counts, Top Gainers,
Leadership Rotation) is now on pages/dashboard.py.

Data source — hardcoded, always, independently of Dashboard:
  • Every per-stock OHLCV/RS/scoring fetch on this page goes through
    utils.scanner_engine.run_scanner(..., source="yfinance") — Yahoo
    Finance, unconditionally. There is deliberately no "data_source"
    toggle here any more (there used to be one, shared with an
    Upstox option) — Scanner refetches everything itself, from Yahoo,
    on every Run Scan click, regardless of what pages/dashboard.py or
    the Settings page are doing.
  • The Nifty regime benchmark used to classify TREND/RANGE/VOLATILE for
    THIS scan is also Yahoo Finance (fetch_nifty("1y"), no source= override)
    — see the "Run scan" block below for why that benchmark is pinned to
    one source rather than following any toggle.
  • On a successful run, this page writes to Supabase:
    save_scan_snapshot() (legacy, narrow, top-50 — kept for history.py/
    validation.py, unchanged), archive_daily_scan() (full columns/rows,
    into scan_daily_archive — formerly scan_full_snapshots, renamed and
    repurposed 2026-07-25. [Final architecture] This is NOT an
    operational table and is read by NO Dashboard code path — it's a
    long-term, one-row-per-TRADING-DAY archive for historical/research
    lookups only; see archive_daily_scan()'s docstring in
    utils/supabase_client.py), and save_snapshot("live_scanner", ...)
    (utils/scan_state.py — this is the Dashboard's ONLY operational
    read path, via _dash_scan_autorefresh() in pages/dashboard.py; an
    empty live_scanner_snapshots now shows an honest "no scan data yet"
    state rather than falling back to the archive).

Session state on this page is namespaced under plain keys ("scan_df",
"scan_summary", "scan_time", ...) — pages/dashboard.py uses its own
"dash_*"-prefixed keys for the equivalent data it loads from Supabase, so
the two pages never read or clobber each other's state even though they
share one Streamlit session.

[Refactor 2026-07] Split out of the old, combined pages/scanner.py
(~4900 lines). This is a functional/data-source split only — visual
layout is intentionally unchanged for now (see reference mockups for the
eventual look; not attempted this phase).
"""

import sys, os, math, html
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
logger = logging.getLogger(__name__)

import streamlit as st
import pandas as pd
from datetime import datetime, timezone
from utils.trade_priority import trade_priority
from utils.cv5_table import cv5_table_html
from utils.time_utils import now_ist as _now_ist, IST as _IST, is_market_hours_ist
from utils.plan_exit_status import ACTION_RANK, RANK_UNKNOWN, exit_pill_html, exit_summary_html
from utils.pct_change import (
    daychg_badge as _daychg_badge,
    reduced_history_badge as _reduced_history_badge,
    tv_link as _tv_link,
    fresh_pct_chg as _fresh_pct_chg,
    freshen_scan_df as _freshen_scan_df,
    pct_lookup as _pct_lookup,
)


from utils.scanner_engine  import run_scanner, fetch_nifty, NIFTY500_SYMBOLS
from utils.settings_defaults import DEFAULTS
from utils.cv4_breakdown_spec import build_factors as _cv4_breakdown_factors, display_scales as _cv4_display_scales
from utils.regime_engine   import (
    build_regime_context,
    apply_regime_layer,
    regime_summary,
)
from utils.supabase_client import (
    save_scan_snapshot, archive_daily_scan,
    load_watchlist, add_to_watchlist, _is_available,
)

_SC_STYLE = {
    "ELITE":      ("#f5c542", "ELITE"),
    "EXECUTE":    ("#3fb950", "EXECUTE"),
    "ACTIONABLE": ("#58a6ff", "ACTIONABLE"),
    "DEVELOPING": ("#d29922", "DEVELOPING"),
    "WATCH":      ("#8b949e", "WATCH"),
    "SKIP":       ("#484f58", "SKIP"),
}

# DORE (Dynamic Options Recommendation Engine) badge palette — one color
# family per action type: green=enter now, blue=wait-for-confirmation,
# amber=hold, red=book profits / step aside, gray=wait/no-trade.
_DORE_BADGE_STYLE = {
    "BUY_CE_NOW":       ("#3fb950", "🟢 BUY CE NOW"),
    "BUY_PE_NOW":       ("#3fb950", "🟢 BUY PE NOW"),
    "BUY_CE_BREAKOUT":  ("#58a6ff", "🔵 BUY CE ON BREAKOUT"),
    "BUY_PE_BREAKDOWN": ("#58a6ff", "🔵 BUY PE ON BREAKDOWN"),
    "WATCH_CE":         ("#a371f7", "🟣 WATCH CE — early"),
    "WATCH_PE":         ("#a371f7", "🟣 WATCH PE — early"),
    # [2026-08-11, DORE_DUAL_CONFIRMATION] see matching comment in
    # pages/dashboard.py's _DORE_BADGE_STYLE.
    "PRE_BREAKOUT_CE":  ("#39c5cf", "🔷 COILING — pre-breakout"),
    "PRE_BREAKOUT_PE":  ("#39c5cf", "🔷 COILING — pre-breakout"),
    "HOLD_CE":          ("#d29922", "🟡 HOLD CE"),
    "HOLD_PE":          ("#d29922", "🟡 HOLD PE"),
    "BOOK_CE_PROFITS":  ("#f85149", "🔴 BOOK CE PROFITS"),
    "BOOK_PE_PROFITS":  ("#f85149", "🔴 BOOK PE PROFITS"),
    "WAIT":             ("#8b949e", "⚪ WAIT"),
    "NO_TRADE":         ("#484f58", "⚫ NO TRADE"),
}

_CAT_ORDER = [
    "Elite Opportunity", "High Conviction",
    "Setup Building", "Leader", "Extended", "Avoid",
]
_CAT_STYLE = {
    "Elite Opportunity": ("#f5c542", "Elite Opportunity"),
    "High Conviction":   ("#3fb950", "High Conviction"),
    "Actionable":        ("#4ade80", "Actionable"),
    "Setup Building":    ("#d29922", "Setup Building"),
    "Leader":            ("#a78bfa", "🏃 Leader"),   # violet — high RS, no base yet
    "Extended":          ("#f97316", "Extended"),
    "Avoid":             ("#484f58", "Avoid"),
}

# The "Recommendation" column on scanner rows holds the long-form category
# text above ("Elite Opportunity", "Actionable", ...), NOT the short
# ELITE/EXECUTE/WATCH/SKIP tokens used for Signal Class styling. Anywhere
# that needs to bucket by signal class must go through this normalization
# first — comparing the raw Recommendation text directly against
# "ELITE"/"EXECUTE"/etc. never matches.
_CATEGORY_TO_SC = {
    "Elite Opportunity": "ELITE",
    "High Conviction":   "EXECUTE",
    "Actionable":        "EXECUTE",
    "Setup Building":    "WATCH",
    "Leader":            "WATCH",
    "Extended":          "SKIP",
    "Avoid":             "SKIP",
}


def _normalize_signal_class(series: pd.Series) -> pd.Series:
    """Map a Recommendation/Category column onto ELITE/EXECUTE/WATCH/SKIP.
    Already-normalized values (e.g. a real CV1_SignalClass column) pass
    through unchanged since they're not keys in _CATEGORY_TO_SC."""
    return series.astype(str).map(lambda v: _CATEGORY_TO_SC.get(v, v))

# ── TOOLTIP DEFINITIONS ───────────────────────────────────────────
# Each entry: (short label, multi-line description shown on hover)
_COL_TOOLTIPS = {
    "Signal Class": (
        "Signal Class",
        "ELITE — highest conviction, trend regime only.\n"
        "EXECUTE — actionable setup, trend/range allowed.\n"
        "WATCH   — setup building, monitor for entry.\n"
        "SKIP    — below threshold, do not trade.",
    ),
    "Leadership": (
        "Leadership (0–100)",
        "Measures relative strength vs the market.\n"
        "Sub-scores: RS Composite (30), Trend Age (25),\n"
        "ADX Strength (20), Persistent Strength (15),\n"
        "EMA20 Slope (10).\n"
        "≥80 Gold · ≥65 Green · ≥50 Light · ≥35 Amber · <35 Red",
    ),
    "Conviction": (
        "Conviction (0–100)",
        "Likelihood the trade hits target.\n"
        "Sub-scores: Trend Structure (30), Fib Pullback (25),\n"
        "CCI Recovery (25), Volume Sponsorship (15),\n"
        "Squeeze Release (5).\n"
        "≥80 Gold · ≥65 Green · ≥50 Light · ≥35 Amber · <35 Red",
    ),
    "Entry Quality": (
        "Entry Quality (0–100)",
        "Is this a good entry right now?\n"
        "Sub-scores: EMA20 Distance (30), Pivot Distance (20),\n"
        "Price Move Since Setup (20), EMA50 Distance (15),\n"
        "Bars Since Setup (15).\n"
        "Higher = tighter, lower-risk entry.",
    ),
    "Setup Age": (
        "Setup Age",
        "Days since trade plan was first locked.\n"
        "🟢 Fresh  <5d  — optimal entry window\n"
        "🟡 Mature 5-10d — entry still valid, monitor\n"
        "🔴 Late   >10d — elevated risk, plan may expire\n"
        "Max plan age: 20 days before auto-expiry.",
    ),
    "Plan Status": (
        "Trade Plan Status",
        "Current state of the frozen trade plan.\n"
        "Waiting    — setup active, awaiting breakout\n"
        "Triggered  — entry price breached\n"
        "T1/T2      — targets achieved\n"
        "Expired    — no trade within 20 days\n"
        "Invalidated — SL hit or setup broken",
    ),
    "Drift%": (
        "Entry Drift %",
        "Live entry vs locked entry price.\n"
        "Positive = current price moved above locked entry.\n"
        "Negative = entry pulled back below locked level.\n"
        "Large positive drift = chasing; use caution.",
    ),
    "Category": (
        "Decision Category",
        "Trader-meaningful lifecycle label:\n"
        "Elite Opportunity — Leadership≥90, Conviction≥90, Entry≥80, Extension≤25\n"
        "High Conviction   — Leadership≥80, Conviction≥80, Entry≥60, Extension≤35\n"
        "Actionable        — Leadership≥70, Conviction≥60, Entry≥60, Extension≤40\n"
        "Setup Building    — Leadership≥70, Conviction≥50 (not yet actionable)\n"
        "Leader            — Leadership≥70, Conviction<50 (strong RS, no base yet)\n"
        "Extended          — Extension≥60 (move already made)\n"
        "Avoid             — Leadership<50 or structural failure",
    ),
    "Primary Blocker": (
        "Primary Blocker",
        "The single most important reason this stock is not Actionable.\n"
        "Fix this one thing and the stock upgrades.\n"
        "Low Conviction  — no Fib zone / CCI recovery / squeeze\n"
        "Weak RS         — RS composite below threshold\n"
        "Low Entry Qual  — too extended from EMA or pivot\n"
        "Extended        — move already made, wait for pullback\n"
        "Regime Gated    — market not in TREND (Execute gate restricted)\n"
        "CCI Negative    — momentum not confirmed yet",
    ),
}

# ── CSS ───────────────────────────────────────────────────────────
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
  --bg0: #0d1117;
  --bg1: #161b22;
  --bg2: #1c2333;
  --bg3: #21262d;
  --border: rgba(255,255,255,0.08);
  --gold:   #f5c542;
  --green:  #3fb950;
  --amber:  #d29922;
  --red:    #f85149;
  --purple: #a371f7;
  --blue:   #58a6ff;
  --muted:  #8b949e;
  --text:   #e6edf3;
  --mono: 'JetBrains Mono', 'Fira Code', monospace;
  /* Light "data table" zone — Actionable/Developing/Fib/Active Setups tabs
     and the rich results table render on a white surface, matching the
     reference image, while the dashboard panels above stay dark. */
  --tbl-bg0:   #ffffff;
  --tbl-bg1:   #ffffff;
  --tbl-bg2:   #f1f4f8;
  --tbl-bg3:   #e5e9f0;
  --tbl-border:rgba(15,23,42,0.09);
  --tbl-text:  #0f172a;
  --tbl-muted: #64748b;
}

/* ── Market Status Row ── */
.msr {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.msr-chip {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 4px 11px;
  font-size: 11.5px;
  font-family: var(--mono);
  font-weight: 600;
  color: var(--text);
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.msr-chip .chip-label {
  font-weight: 400;
  color: var(--muted);
  font-size: 10px;
}
.regime-pill-solid {
  display: inline-block;
  padding: 4px 14px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 1px;
  text-transform: uppercase;
  white-space: nowrap;
}
.msr-spacer { flex: 1; }
.last-scan-chip {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 4px 11px;
  font-size: 10.5px;
  font-family: var(--mono);
  color: var(--muted);
  white-space: nowrap;
}
.last-scan-chip b { color: var(--text); }
.market-note {
  font-size: 11px;
  color: var(--muted);
  font-style: italic;
  margin: 2px 0 14px;
}

/* ── Score cards ── */
.card-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
  margin: 0 0 14px;
}
.score-card {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 14px 10px;
}
.sc-title {
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 6px;
}
.sc-value {
  font-size: 28px;
  font-weight: 700;
  font-family: var(--mono);
  line-height: 1;
  margin-bottom: 6px;
}
.sc-bar-track {
  height: 3px;
  background: var(--bg3);
  border-radius: 2px;
  margin-top: 5px;
  overflow: hidden;
}
.sc-bar-fill { height: 100%; border-radius: 2px; }
.sc-sub {
  font-size: 9.5px;
  color: var(--muted);
  margin-top: 5px;
}

/* ── Signal class badge (counts row + table) ── */
.sc-badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.06em;
  white-space: nowrap;
}

/* ── Signal class counts row ── */
.sc-counts {
  display: flex;
  gap: 4px;
  flex-wrap: wrap;
  align-items: center;
  margin: 4px 0 12px;
}
.sc-count-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 3px 10px;
  font-size: 11px;
  font-family: var(--mono);
}
.sc-dot { width:7px; height:7px; border-radius:50%; flex-shrink:0; }
.sc-count-label { color: var(--muted); font-size: 10px; font-weight: 600; letter-spacing: 0.05em; }
.sc-count-num   { font-weight: 700; }

/* ── Result tab strip (Actionable / Developing / Fib Pullback / Active Setups) ── */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px;
  background: var(--bg1);
  border-bottom: 1px solid var(--border);
  padding: 4px 4px 0;
  border-radius: 8px 8px 0 0;
}
.stTabs [data-baseweb="tab"] {
  height: 38px;
  padding: 0 4px;
  font-family: var(--mono);
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--muted);
  background: transparent;
}
.stTabs [aria-selected="true"] {
  color: var(--blue) !important;
  border-bottom: 2px solid var(--blue) !important;
}
.stTabs [data-baseweb="tab-highlight"] { background: transparent; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* Actionable / Developing / Fib Pullback tab-panels: plain dark theme,
   same as the rest of the app. Background set explicitly (not just
   inherited) so these three tabs are guaranteed dark. */
.stTabs [data-baseweb="tab-panel"] {
  background: var(--bg0);
  color: var(--text);
  padding: 14px 16px 18px;
  border-radius: 0 0 10px 10px;
  border: 1px solid var(--border);
  border-top: none;
}

/* Active Setups is the 4th tab-panel — keeps the white "data zone"
   treatment (table, Detail view toggle, expanders, download button,
   watchlist controls) while the other three tabs and the dashboard
   above stay dark. */
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) {
  background: var(--tbl-bg0);
  border-color: var(--tbl-border);
  /* Re-scope the shared theme vars to their light equivalents here —
     every nested component (badges, expanders, lifecycle panels,
     breakdown tables) that reads var(--bg1)/var(--text)/etc. picks up
     the light values automatically, without per-class overrides. */
  --bg0: var(--tbl-bg0);
  --bg1: var(--tbl-bg1);
  --bg2: var(--tbl-bg2);
  --bg3: var(--tbl-bg3);
  --border: var(--tbl-border);
  --text: var(--tbl-text);
  --muted: var(--tbl-muted);
}
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4),
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) p,
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) span,
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) label,
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) div {
  color: var(--tbl-text);
}
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) [data-testid="stExpander"] {
  background: var(--tbl-bg2) !important;
  border: 1px solid var(--tbl-border) !important;
  border-radius: 8px !important;
}
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) [data-testid="stExpander"] summary {
  color: var(--tbl-text) !important;
}
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) [data-baseweb="select"] > div,
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) input,
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) textarea {
  background: var(--tbl-bg1) !important;
  color: var(--tbl-text) !important;
  border-color: var(--tbl-border) !important;
}
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) [data-testid="stDownloadButton"] button,
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) [data-testid="stButton"] button {
  background: var(--tbl-bg2) !important;
  color: var(--tbl-text) !important;
  border: 1px solid var(--tbl-border) !important;
}
.stTabs [data-baseweb="tab-panel"]:nth-of-type(4) [data-testid="stMarkdownContainer"] code {
  background: var(--tbl-bg2) !important;
  color: var(--blue) !important;
}

/* ── Section label ── */
.section-label {
  padding: 3px 10px;
  font-size: 11px;
  font-weight: 600;
  margin-bottom: 8px;
  border-left-width: 2px;
  border-left-style: solid;
}

/* ── Rich HTML results table — theme-aware: dark by default (Actionable /
   Developing / Fib Pullback tabs), automatically flips to the light "data
   zone" only inside the Active Setups tab-panel, which re-scopes --bg*/
   --text/--muted/--border to their --tbl-* light equivalents above. ── */
.rt-wrap {
  width: 100%;
  overflow-x: auto;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--bg1);
  margin-bottom: 10px;
  max-height: 520px;
  overflow-y: auto;
}
.rt {
  width: 100%;
  border-collapse: collapse;
  font-family: var(--mono);
  font-size: 0.76rem;
}
.rt thead {
  position: sticky;
  top: 0;
  z-index: 2;
}
.rt thead th {
  background: var(--bg2);
  color: var(--muted);
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 8px 10px;
  text-align: center;
  white-space: nowrap;
  border-bottom: 1px solid var(--border);
}
.rt thead th.col-stock { text-align: left; padding-left: 12px; }
.rt tbody tr {
  border-bottom: 1px solid var(--border);
  transition: background 0.12s;
}
.rt tbody tr:nth-child(even) { background: rgba(148,163,184,0.05); }
.rt tbody tr:hover { background: rgba(9,105,218,0.10) !important; }
.rt td {
  padding: 7px 10px;
  text-align: center;
  color: var(--text);
  white-space: nowrap;
}
.rt td.col-rank {
  color: var(--muted);
  font-size: 0.68rem;
  width: 28px;
  text-align: right;
  padding-right: 6px;
}
.rt td.col-stock {
  text-align: left;
  padding-left: 12px;
  font-weight: 700;
  color: var(--text);
  font-size: 0.78rem;
  min-width: 110px;
}
/* TradingView link — matches bold stock text, no underline by default */
.tv-link {
  color: var(--text);
  text-decoration: none;
  font-weight: 700;
  transition: color 0.15s;
}
.tv-link:hover {
  color: var(--blue);
  text-decoration: underline;
}
.rt td.col-num {
  font-variant-numeric: tabular-nums;
  text-align: right;
}
/* score cell: number + mini bar */
.score-cell { display: flex; flex-direction: column; align-items: center; gap: 3px; }
.score-num  { font-weight: 600; font-size: 0.76rem; }
.score-bar  { width: 36px; height: 3px; background: var(--bg3); border-radius: 2px; overflow: hidden; }
.score-fill { height: 100%; border-radius: 2px; }
/* size% bar chip */
.size-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  background: var(--bg2);
  border-radius: 4px;
  padding: 2px 7px;
  font-size: 0.72rem;
  color: var(--text);
}
.size-bar  { width: 28px; height: 3px; background: var(--bg3); border-radius: 2px; overflow: hidden; }
.size-fill { height: 100%; border-radius: 2px; background: var(--blue); }
/* signal class badge inside table */
.tbl-badge {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 4px;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.07em;
  white-space: nowrap;
  cursor: default;
}

/* ── Tooltip triggers ── */
/* All tooltip logic is JS-driven (floating #ms-tip div at document level).
   No position:absolute inside overflow:hidden — tooltips are never clipped. */
[data-tip-title] { cursor: default; }
.tip-underline {
  border-bottom: 1px dashed rgba(15,23,42,0.35);
  cursor: default;
}
/* #ms-tip styles are injected into window.parent.document by _TOOLTIP_JS */

/* ── Breakdown panel ── */
.breakdown-row {
  display: flex; align-items: center; gap: 8px;
  padding: 4px 0; border-bottom: 1px solid var(--border);
}
.breakdown-label { flex:1; font-size:10px; color:var(--muted); }
.breakdown-bar   { flex:2; height:5px; background:var(--bg2); border-radius:3px; overflow:hidden; }
.breakdown-fill  { height:100%; border-radius:3px; }
.breakdown-val   { font-size:10px; font-weight:600; font-family:var(--mono); width:36px; text-align:right; }

/* ── Validation strip ── */
.val-strip {
  display: flex; gap:10px; align-items:center;
  padding: 5px 10px; background:var(--bg2); border-radius:6px; margin:3px 0;
}
.val-label {
  font-size:9px; color:var(--muted); letter-spacing:0.08em;
  text-transform:uppercase; width:80px; flex-shrink:0;
}

/* ── Setup Persistence Badges ── */
.freshness-badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 8px; border-radius: 4px;
  font-size: 10px; font-weight: 700; font-family: var(--mono);
  white-space: nowrap;
}
.freshness-fresh   { background: rgba(63,185,80,0.15);  border: 1px solid rgba(63,185,80,0.4);  color: #3fb950; }
.freshness-mature  { background: rgba(245,197,66,0.12); border: 1px solid rgba(245,197,66,0.35); color: #f5c542; }
.freshness-late    { background: rgba(248,81,73,0.12);  border: 1px solid rgba(248,81,73,0.35);  color: #f85149; }
.freshness-expired { background: rgba(139,148,158,0.1); border: 1px solid rgba(139,148,158,0.3); color: #8b949e; }

.trade-status-badge {
  display: inline-block; padding: 2px 7px; border-radius: 4px;
  font-size: 9px; font-weight: 700; font-family: var(--mono);
  white-space: nowrap; letter-spacing: 0.04em;
}
.ts-waiting      { background: rgba(88,166,255,0.12); border:1px solid rgba(88,166,255,0.35); color:#58a6ff; }
.ts-triggered    { background: rgba(63,185,80,0.15);  border:1px solid rgba(63,185,80,0.4);   color:#3fb950; }
.ts-t1           { background: rgba(163,113,247,0.15);border:1px solid rgba(163,113,247,0.4); color:#a371f7; }
.ts-t2           { background: rgba(245,197,66,0.15); border:1px solid rgba(245,197,66,0.4);  color:#f5c542; }
.ts-expired      { background: rgba(139,148,158,0.1); border:1px solid rgba(139,148,158,0.3); color:#8b949e; }
.ts-invalidated  { background: rgba(248,81,73,0.12);  border:1px solid rgba(248,81,73,0.35);  color:#f85149; }

/* ── Active Plans tab table ── */
.ap-table { width:100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }
.ap-table th {
  text-align:left; padding:6px 8px; font-size:11px; font-weight:800; color:var(--text);
  letter-spacing:0.06em; text-transform:uppercase; border-bottom:1px solid var(--border);
}
.ap-table td { padding:6px 8px; border-bottom:1px solid var(--border); font-size:12px; }
.ap-table td, .ap-table td * { font-size:12px !important; font-family: var(--mono) !important; }
.ap-table tr:hover { filter: brightness(1.12); }
/* [2026-09-09, SG request: "colors should be light... direction of
   confidence"] Was four unrelated, fairly saturated hues (blue/orange/
   purple/green) with no ordering relationship to each other. Replaced
   with a single light-blue ramp, one hue at increasing opacity/border
   strength, walking PB → MOM → FP → CV4 in that order — SG's assumed
   typical hit sequence (PB fires first alone, MOM/FP corroborate,
   CV4/LS's original Actionable read is the last, most-confirmed leg)
   — so a darker/more visible row genuinely reads as "further along
   that confirmation chain", not just "a different, unrelated source".
   All four stay light (max 0.16 background alpha) per SG's request —
   this is a confidence GRADIENT, not a return to solid/saturated
   fills. Kept the base hue (#58a6ff) matching the LS/CV4 badge color
   already used elsewhere in this file, rather than inventing a new
   accent color with no other meaning in the app. */
.ap-row-pb  { background: rgba(88,166,255,0.045); border-left: 3px solid rgba(88,166,255,0.35); }
.ap-row-mom { background: rgba(88,166,255,0.08);  border-left: 3px solid rgba(88,166,255,0.5);  }
.ap-row-fp  { background: rgba(88,166,255,0.12);  border-left: 3px solid rgba(88,166,255,0.65); }
.ap-row-cv4 { background: rgba(88,166,255,0.16);  border-left: 3px solid #58a6ff; }

/* ── Setup Lifecycle Timeline Panel ── */
.lifecycle-panel {
  background: var(--bg1); border: 1px solid var(--border);
  border-radius: 8px; padding: 14px 16px; margin-top: 8px;
}
.lifecycle-title {
  font-size: 10px; font-weight: 700; color: var(--muted);
  letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 12px;
}
.lc-timeline {
  display: flex; align-items: center; gap: 0;
  overflow-x: auto; padding-bottom: 4px;
}
.lc-node {
  display: flex; flex-direction: column; align-items: center;
  min-width: 80px; position: relative;
}
.lc-node-circle {
  width: 28px; height: 28px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 11px; font-weight: 700; border: 2px solid;
  z-index: 1; position: relative;
}
.lc-node-label  { font-size: 9px; font-weight: 700; margin-top: 5px; letter-spacing: 0.05em; text-align: center; }
.lc-node-date   { font-size: 8px; color: var(--muted); margin-top: 2px; text-align: center; }
.lc-connector   { flex: 1; height: 2px; min-width: 20px; margin-bottom: 14px; }
.lc-node.done   .lc-node-circle { opacity: 1; }
.lc-node.pending .lc-node-circle { opacity: 0.3; }

/* ── Locked Plan Grid ── */
.locked-plan-grid {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 6px; margin-top: 10px;
}
.locked-level {
  background: var(--bg2); border: 1px solid var(--border);
  border-radius: 6px; padding: 8px 10px;
  text-align: center; font-family: var(--mono);
}
.locked-level .ll-label { font-size: 9px; font-weight: 700; color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px; }
.locked-level .ll-value { font-size: 14px; font-weight: 700; }

/* ── Five Pillars tile strip (borrowed from pages/five_pillars.py so the
   Scanner page's individual-stock breakdown renders identically) ── */
.fp-strip {
  display:grid; grid-template-columns:repeat(5,1fr); gap:8px; margin-bottom:10px;
}
@media (max-width: 900px) { .fp-strip { grid-template-columns:repeat(2,1fr); } }
.fp-tile {
  background:var(--bg1); border:1px solid var(--border); border-radius:8px;
  padding:8px 10px; border-top:3px solid var(--c); min-width:0;
}
.fp-tile-top { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:4px; }
.fp-tile-name { font-size:10px; font-weight:700; color:var(--text); text-transform:uppercase; letter-spacing:0.03em; }
.fp-tile-score { font-size:15px; font-weight:700; }
.fp-tile-max { font-size:9px; color:var(--muted); font-weight:400; }
.fp-tile-line { font-size:9.5px; color:var(--muted); line-height:1.5; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.fp-tile-line b { color:var(--text); font-weight:600; }

.fp-stock-header {
  background:var(--bg2); border:1px solid var(--border); border-radius:8px;
  padding:8px 12px; margin-bottom:10px;
  display:flex; flex-wrap:wrap; gap:14px; align-items:center;
}
.fp-sh-item { font-size:10.5px; color:var(--muted); white-space:nowrap; }
.fp-sh-item b { color:var(--text); font-family:var(--mono); font-weight:700; margin-left:4px; }

.fp-badge {
  display:inline-block; padding:2px 9px; border-radius:4px;
  font-size:10px; font-weight:700; letter-spacing:0.04em; white-space:nowrap;
}

/* ══════════════════════════════════════════════════════════════
   MARKET INTELLIGENCE / TOP GAINERS / SECTOR HEATMAP / ROTATION
   (Live Scanner redesign, 2026-07)
   ══════════════════════════════════════════════════════════════ */

.ti-panel {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  height: 100%;
}
.ti-panel-title {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 12px;
  display: flex;
  align-items: center;
  gap: 6px;
}

/* Market Intelligence stat grid */
.ti-mi-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 14px 18px;
}
.ti-mi-label {
  font-size: 9.5px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 4px;
}
.ti-mi-value {
  font-size: 17px;
  font-weight: 700;
  font-family: var(--mono);
  color: var(--text);
  line-height: 1.15;
}
.ti-mi-sub { font-size: 9.5px; margin-top: 2px; font-family: var(--mono); }
.ti-mi-sub .a { color: var(--green); }
.ti-mi-sub .d { color: var(--red); }

/* Top Gainers */
.ti-gainers-row {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 0;
  border-bottom: 1px solid var(--border);
  font-size: 12px;
}
.ti-gainers-row:last-child { border-bottom: none; }
.ti-gainers-rank { color: var(--muted); font-size: 10.5px; width: 14px; flex-shrink: 0; }
.ti-gainers-sym  { color: var(--text); font-weight: 600; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ti-gainers-price {
  color: var(--muted); font-family: var(--mono); font-weight: 600;
  font-size: 10.5px; width: 66px; flex-shrink: 0; text-align: right;
  white-space: nowrap;
}
.ti-gainers-chg  {
  color: var(--green); font-family: var(--mono); font-weight: 700; font-size: 11.5px;
  white-space: nowrap; width: 64px; flex-shrink: 0; text-align: right;
}
.ti-gainers-badge {
  font-size: 9px; font-weight: 700; padding: 1px 7px; border-radius: 3px;
  white-space: nowrap; letter-spacing: 0.03em;
  width: 84px; flex-shrink: 0; text-align: center; box-sizing: border-box;
}
.ti-gainers-link {
  text-align: center; margin-top: 10px; font-size: 11px;
}
.ti-gainers-link a { color: var(--blue); text-decoration: none; font-weight: 600; }

/* Sector Opportunity Board */
.ti-sob-wrap { display: grid; grid-template-columns: 1fr 130px; gap: 14px; }
.ti-sob-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
}
.ti-sob-card {
  border-radius: 8px;
  padding: 10px 11px 8px;
  min-height: 86px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.ti-sob-top { display: flex; align-items: center; justify-content: space-between; }
.ti-sob-name { font-size: 10.5px; font-weight: 700; color: rgba(255,255,255,0.92); }
.ti-sob-trend { font-size: 12px; font-weight: 700; }
.ti-sob-trend.up      { color: #4ade80; }
.ti-sob-trend.down    { color: #fca5a5; }
.ti-sob-trend.neutral { color: #fbbf24; }
.ti-sob-score { font-size: 24px; font-weight: 700; font-family: var(--mono); color: #fff; line-height: 1.05; margin: 2px 0; }
.ti-sob-meta  { font-size: 9.5px; font-weight: 600; color: rgba(255,255,255,0.75); font-family: var(--mono); letter-spacing: 0.02em; }
.ti-sob-spark { display: block; margin-top: 3px; }
.ti-sob-hint {
  grid-column: 1 / -1;
  text-align: center; font-size: 10.5px; color: var(--blue);
  margin-top: 10px; cursor: default;
}
.ti-sob-legend {
  background: var(--bg1); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 11px; font-size: 9.5px; color: var(--muted);
}
.ti-sob-legend-title { font-size: 9px; font-weight: 700; letter-spacing: 0.05em; color: var(--text); margin-bottom: 2px; }
.ti-sob-legend-range { font-size: 8.5px; color: var(--muted); margin-bottom: 8px; }
.ti-sob-legend-key { display: flex; gap: 6px; margin: 2px 0; }
.ti-sob-legend-key b { color: var(--text); }

/* Leadership Rotation — Sector Momentum list */
.ti-lead-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.ti-mom-title {
  font-size: 9.5px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 8px;
}
.ti-mom-row {
  display: flex; align-items: center; justify-content: space-between;
  font-size: 11.5px; color: var(--text); padding: 4px 0;
}
.ti-mom-name { display: flex; align-items: center; gap: 6px; }
.ti-mom-name .arrow-up   { color: var(--green); font-weight: 700; }
.ti-mom-name .arrow-down { color: var(--red); font-weight: 700; }
.ti-mom-val { font-family: var(--mono); font-weight: 700; font-size: 11.5px; }
.ti-mom-val.up   { color: var(--green); }
.ti-mom-val.down { color: var(--red); }
.ti-mom-note { font-size: 9px; color: var(--muted); margin-top: 6px; font-style: italic; }

/* Leadership Rotation — Net Inflow donut + Top 3 lists */
.ti-inflow-ring-wrap { position: relative; width: 108px; height: 108px; margin: 0 auto 10px; }
.ti-inflow-center {
  position: absolute; inset: 0; display: flex; flex-direction: column;
  align-items: center; justify-content: center; text-align: center;
}
.ti-inflow-value { font-size: 14px; font-weight: 700; font-family: var(--mono); color: var(--text); line-height: 1.1; }
.ti-inflow-label { font-size: 8px; color: var(--muted); margin-top: 2px; text-transform: uppercase; letter-spacing: 0.04em; }
.ti-inflow-list-title {
  font-size: 9.5px; font-weight: 700; letter-spacing: 0.03em; margin: 8px 0 4px;
}
.ti-inflow-list-title.up   { color: var(--green); }
.ti-inflow-list-title.down { color: var(--red); }
.ti-inflow-list-row {
  display: flex; align-items: center; justify-content: space-between;
  font-size: 10.5px; color: var(--text); padding: 2px 0;
}
.ti-inflow-list-val { font-family: var(--mono); font-weight: 700; }
.ti-inflow-list-val.up   { color: var(--green); }
.ti-inflow-list-val.down { color: var(--red); }

/* Market Breadth mini-stats (still used by MARKET INTELLIGENCE panel) */
.ti-breadth-title {
  font-size: 10px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--muted); margin: 4px 0 8px; padding-top: 10px; border-top: 1px solid var(--border);
}
.ti-breadth-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 8px;
}
.ti-breadth-stat { text-align: left; }
.ti-breadth-num { font-size: 16px; font-weight: 700; font-family: var(--mono); line-height: 1.1; }
.ti-breadth-num.up   { color: var(--green); }
.ti-breadth-num.down { color: var(--red); }
.ti-breadth-lbl { font-size: 9px; color: var(--muted); margin-top: 2px; white-space: nowrap; }

/* Scores & Thresholds button card */
.ti-thresh-card {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 14px;
  height: 100%;
  display: flex; flex-direction: column; justify-content: center; align-items: center;
  text-align: center;
  gap: 8px;
}
.ti-thresh-icon { font-size: 18px; color: var(--muted); }
.ti-thresh-label { font-size: 11px; font-weight: 600; color: var(--text); }

/* ══════════════════════════════════════════════════════════════
   MARKET OVERVIEW  (replaces old Market Intelligence + status row, 2026-07)
   ══════════════════════════════════════════════════════════════ */

.mo-panel {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px 20px 16px;
  margin-bottom: 14px;
}
.mo-title {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 14px;
}
.mo-title .mo-scan-chip {
  margin-left: auto;
  font-size: 10.5px;
  font-weight: 500;
  text-transform: none;
  letter-spacing: normal;
  color: var(--muted);
}
.mo-title .mo-scan-chip b { color: var(--text); }

.mo-info { opacity: 0.6; font-size: 9px; }
.mo-spark { width: 100%; max-width: 200px; height: 64px; flex-shrink: 0; }
.mo-bar-track {
  height: 5px;
  background: var(--bg3);
  border-radius: 3px;
  margin-top: 8px;
  overflow: hidden;
}
.mo-bar-fill { height: 100%; border-radius: 3px; transition: width 0.3s; }
.mo-bar-track.mo-bar-split { margin-top: 4px; }
.mo-bar-legend {
  display: flex;
  justify-content: space-between;
  font-size: 9px;
  font-weight: 600;
  color: var(--muted);
  margin-top: 6px;
}
.mo-bar-legend .a { color: var(--green); }
.mo-bar-legend .d { color: var(--red); }

/* ── Health row: Regime / Trend / Breadth / 52W Hi-Lo / EMA / Gate ── */
.mo-health-row {
  display: grid;
  grid-template-columns: 1.4fr 1fr 1fr 0.85fr 0.85fr 0.85fr;
  gap: 10px;
  margin-bottom: 14px;
}
@media (max-width: 1100px) { .mo-health-row { grid-template-columns: repeat(3, 1fr); } }
@media (max-width: 700px)  { .mo-health-row { grid-template-columns: repeat(2, 1fr); } }
.mo-health-card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
}
.mo-health-label {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 6px;
  display: flex;
  align-items: center;
  gap: 5px;
  cursor: default;
}
.mo-health-value {
  font-size: 18px;
  font-weight: 700;
  font-family: var(--mono);
  color: var(--text);
  line-height: 1.1;
}
.mo-health-value .a { color: var(--green); }
.mo-health-value .d { color: var(--red); }

/* ── Regime card ── */
.mo-regime-card { display: flex; gap: 10px; align-items: flex-start; }
.mo-regime-icon { font-size: 20px; line-height: 1; }
.mo-regime-body { flex: 1; min-width: 0; }
.mo-regime-tag {
  font-size: 20px;
  font-weight: 800;
  font-family: var(--mono);
  margin: 2px 0 5px;
}
.mo-regime-note { font-size: 10.5px; color: var(--muted); line-height: 1.4; }

/* ── Mini-pair cards (52W Hi/Lo, EMA breadth, VIX/ADX gate) ── */
.mo-mini-pair { display: flex; justify-content: space-between; gap: 10px; }
.mo-mini-item { flex: 1; min-width: 0; }
.mo-mini-label {
  font-size: 9px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.03em;
  margin-bottom: 4px;
}
.mo-mini-val {
  font-size: 15px;
  font-weight: 700;
  font-family: var(--mono);
  color: var(--text);
}
.mo-mini-val.a { color: var(--green); }
.mo-mini-val.d { color: var(--red); }
.mo-gate-mini-top { display: flex; align-items: center; gap: 4px; margin-bottom: 3px; }
.mo-gate-mini-icon { font-size: 11px; }
.mo-gate-mini-check { margin-left: auto; font-weight: 700; font-size: 11px; }
.mo-gate-mini-qual { font-size: 9px; color: var(--muted); font-weight: 600; margin-left: 5px; }

/* ── Index cards row (NIFTY 50 / SENSEX / BANK NIFTY) ── */
.mo-index-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 14px;
}
@media (max-width: 1200px) { .mo-index-grid { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 900px) { .mo-index-grid { grid-template-columns: 1fr; } }
.mo-index-card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
}
.mo-index-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 8px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.mo-index-badge {
  font-size: 9.5px;
  font-weight: 600;
  color: var(--muted);
  background: rgba(255,255,255,0.05);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 1px 6px;
}

/* ── EMA20/50/200 badge row ── */
.mo-index-ema-row { display: flex; gap: 6px; margin-bottom: 10px; }
.mo-index-ema-item {
  flex: 1;
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 7px;
  text-align: center;
}
.mo-index-ema-label {
  font-size: 8.5px;
  font-weight: 700;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.03em;
  margin-bottom: 2px;
}
.mo-index-ema-val { font-size: 11.5px; font-weight: 700; font-family: var(--mono); }
.mo-index-ema-check { font-size: 10px; }

.mo-index-row {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
}
.mo-index-price {
  font-size: 28px;
  font-weight: 700;
  font-family: var(--mono);
  color: var(--text);
  line-height: 1.1;
}
.mo-index-chg { margin-top: 6px; font-family: var(--mono); font-size: 12.5px; }

.mo-index-ohlc-row {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 6px;
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
}
.mo-index-ohlc-item { text-align: left; }
.mo-index-ohlc-label {
  font-size: 9px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 3px;
}
.mo-index-ohlc-val { font-size: 12px; font-weight: 700; font-family: var(--mono); }

.mo-index-oi-row {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 8px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
}
.mo-index-oi-item { text-align: left; }
.mo-index-oi-label {
  font-size: 9px;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-bottom: 3px;
}
.mo-index-oi-val { font-size: 12.5px; font-weight: 700; font-family: var(--mono); }
.mo-index-oi-meta { font-size: 9px; color: var(--muted); margin-top: 2px; }

.mo-index-expiry { font-size: 9.5px; color: var(--muted); margin-top: 8px; }

.mo-index-dore-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
  cursor: help;
}
.mo-index-dore-badge {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.02em;
  padding: 3px 8px;
  border-radius: 5px;
  border: 1px solid;
  font-family: var(--mono);
}
.mo-index-dore-conf { font-size: 11px; font-weight: 700; font-family: var(--mono); }
.mo-index-dore-reason {
  font-size: 9.5px;
  color: var(--muted);
  margin-top: 4px;
  line-height: 1.35;
}
.mo-index-dore-warn {
  font-size: 9px;
  color: #d29922;
  margin-top: 2px;
}

/* ── News Impact panel (table card, matches mockup) ── */
.ni-panel {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px 20px 16px;
  margin-bottom: 14px;
}
.ni-title {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 14px;
}
.ni-title .ni-viewall {
  margin-left: auto;
  font-size: 10.5px;
  font-weight: 500;
  text-transform: none;
  letter-spacing: normal;
  color: var(--blue);
  text-decoration: none;
}
.ni-title .ni-viewall:hover { text-decoration: underline; }

.ni-grid {
  display: grid;
  /* 2026-07-19: reordered to match refreshed mockup — Time / Sector /
     Stock / Impact / Confidence / Recommendation / Headline / Source.
     Headline moved to the wide trailing slot (1fr) since it's the only
     variable-length field; everything left of it is a fixed-width
     label/badge column. */
  grid-template-columns: 54px 80px 86px 98px 100px 140px 128px 1fr 90px;
  column-gap: 0;
  /* 2026-07-19: top-align, not center — rows with a wrapped stock-chip
     line or an event-type line under Impact are taller than plain rows;
     center-aligning made those rows' single-line cells float at
     different heights row-to-row, which read as messy rather than
     tabular. Top-aligning keeps every cell's first line flush, so the
     grid reads as a real table even when row heights vary. */
  align-items: start;
}
.ni-head {
  font-size: 9.5px; font-weight: 700; letter-spacing: 0.04em;
  text-transform: uppercase; color: var(--muted);
  padding: 7px 0;
  background: rgba(255,255,255,0.035);
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
.ni-row {
  padding: 9px 0;
  border-bottom: 1px solid var(--border);
}
/* 2026-07-19: real table feel — a light vertical rule between columns
   (matches the mockup's grid lines) and alternating row tint so the eye
   tracks across a row instead of the columns blurring together. Applied
   to every grid cell via the shared .ni-grid > div selector rather than
   per-column classes, so it holds even as columns get added/reordered. */
.ni-grid > div { border-right: 1px solid var(--border); padding: 0 10px; }
.ni-grid > div:first-child { padding-left: 2px; }
.ni-grid > div:last-child { border-right: none; padding-right: 0; }
.ni-row:nth-of-type(even) { background: rgba(255,255,255,0.018); }
.ni-row:last-child { border-bottom: none; }
.ni-time { font-size: 11px; font-family: var(--mono); color: var(--muted); }
.ni-headline {
  font-size: 12.5px; font-weight: 600; color: var(--text); text-decoration: none;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; display: block;
}
.ni-headline:hover { text-decoration: underline; }
.ni-stocks { display: flex; flex-wrap: wrap; gap: 4px; }
.ni-symbol-chip {
  display: inline-block; padding: 1px 6px; border-radius: 4px;
  background: rgba(88,166,255,0.12); border: 1px solid rgba(88,166,255,0.35);
  color: var(--blue); font-size: 9.5px; font-weight: 700; font-family: var(--mono);
  text-decoration: none;
}
.ni-symbol-chip:hover { background: rgba(88,166,255,0.22); text-decoration: none; }
.ni-sector { font-size: 11px; color: var(--muted); }
.ni-source {
  font-size: 10px; color: var(--muted); text-align: right;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}

/* 2026-07-19: Impact is now plain colored text (mockup style) rather
   than a filled/bordered pill — Recommendation keeps the pill treatment
   below since that's still a badge-like decision, whereas Impact reads
   more like a labeled fact. */
.ni-impact-text { font-size: 12px; font-weight: 700; white-space: nowrap; }
.ni-impact-pos { color: var(--green); }
.ni-impact-neg { color: var(--red); }
.ni-impact-neu { color: var(--muted); }
.ni-impact-limit { color: #d29922; }

.ni-pill {
  display: inline-block; padding: 3px 11px; border-radius: 12px;
  font-size: 10.5px; font-weight: 700; letter-spacing: 0.03em;
  white-space: nowrap;
}
.ni-rec-dash { color: var(--muted); font-size: 11px; font-family: var(--mono); }

/* ── 2026-07-19: richer news classification (event type) ── */
.ni-impact-stack { display: flex; flex-direction: column; gap: 2px; }
.ni-event-type {
  font-size: 9.5px; color: var(--muted); font-family: var(--mono);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100px;
}
.ni-mag-high { color: var(--text); }
.ni-mag-medium { color: var(--muted); }
.ni-mag-low { color: var(--muted); opacity: 0.5; }

/* 2026-07-19: standalone Confidence column — reuses the same magnitude
   value (High/Medium/Low) already returned by news_sentiment.py, just
   surfaced as its own labeled column (mockup) instead of only living as
   dots tucked under Impact. Same ni-mag-* color scale for consistency
   between the two spots it now appears. */
.ni-confidence { font-size: 11.5px; font-weight: 600; }
.ni-confidence-dash { color: var(--muted); font-size: 11px; font-family: var(--mono); }

/* signal-check: flags when a headline's sentiment agrees/disagrees with
   the stock's CURRENT scan Recommendation. Display-only -- purely a
   human-readable cross-check, never feeds back into CV1/gates. */
.ni-rec-wrap { display: flex; align-items: center; gap: 5px; }
.ni-signal-check { font-size: 11px; font-weight: 700; cursor: default; }
.ni-signal-confirm { color: var(--green); }
.ni-signal-contradict { color: var(--red); }
</style>
"""

# ── TOOLTIP JS ────────────────────────────────────────────────────
# Injected once per table render.
# The tooltip div is appended to window.parent.document.body so it escapes
# Streamlit's sandboxed iframe and renders at the true browser viewport level.
# Mouse events are also listened on the parent document so clientX/Y match
# the fixed-position coordinates of the tooltip div.
_TOOLTIP_JS = """
<script>
(function(){
  // Try to attach to parent frame; fall back to current document if cross-origin blocked
  var ROOT;
  try { ROOT = window.parent; ROOT.document.body; } catch(e){ ROOT = window; }
  var doc = ROOT.document;

  var FLAG = '_msTipInit_v2';
  if(ROOT[FLAG]) return;
  ROOT[FLAG] = true;

  var TIP_CSS = [
    '#ms-tip{position:fixed;z-index:2147483647;pointer-events:none;max-width:280px;',
    'background:#1c2333;border:1px solid rgba(255,255,255,0.18);border-radius:8px;',
    'padding:10px 14px;font-family:\"JetBrains Mono\",\"Fira Code\",monospace;',
    'font-size:0.71rem;color:#e6edf3;line-height:1.65;',
    'box-shadow:0 10px 32px rgba(0,0,0,0.7);display:none;transition:opacity .1s;}',
    '#ms-tip .tip-title{font-size:0.73rem;font-weight:700;color:#f5c542;',
    'margin-bottom:5px;letter-spacing:0.05em;display:block;border-bottom:1px solid rgba(255,255,255,0.1);padding-bottom:5px;}'
  ].join('');

  if(!doc.getElementById('ms-tip-style')){
    var s = doc.createElement('style');
    s.id  = 'ms-tip-style';
    s.textContent = TIP_CSS;
    doc.head.appendChild(s);
  }

  var tip = doc.getElementById('ms-tip');
  if(!tip){
    tip = doc.createElement('div');
    tip.id = 'ms-tip';
    tip.innerHTML = '<span class=\"tip-title\" id=\"ms-tip-title\"></span><div id=\"ms-tip-body\"></div>';
    doc.body.appendChild(tip);
  }

  var ttl   = doc.getElementById('ms-tip-title');
  var tbody = doc.getElementById('ms-tip-body');
  var PAD   = 16;

  function _showTip(el, e){
    if(!el) return;
    ttl.textContent = el.getAttribute('data-tip-title') || '';
    tbody.innerHTML = (el.getAttribute('data-tip-body') || '').replace(/\\n/g,'<br>');
    tip.style.display = 'block';
    _moveTip(e);
  }

  function _moveTip(e){
    if(tip.style.display === 'none') return;
    var tw = tip.offsetWidth || 200;
    var th = tip.offsetHeight || 100;
    var vw = (ROOT.innerWidth  || doc.documentElement.clientWidth)  - 8;
    var vh = (ROOT.innerHeight || doc.documentElement.clientHeight) - 8;
    var x  = (e.clientX || 0) + PAD;
    var y  = (e.clientY || 0) + PAD;
    if(x + tw > vw) x = (e.clientX || 0) - tw - PAD;
    if(y + th > vh) y = (e.clientY || 0) - th - PAD;
    if(x < 4) x = 4;
    if(y < 4) y = 4;
    tip.style.left = x + 'px';
    tip.style.top  = y + 'px';
  }

  doc.addEventListener('mouseover', function(e){
    var el = e.target && e.target.closest ? e.target.closest('[data-tip-title]') : null;
    if(!el){ tip.style.display='none'; return; }
    _showTip(el, e);
  });
  doc.addEventListener('mousemove', _moveTip);
  doc.addEventListener('mouseleave', function(){ tip.style.display='none'; });
  doc.addEventListener('mouseout', function(e){
    var t = e.relatedTarget;
    if(!t || !t.closest || !t.closest('[data-tip-title]')) tip.style.display='none';
  });
})();
</script>
"""

# ── HELPERS ───────────────────────────────────────────────────────

# Score-column thresholds: above = green (#3fb950), below = amber (#d29922)
# [FIX] These were 65/50/50 — stale vs decision_engine.py's actual Actionable
# gate, which requires Leadership>=70, Conviction>=60 (conviction_level
# "Actionable" default), Entry Quality>=60 (_classify_category_with_settings).
# Kept in sync with those three numbers so the score-column coloring agrees
# with what actually qualifies a stock, rather than an older, looser cut
# that predates the v8-v9 tightening.
_SCORE_THRESHOLDS = {
    "Leadership":    70,
    "Conviction":    60,
    "Entry Quality": 60,
}

def _score_color(v: float, invert: bool = False, threshold: float | None = None) -> str:
    """
    If `threshold` is supplied: green above threshold, amber below.
    Otherwise fall back to the legacy 5-band gradient.
    """
    if invert:
        if v >= 60: return "#f85149"
        if v >= 35: return "#d29922"
        return "#3fb950"
    if threshold is not None:
        return "#3fb950" if v >= threshold else "#d29922"
    # Legacy gradient (used for Extension, score cards, etc.)
    if v >= 80: return "#f5c542"
    if v >= 65: return "#3fb950"
    if v >= 50: return "#4ade80"
    if v >= 35: return "#d29922"
    return "#f85149"


def _bar(value: int, color: str) -> str:
    pct = min(100, max(0, value))
    return (
        f'<div class="sc-bar-track">'
        f'<div class="sc-bar-fill" style="width:{pct}%;background:{color}"></div>'
        f'</div>'
    )


def _sc_badge(signal_class: str) -> str:
    color, label = _SC_STYLE.get(signal_class, ("#484f58", signal_class))
    return (
        f'<span class="sc-badge" '
        f'style="color:{color};background:{color}18;border:1px solid {color}44">'
        f'{label}</span>'
    )


def _cat_badge(category: str) -> str:
    color, label = _CAT_STYLE.get(category, ("#484f58", category))
    return (
        f'<span class="sc-badge" '
        f'style="color:{color};background:{color}14;border:1px solid {color}30;font-size:9px">'
        f'{label}</span>'
    )


_PROFILE_STYLE = {
    "Runner":       ("#f0883e", "⚡ Runner"),      # orange — momentum without base
    "Aligned":      ("#3fb950", "✓ Aligned"),      # green  — both engines agree
    "Base Builder": ("#58a6ff", "◎ Base Builder"), # blue   — structure ahead of price
}

def _profile_badge(profile: str) -> str:
    color, label = _PROFILE_STYLE.get(profile, ("#484f58", profile))
    return (
        f'<span class="sc-badge" '
        f'style="color:{color};background:{color}14;border:1px solid {color}30;font-size:9px">'
        f'{label}</span>'
    )


def _tip_attrs(title: str, body: str) -> str:
    """Return data attributes for the JS floating tooltip.  Safe for HTML attribute context."""
    safe_title = title.replace('"', "&quot;")
    safe_body  = body.replace('"', "&quot;").replace("\n", "\\n")
    return f'data-tip-title="{safe_title}" data-tip-body="{safe_body}"'


def _th_tooltip(label: str, col_key: str) -> str:
    """Build a <th> with tooltip data-attrs for a known column."""
    if col_key in _COL_TOOLTIPS:
        title, body = _COL_TOOLTIPS[col_key]
        return f'<th><span class="tip-underline" {_tip_attrs(title, body)}>{label}</span></th>'
    return f'<th>{label}</th>'








def _tv_option_symbol(symbol: str, direction: str, strike, expiry: str) -> str:
    """Builds a TradingView NSE F&O *contract* symbol — e.g.
    NSE:NIFTY240314C22450 for symbol=NIFTY, direction=CE, strike=22450,
    expiry=2024-03-14. Confirmed against TradingView's own docs
    (https://in.tradingview.com/support/solutions/43000480528 — "How can
    I open NSE options on the chart?"): <UNDERLYING><YYMMDD><C|P><STRIKE>
    — 2-digit year/month/day (in that order, NOT day-month-year), a
    single C/P letter (not CE/PE), and the strike as a bare number (NOT
    ×1000 the way US OCC tickers pad it). Returns "" if expiry/strike/
    direction don't parse cleanly — callers fall back to a plain
    (non-linked) label in that case rather than emitting a broken link.
    """
    try:
        d = datetime.fromisoformat(str(expiry)[:10])
    except Exception:
        return ""
    direction = str(direction or "").upper().strip()
    opt_letter = {"CE": "C", "PE": "P"}.get(direction)
    if opt_letter is None:
        return ""
    try:
        strike_val = float(strike)
    except (TypeError, ValueError):
        return ""
    strike_str = f"{int(strike_val)}" if strike_val.is_integer() else f"{strike_val:g}"
    yymmdd = d.strftime("%y%m%d")
    sym = str(symbol or "").upper().strip()
    if not sym:
        return ""
    return f"NSE:{sym}{yymmdd}{opt_letter}{strike_str}"


def _tv_option_link(symbol: str, direction: str, strike, expiry: str, css_class: str = "tv-link", label: str = None) -> str:
    """Anchor for an option CONTRACT (not the underlying) — used by the
    Active Plans tab's Strike column and the DORE Options Engine's Live
    Scan table so both open the actual traded contract's chart, not the
    underlying's. Falls back to a plain (non-linked) strike label
    whenever _tv_option_symbol can't build a valid contract symbol
    (missing/malformed strike, direction, or expiry), rather than ever
    emitting a dead or wrong link. Pass `label` to override the default
    bare-strike-number text (e.g. "CE 6000" instead of "6000").
    """
    if label is None:
        label = "—"
        if strike not in (None, "") and not (isinstance(strike, float) and strike != strike):
            try:
                strike_f = float(strike)
                label = f"{int(strike_f)}" if strike_f.is_integer() else f"{strike_f:g}"
            except (TypeError, ValueError):
                label = str(strike)
    tv_sym = _tv_option_symbol(symbol, direction, strike, expiry)
    if not tv_sym:
        return f'<span>{label}</span>'
    url = f"https://www.tradingview.com/chart/?symbol={tv_sym}"
    return (
        f'<a class="{css_class}" href="{url}" target="_blank" '
        f'title="Open {tv_sym} on TradingView">{label}</a>'
    )


def _safe_int(val, default: int = 0) -> int:
    """int(row.get(col, 0)) blows up with ValueError (not TypeError) when
    val is NaN — a per-stock sub-factor can be genuinely missing for a
    given symbol even though the column exists in df, and pandas
    represents that as float('nan'), not None. int(float('nan')) raises
    ValueError: cannot convert float NaN to integer. Route every raw
    numeric cell through this instead of a bare int(...) call.

    2026-08-06: this was originally added (9628e54) then accidentally
    dropped when the Leadership/Conviction redesign was reverted
    (a244b5d used a pre-9628e54 base for this file) — restored here
    alongside re-applying that redesign, since the crash it fixes
    (_perstock_breakdown_table's per-stock breakdown table) is exactly
    what surfaced in production once it was gone."""
    try:
        if val is None:
            return default
        if isinstance(val, float) and math.isnan(val):
            return default
        return int(val)
    except (ValueError, TypeError):
        return default


def _cv4_sector_note(row, muted: str) -> str:
    """Line under the Weekly Sector Strength points: weekly strength, direction arrow, adjusted value."""
    ws = row.get("_cv4_ws")
    if ws is None or pd.isna(ws):
        text = "no weekly data"
    else:
        d, adj = row.get("_cv4_ws_dir"), row.get("_cv4_ws_adj")
        text = f"{ws:.0f}"
        if d is None or pd.isna(d):
            text += " (no dir)"
        elif int(d):
            text += f" {'↑' if int(d) > 0 else '↓'} → {adj:.0f}"
        else:
            text += " → flat"
    return f'<div style="font-size:8px;color:{muted};margin-top:2px;white-space:nowrap">{text}</div>'


def _perstock_breakdown_table(df: pd.DataFrame, dark: bool = False,
                              settings: dict | None = None) -> str:
    """
    Render a scrollable sub-factor table for every stock in df.

    Layout
    ──────
    Frozen left: Stock name | Signal class badge | L / C / EQ totals
    Scrollable right: one column per sub-factor, each cell = pts label +
                      a narrow progress-bar filled to pts/max_pts %.

    Each column header shows the factor name + its MEASURED maximum; hovering
    reveals the scoring bands, with every amount probed from the live
    conviction_score_v1.py functions (`settings` = the scoring settings, so
    cv4_legacy_* overrides are reflected).

    `dark`: [2026-09-08, SG request — "make stock breakdown to dark"]
    This table has always rendered on the light "data table zone" surface
    (--tbl-bg* vars, see the :root comment above) to match the Actionable/
    Pre-Breakout tabs' white rich-results table it sits directly under —
    intentional there. But the Active Setups tab (its OTHER call site,
    _render_active_plans_tab) is dark-themed throughout — the ap-table
    above this expander, the whole rest of that tab — so this same
    light-surface table read as a jarring white box dropped into a dark
    page there, not a deliberate two-tone design. Rather than flip the
    hardcoded colors globally (which would also silently break the
    Actionable tab's own intentional light surface), this now takes a
    `dark` flag: default False keeps every existing call site (the
    Actionable-family tabs) exactly as-is; only the Active Setups call
    site opts in with dark=True.
    """
    if df.empty:
        return ""

    # Palette — light branch is byte-for-byte the original hardcoded
    # values (nothing changes for existing light-zone callers); dark
    # branch reuses this file's own --bg1/--bg2/--border/--text/--muted
    # tokens (see the :root block above) so it matches the Active Setups
    # tab's own dark surface exactly, not an approximation of it.
    if dark:
        _surface   = "#161b22"   # --bg1
        _surface2  = "#1c2333"   # --bg2 (alt row / thead)
        _border    = "rgba(255,255,255,0.08)"   # --border
        _border2   = "rgba(255,255,255,0.16)"   # heavier divider
        _text      = "#e6edf3"   # --text
        _muted     = "#8b949e"   # --muted
        _track     = "rgba(255,255,255,0.06)"   # empty progress-bar track
    else:
        _surface   = "#ffffff"
        _surface2  = "#f1f4f8"
        _border    = "rgba(15,23,42,0.08)"
        _border2   = "rgba(15,23,42,0.14)"
        _text      = "var(--text)"
        _muted     = "#64748b"
        _track     = "rgba(15,23,42,0.06)"

    # ── Factor definitions ─────────────────────────────────────────
    # (df_col, short_label, max_pts, dim_color, tooltip_lines)
    #
    # [2026-10-13] Derived from the live scoring code, not restated here. Each
    # max is MEASURED by driving _leadership_v4/_conviction_v4/_entry_quality_v4
    # and every "+N" in a tooltip is probed from them (see
    # utils/cv4_score_budget.py, utils/cv4_breakdown_spec.py), so the table
    # follows cv4_weight_profile() scale factors, the cv4_legacy_* switches and
    # SMC_SWEEP_BREAK_*_PTS. The hand-written copy that used to live here had
    # drifted after the CV4 de-duplication audit and the bff15d0 SMC collapse
    # (labels summed to 100/100/100; real ceilings were 100/85/79).
    # tests/test_cv4_breakdown_labels.py fails if a label drifts again.
    # Components whose measured max is 0 (e.g. Conviction Volume, removed in
    # the audit) are omitted rather than shown as 0/0.
    FACTORS = _cv4_breakdown_factors(settings)
    # [2026-11-10] SMC removed from the live scores. [2026-12-02] the rescale is now off by
    # default, so sub-scores show at raw values (empty dict = no rescale); they are shown on
    # the rescaled 0-100 basis only when cv4_smc_rescale_when_disabled is turned on.
    _SCALES = _cv4_display_scales(settings)

    # Filter to columns that actually exist in this df
    avail = [(col, lbl, mx, clr, tip)
             for col, lbl, mx, clr, tip in FACTORS if col in df.columns]

    if not avail:
        return ""

    # ── Build header row ───────────────────────────────────────────
    # Group headers: Leadership / Conviction / Entry Quality spans
    dim_spans = [
        ("LEADERSHIP",   "#a371f7", sum(1 for c,_,_,cl,_ in avail if cl == "#a371f7")),
        ("CONVICTION",   "#3fb950", sum(1 for c,_,_,cl,_ in avail if cl == "#3fb950")),
        ("ENTRY QUALITY","#d29922", sum(1 for c,_,_,cl,_ in avail if cl == "#d29922")),
    ]
    group_header = '<tr>'
    # frozen cols: Stock + Signal + L + C + EQ = 5
    group_header += (
        f'<th colspan="5" style="background:{_surface};position:sticky;left:0;z-index:3;'
        f'border-bottom:1px solid {_border};"></th>'
    )
    for dim_name, dim_col, span in dim_spans:
        if span == 0:
            continue
        group_header += (
            f'<th colspan="{span}" style="text-align:center;font-size:9px;font-weight:700;'
            f'color:{dim_col};letter-spacing:0.1em;text-transform:uppercase;'
            f'border-bottom:2px solid {dim_col}44;padding:5px 4px 4px;'
            f'background:{_surface};">{dim_name}</th>'
        )
    group_header += '</tr>'

    # Sub-factor header row
    factor_header = '<tr>'
    # Frozen: Stock
    factor_header += (
        f'<th style="position:sticky;left:0;z-index:3;background:{_surface2};'
        f'min-width:90px;padding:6px 10px 6px 12px;text-align:left;'
        f'font-size:10px;font-weight:600;color:{_muted};white-space:nowrap;'
        f'border-right:1px solid {_border2};">Stock</th>'
    )
    # Frozen: Signal badge
    factor_header += (
        f'<th style="position:sticky;left:90px;z-index:3;background:{_surface2};'
        f'min-width:62px;padding:6px 8px;text-align:center;'
        f'font-size:10px;font-weight:600;color:{_muted};white-space:nowrap;'
        f'border-right:1px solid {_border};">Class</th>'
    )
    # Frozen: L / C / EQ
    for lbl, clr in (("L", "#a371f7"), ("C", "#3fb950"), ("EQ", "#d29922")):
        factor_header += (
            f'<th style="position:sticky;z-index:3;background:{_surface2};'
            f'min-width:32px;padding:6px 6px;text-align:center;'
            f'font-size:10px;font-weight:700;color:{clr};">{lbl}</th>'
        )
    # Frozen divider
    factor_header += (
        f'<th style="position:sticky;z-index:3;background:{_surface2};width:1px;'
        f'padding:0;border-right:2px solid {_border2};"></th>'
    )

    # One column per sub-factor with tooltip
    for _, lbl, mx, clr, tip in avail:
        tip_escaped = tip.replace('"', '&quot;').replace('\n', '&#10;')
        factor_header += (
            f'<th title="{tip_escaped}" style="min-width:72px;padding:5px 6px;'
            f'text-align:center;font-size:9px;font-weight:600;color:{clr};'
            f'white-space:nowrap;cursor:help;border-bottom:2px solid {clr}33;">'
            f'{lbl}<br>'
            f'<span style="font-size:8px;font-weight:400;color:{_muted}">(+{mx})</span>'
            f'</th>'
        )
    factor_header += '</tr>'

    # ── Build data rows ────────────────────────────────────────────
    data_rows = ""
    for i, (_, row) in enumerate(df.iterrows()):
        stock = str(row.get("Stock", row.get("Symbol", "?")))
        # This table's sub-factor bars are pure CV1 (conviction_score_v1.py).
        # The Class badge shown alongside them uses the final Recommendation
        # (CV1 tier + Promotion Engine) — the one and only recommendation
        # shown anywhere on the Scanner page.
        sc    = str(row.get("Recommendation", row.get("CV1_SignalClass", "Watch")))
        ls    = _safe_int(row.get("CV1_Leadership",   0))
        cv    = _safe_int(row.get("CV1_Conviction",   0))
        eq    = _safe_int(row.get("CV1_EntryQuality", 0))
        sc_c, _ = _SC_STYLE.get(sc.upper(), ("#94a3b8", sc))
        row_bg = _surface if i % 2 == 0 else _surface2

        data_rows += f'<tr style="background:{row_bg}">'

        # Frozen: Stock name
        data_rows += (
            f'<td style="position:sticky;left:0;background:{row_bg};'
            f'padding:6px 10px 6px 12px;font-size:11px;font-weight:700;'
            f'color:{_text};white-space:nowrap;z-index:2;'
            f'border-right:1px solid {_border2};">{stock}</td>'
        )

        # Frozen: Signal badge
        data_rows += (
            f'<td style="position:sticky;left:90px;background:{row_bg};'
            f'padding:5px 8px;text-align:center;z-index:2;'
            f'border-right:1px solid {_border};">'
            f'<span style="background:{sc_c}18;border:1px solid {sc_c}44;color:{sc_c};'
            f'font-size:9px;font-weight:700;border-radius:3px;padding:1px 5px;">{sc}</span>'
            f'</td>'
        )

        # Frozen: L / C / EQ totals
        for val, clr in ((ls, "#a371f7"), (cv, "#3fb950"), (eq, "#d29922")):
            data_rows += (
                f'<td style="position:sticky;background:{row_bg};'
                f'padding:5px 6px;text-align:center;z-index:2;">'
                f'<span style="font-size:11px;font-weight:700;color:{clr}">{val}</span>'
                f'</td>'
            )

        # Frozen divider
        data_rows += (
            f'<td style="position:sticky;background:{row_bg};z-index:2;'
            f'width:1px;padding:0;border-right:2px solid {_border2};"></td>'
        )

        # Sub-factor cells
        for col, _, mx, clr, _ in avail:
            pts = int(round(_safe_int(row.get(col, 0)) * _SCALES.get(col, 1.0)))
            pct = min(100, int(pts / mx * 100)) if mx > 0 else 0
            # Colour the bar: full = bright, partial = mid, zero = dark
            bar_clr = clr if pct >= 60 else (clr + "99" if pct > 0 else _track)
            data_rows += (
                f'<td style="padding:5px 6px;text-align:center;min-width:72px;">'
                # pts label
                f'<div style="font-size:10px;font-weight:{"700" if pts > 0 else "400"};'
                f'color:{"" + clr if pts > 0 else _muted};margin-bottom:3px;">'
                f'{"+" if pts > 0 else ""}{pts}</div>'
                # progress bar
                f'<div style="height:4px;background:{_track};'
                f'border-radius:2px;overflow:hidden;">'
                f'<div style="height:100%;width:{pct}%;background:{bar_clr};'
                f'border-radius:2px;transition:width 0.3s;"></div>'
                f'</div>'
                + (_cv4_sector_note(row, _muted) if col == "_cv4_ls_mktsector" else "")
                + f'</td>'
            )

        data_rows += '</tr>'

    if not data_rows:
        return ""

    _rescale_note = (
        f'<span style="text-transform:none;letter-spacing:0;font-weight:400;">'
        f'· SMC is no longer scored; Conviction and Entry Quality points are shown rescaled to '
        f'their 0–100 totals (may differ from the total by a point or two from rounding)</span>'
        if _SCALES else "")

    return f"""
<div style="font-family:'JetBrains Mono','Fira Code',monospace;margin-top:10px;">
  <div style="font-size:9px;font-weight:700;color:{_muted};letter-spacing:0.1em;
  text-transform:uppercase;margin-bottom:6px;">
  📊 Per-stock sub-factor breakdown — hover column headers for scoring conditions
  {_rescale_note}
  </div>
  <div style="overflow-x:auto;border:1px solid {_border};border-radius:8px;">
    <table style="border-collapse:collapse;width:100%;background:{_surface};">
      <thead style="background:{_surface2};">
        {group_header}
        {factor_header}
      </thead>
      <tbody>
        {data_rows}
      </tbody>
    </table>
  </div>
</div>
"""


def _promotion_signals_table(df: pd.DataFrame) -> str:
    """
    Lightweight Promotion Engine signal strip — one row per stock, shown
    directly alongside the scanner results (not a separate scoring page).

    Only meaningful for Actionable/Execute/Elite rows — the Promotion
    Engine never runs on Watch/Developing/Skip, so those rows are skipped.
    """
    if df.empty or "PromoScore" not in df.columns:
        return ""

    _elig = df[df.get("Recommendation", "").isin(["Actionable", "Execute", "Elite"])]
    if _elig.empty:
        return ""

    def _badge(ok: bool, label: str) -> str:
        color = "#3fb950" if ok else "#484f58"
        icon  = "✅" if ok else "▫️"
        return (
            f'<span style="display:inline-flex;align-items:center;gap:4px;'
            f'font-size:10px;color:{color};margin-right:12px;">{icon} {label}</span>'
        )

    rows_html = ""
    for _, row in _elig.iterrows():
        stock   = str(row.get("Stock", ""))
        rec     = str(row.get("Recommendation", ""))
        score   = _safe_int(row.get("PromoScore", 0))
        rr      = float(row.get("PromoRR", 0) or 0)
        promoted= bool(row.get("Promoted", False))
        rec_color = {"Elite": "#ffd700", "Execute": "#22c55e"}.get(rec, "#58a6ff")

        score_color = "#3fb950" if score >= 75 else ("#d29922" if score >= 50 else "#8b949e")

        badges = (
            _badge(bool(row.get("Promo_StochUp", False)),       "Stoch Up") +
            _badge(bool(row.get("Promo_LLConfirmed", False)),   "LL Confirmed") +
            _badge(bool(row.get("Promo_VWAPReversal", False)),  "VWAP Reversal") +
            _badge(bool(row.get("Promo_Institutional", False)), "Institutional")
        )

        reasons = str(row.get("_promo_reasons", "") or "")
        blocked = str(row.get("_promo_blocked", "") or "")
        note = reasons.replace("|", " · ") if promoted else blocked.replace("|", " · ")

        rows_html += (
            '<div style="display:flex;align-items:center;gap:10px;padding:7px 4px;'
            'border-bottom:1px solid rgba(255,255,255,0.06);flex-wrap:wrap;">'
            f'<span style="font-size:11px;font-weight:700;color:var(--text);width:90px;">{stock}</span>'
            f'<span style="font-size:9px;font-weight:700;color:{rec_color};'
            f'text-transform:uppercase;width:70px;">{rec}</span>'
            f'<span style="font-size:10px;color:{score_color};font-weight:700;width:70px;">'
            f'Promo {score}/100</span>'
            f'<span style="font-size:10px;color:#8b949e;width:60px;">R:R {rr:.1f}</span>'
            f'{badges}'
            f'<span style="font-size:9px;color:#8b949e;flex:1;min-width:160px;">{note}</span>'
            '</div>'
        )

    return (
        '<div style="background:#ffffff;border:1px solid rgba(15,23,42,0.08);'
        'border-radius:8px;padding:10px 12px;">'
        '<div style="font-size:9px;font-weight:700;color:#8b949e;letter-spacing:0.08em;'
        'text-transform:uppercase;margin-bottom:6px;">'
        '🚀 Promotion Engine — timing signals (Actionable setups only)</div>'
        f'{rows_html}'
        '</div>'
    )


# ── BREADTH STATS (used by Market Intelligence + Leadership Rotation) ──

_RENAME_MAP_FULL = {
    "composite_score": "Composite",
    "RScomp":          "RS%",
    "RS_Rank":         "RS Rank",
    "pos_size_pct":    "Size%",
    "cat_trend":       "Trend",
    "cat_momentum":    "Momentum",
    "cat_structure":   "Structure",
    "cat_volume":      "Volume",
    "cat_quality":     "Quality",
    "TrendAge":        "Age(bars)",
    "TrendFresh":      "Fresh%",
    "FreshBase":       "Base🔥",
    "RR":              "R:R",
    "Legacy_Leadership":   "Leadership_Legacy",
    "Legacy_Conviction":   "Conviction_Legacy",
    "Legacy_EntryQuality": "EntryQuality_Legacy",
    "LTP":             "CMP",          # last traded price from scanner → display as CMP
    # Setup persistence display columns
    "SetupAge":        "Setup Age",
    "TradePlanStatus": "Plan Status",
    "EntryDriftPct":   "Drift%",
    # Promotion Engine — inline scanner indicators
    "Promo_StochUp":       "Stoch↑",
    "Promo_LLConfirmed":   "LL✓",
    "Promo_VWAPReversal":  "VWAP↺",
    "Promo_Institutional": "Inst✓",
    "PromoScore":          "Promo Score",
}

_RENAME_PRIMARY = {
    "CV1_SignalClass":   "Signal Class",
    "CV1_Leadership":   "Leadership",
    "CV1_Conviction":   "Conviction",
    "CV1_EntryQuality": "Entry Quality",
    "RR":               "R:R",
    "ConvictionGap":    "Conv Gap",
    "ConvictionProfile":"Conv Profile",
}

_DETAIL_EXTRA = [
    "Score", "RS%", "TrendPhase", "T1Path", "Buy Type", "Setup",
    "Streak", "Age(bars)", "Fresh%", "Base🔥",
    "Composite", "Trend", "Momentum", "Structure", "Volume", "Quality",
    "ADX", "EMA Slope", "CCI",
    "Category", "Stage", "Leadership_DE", "Conviction_DE", "EntryQuality_DE",
    "Conv Gap", "Conv Profile",
]

# Primary column order for HTML table (Scanner Refactor: CV1 + Promotion Engine)
_PRIMARY_ORDERED = [
    "Stock", "LTP", "%Chg", "Setup Age", "Plan Status", "Recommendation", "Primary Blocker",
    "Leadership", "Conviction", "Entry Quality",
    "Stoch↑", "LL✓", "VWAP↺", "Inst✓", "Promo Score",
    "Extension", "Entry", "SL", "T1", "R:R", "Drift%", "Size%",
]

# Tabs where "Primary Blocker" is meaningless — it explains why a stock is
# NOT (yet) Actionable, so it has nothing to say once a stock already is
# Elite / Execute / Actionable.
_NO_BLOCKER_TABS = {"ELITE", "EXECUTE", "ACTIONABLE"}

# Tabs where Promotion Engine's timing columns are meaningless — Promotion
# Engine only ever evaluates Actionable/Execute/Elite rows (see
# _promotion_signals_table docstring above); Developing/Watch/Skip never
# reach it, so these columns are always empty there.
_NO_PROMO_TABS = {"DEVELOPING", "WATCH", "SKIP"}
_PROMO_COLS    = ["Stoch↑", "LL✓", "VWAP↺", "Inst✓", "Promo Score"]



def _build_display_df(df: pd.DataFrame, detail: bool = False, sc_key: str | None = None) -> pd.DataFrame:
    out = df.rename(columns=_RENAME_MAP_FULL).copy()
    out = out.rename(columns=_RENAME_PRIMARY)
    # This table (unlike Active Setups) carries no live-refreshed quote —
    # "Entry" IS the scan-time price (see its own comment above: "the
    # clean DISPLAY price (unpadded signal close)"), so LTP falls back to
    # it the same way the Pre-Breakout tab's LTP already does.
    if "LTP" not in out.columns:
        if "CMP" in out.columns:
            out["LTP"] = out["CMP"]
        elif "Entry" in out.columns:
            out["LTP"] = out["Entry"]
    ordered = _PRIMARY_ORDERED
    if sc_key in _NO_BLOCKER_TABS:
        ordered = [c for c in ordered if c != "Primary Blocker"]
    if sc_key in _NO_PROMO_TABS:
        ordered = [c for c in ordered if c not in _PROMO_COLS]
    primary_cols = [c for c in ordered if c in out.columns]
    if detail:
        extra = [c for c in _DETAIL_EXTRA if c in out.columns]
        want_final = primary_cols + [c for c in extra if c not in primary_cols]
    else:
        want_final = primary_cols
    return out[[c for c in want_final if c in out.columns]]


# ── RICH HTML TABLE ────────────────────────────────────────────────

def _rr_color(v: float) -> str:
    if v >= 3.0: return "#f5c542"
    if v >= 2.0: return "#3fb950"
    if v >= 1.5: return "#d29922"
    return "#f85149"


def _compute_cmp_rr(row) -> float | None:
    """
    Compute R:R using CMP instead of Entry:
      R:R(CMP→T1) = (T1 - CMP) / (CMP - SL)
    Returns None if inputs are invalid.
    """
    try:
        cmp = float(row.get("CMP", 0))
        sl  = float(row.get("SL",  0))
        t1  = float(row.get("T1",  0))
        if cmp <= 0 or sl <= 0 or t1 <= 0:
            return None
        denom = cmp - sl
        if denom <= 0:
            return None
        return round((t1 - cmp) / denom, 2)
    except (TypeError, ValueError):
        return None


def _score_cell(val, invert: bool = False, tooltip_key: str | None = None) -> str:
    """Number + 36px spark bar, vertically stacked. Optional tooltip via data-attrs."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return '<td class="col-num">—</td>'
    threshold = _SCORE_THRESHOLDS.get(tooltip_key) if tooltip_key else None
    color = _score_color(v, invert, threshold=threshold)
    pct   = min(100, max(0, int(v)))
    tip   = ""
    if tooltip_key and tooltip_key in _COL_TOOLTIPS:
        title, body = _COL_TOOLTIPS[tooltip_key]
        full_body   = f"Score: {int(v)}/100\n\n{body}"
        tip         = _tip_attrs(title, full_body)
    return (
        f'<td>'
        f'<div class="score-cell" {tip}>'
        f'<span class="score-num" style="color:{color}">{int(v)}</span>'
        f'<div class="score-bar"><div class="score-fill" style="width:{pct}%;background:{color}"></div></div>'
        f'</div></td>'
    )


def _chg_cell(val) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return '<td class="col-num">—</td>'
    color  = "#3fb950" if v > 0 else ("#f85149" if v < 0 else "#8b949e")
    arrow  = "▲" if v > 0 else ("▼" if v < 0 else "")
    sign   = "+" if v > 0 else ""
    return f'<td class="col-num" style="color:{color};font-weight:600">{arrow} {sign}{v:.2f}%</td>'


def _rr_cell(val) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return '<td class="col-num">—</td>'
    color = _rr_color(v)
    weight = "font-weight:700" if v >= 3.0 else ""
    return f'<td class="col-num" style="color:{color};{weight}">{v:.1f}</td>'


def _promo_signal_cell(val) -> str:
    """Compact ✓/· indicator for a single Promotion Engine timing signal."""
    ok = bool(val) if not isinstance(val, str) else val.strip().lower() in ("true", "1", "yes")
    if ok:
        return '<td class="col-num" style="color:#3fb950;font-weight:700">✓</td>'
    return '<td class="col-num" style="color:#484f58">·</td>'


def _promo_score_cell(val) -> str:
    """0-100 Promotion Score — green ≥75 (Elite band), amber ≥50 (Execute band), grey below."""
    try:
        v = float(val)
    except (TypeError, ValueError):
        return '<td class="col-num" style="color:#484f58">—</td>'
    color = "#3fb950" if v >= 75 else ("#d29922" if v >= 50 else "#8b949e")
    return f'<td class="col-num" style="color:{color};font-weight:600">{int(v)}</td>'


def _size_cell(val) -> str:
    try:
        v = int(float(val))
    except (TypeError, ValueError):
        return '<td class="col-num">—</td>'
    pct = min(100, max(0, v))
    return (
        f'<td>'
        f'<div class="size-chip">'
        f'<span style="color:var(--blue);font-weight:600">{v}%</span>'
        f'<div class="size-bar"><div class="size-fill" style="width:{pct}%"></div></div>'
        f'</div></td>'
    )


def _num_cell(val, fmt="{:.2f}", color=None) -> str:
    try:
        v = float(val)
        txt = fmt.format(v)
    except (TypeError, ValueError):
        return '<td class="col-num">—</td>'
    style = f'style="color:{color}"' if color else ""
    return f'<td class="col-num" {style}>{txt}</td>'


def _ext_cell(val) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return '<td class="col-num">—</td>'
    color = _score_color(v, invert=True)
    return f'<td class="col-num" style="color:{color};font-weight:{"600" if v >= 35 else "400"}">{int(v)}</td>'


def _cmp_cell(val) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return '<td class="col-num" style="color:var(--muted)">—</td>'
    return (
        f'<td class="col-num" style="color:var(--text);font-weight:600;'
        f'font-variant-numeric:tabular-nums">₹{v:,.2f}</td>'
    )


def _sc_table_badge(signal_class: str, tooltip_key: str = "Signal Class") -> str:
    color, label = _SC_STYLE.get(str(signal_class).strip(), ("#484f58", str(signal_class)))
    title, body  = _COL_TOOLTIPS.get(tooltip_key, (tooltip_key, ""))
    return (
        f'<td><span class="tbl-badge" {_tip_attrs(title, body)} '
        f'style="color:{color};background:{color}1a;border:1px solid {color}50">'
        f'{label}</span></td>'
    )


# [2026-08-14, explicit user direction] Display-only qualifier for the SMC
# structural gate. WAIT_FOR_RETEST / CONFLICT / STRUCTURAL_INVALIDATION all
# correctly collapse to the SKIP tier through the existing, untouched
# classify_tier_v3() ladder — that ladder has no "WAIT" tier and this does
# not add one. This qualifier changes NOTHING about the Recommendation
# value; it only annotates *why* a SKIP happened, using the
# eq_structural_state / CV1_StructuralState field the entry-quality gate
# already computes (see utils/conviction_score_v1.py
# classify_structural_state()). VALID_ENTRY_ZONE gets no qualifier — it
# never restricts the Recommendation, so there is nothing to explain.
_STRUCTURAL_STATE_QUALIFIER = {
    "WAIT_FOR_RETEST":         ("#f0883e", "⏳ Wait for Retest"),
    "CONFLICT":                ("#8b949e", "◐ Conflict"),
    "STRUCTURAL_INVALIDATION": ("#f85149", "✕ Invalidated"),
    "EXTENDED_CHASING":        ("#eab308", "⤴ Extended"),     # legacy rows
    "ZONE_FAILED":             ("#eab308", "✕ Zone Failed"),  # price closed through the whole FVG
}


def _recommendation_cell(rec: str, structural_state: str | None = None) -> str:
    """
    Recommendation badge (unchanged _sc_table_badge output) plus an
    optional SMC structural-state qualifier chip, shown ONLY when the
    Recommendation is SKIP and a restrictive structural state produced
    it — surfaces the distinction between "wait for retest", "conflicting
    evidence", and "structurally invalidated" without altering the
    Recommendation value itself or touching classify_tier_v3()/
    promotion_engine.py.
    """
    cell = _sc_table_badge(rec, tooltip_key="Recommendation")
    qual = _STRUCTURAL_STATE_QUALIFIER.get(str(structural_state or "").strip())
    if qual and str(rec).strip().upper() == "SKIP":
        color, label = qual
        qual_html = (
            f'<span style="margin-left:4px;font-size:9px;color:{color};'
            f'background:{color}14;border:1px solid {color}30;border-radius:3px;'
            f'padding:1px 4px;white-space:nowrap" '
            f'title="SMC structural gate capped Entry Quality">{label}</span>'
        )
        cell = cell.replace("</td>", qual_html + "</td>")
    return cell


def _freshness_badge(setup_age_str: str) -> str:
    """Render a colour-coded freshness badge from the SetupAge string."""
    s = str(setup_age_str or "").strip()
    if not s or s in ("—", "nan", "None", ""):
        # Show a muted chip instead of blank — makes it obvious the column exists
        return '<span style="color:var(--muted);font-size:9px;background:rgba(139,148,158,0.08);border:1px solid rgba(139,148,158,0.18);border-radius:4px;padding:1px 6px" title="No active plan — requires Supabase">No plan</span>'
    if "🔴" in s or "Expired" in s or "Invalidated" in s:
        css = "freshness-expired"
    elif "T1 Hit" in s:
        css = "freshness-mature"      # target reached — treat like "mature/won"
    elif "⚪" in s or "Closed" in s:
        css = "freshness-mature"
    elif "Active" in s or "Fresh" in s:
        css = "freshness-fresh"
    elif "Mature" in s or "Late" in s:
        css = "freshness-mature"
    elif "Aging" in s:
        css = "freshness-late"
    elif "✗" in s:
        css = "freshness-expired"
    else:
        css = "freshness-mature"
    return f'<span class="freshness-badge {css}">{s}</span>'


def _trade_status_badge(status_str: str) -> str:
    """
    Render trade plan status as a small coloured badge.

    Matches the exact label prefixes setup_persistence._trade_plan_label()
    emits for each lifecycle state (WAITING/ACTIVE/T1_HIT/CLOSED/EXPIRED/
    NO_PLAN), then falls back to legacy fuzzy text matching so badges
    rendered from an older cached scan (pre-lifecycle-separation) don't
    break.
    """
    s = str(status_str or "").strip()
    if not s or s in ("—", "nan", "None", "") or "No plan" in s or "Forming" in s:
        return '<span style="color:var(--muted);font-size:9px;background:rgba(139,148,158,0.08);border:1px solid rgba(139,148,158,0.18);border-radius:4px;padding:1px 6px" title="No plan minted yet">No plan</span>'

    # ── New vocabulary (exact prefixes we control) ────────────────
    if s.startswith("⚪ Closed") or s.startswith("Closed"):
        css, label = "ts-invalidated", "Closed"
    elif s.startswith("🔴 Expired") or s.startswith("Expired"):
        css, label = "ts-expired", "Expired"
    elif s.startswith("🎯 T1 Hit") or s.startswith("T1 Hit"):
        css, label = "ts-t1", "T1 Hit"
    elif s.startswith("✅ Active") or s.startswith("Active"):
        css, label = "ts-triggered", "Active"
    elif s.startswith("⏳ Waiting") or s.startswith("Waiting"):
        css, label = "ts-waiting", "Waiting"
    # ── Legacy fuzzy fallback (pre-v9 cached labels) ───────────────
    elif "Invalidated" in s or "invalidated" in s:
        css, label = "ts-invalidated", "Closed"
    elif "T2" in s:
        css, label = "ts-t1", "T1 Hit"
    elif "triggered" in s.lower():
        css, label = "ts-triggered", "Active"
    elif "Late" in s or "Aging" in s:
        css, label = "ts-t1", "Active · Late"
    else:
        css, label = "ts-waiting", s[:20]
    return f'<span class="trade-status-badge {css}">{label}</span>'


def _drift_cell(drift_pct) -> str:
    """Render entry drift % with +/- colour."""
    try:
        v = float(drift_pct)
    except (TypeError, ValueError):
        return '<td class="col-num" style="color:var(--muted)">—</td>'
    color  = "#3fb950" if v < 0 else ("#f85149" if v > 2 else "#d29922")
    sign   = "+" if v > 0 else ""
    return f'<td class="col-num" style="color:{color};font-weight:600">{sign}{v:.1f}%</td>'


def _locked_plan_panel(row) -> str:
    """Render the locked trade plan grid (Entry / SL / T1 / T2 / T3)."""
    def _lv(key, label, color):
        val = row.get(key, 0)
        try:
            v = float(val)
            txt = f"₹{v:,.0f}" if v > 0 else "—"
        except (TypeError, ValueError):
            txt = "—"
        return (
            f'<div class="locked-level">'
            f'<div class="ll-label">{label}</div>'
            f'<div class="ll-value" style="color:{color}">{txt}</div>'
            f'</div>'
        )

    plan_status = str(row.get("PlanStatus", "")).upper()
    is_open     = plan_status in ("WAITING", "ACTIVE", "T1_HIT")
    lock_icon   = "🔒" if is_open else "🔓"
    status_note = f'<span style="font-size:10px;color:var(--muted)"> · plan {plan_status.lower().replace("_"," ") if plan_status and plan_status != "NO_PLAN" else "not yet minted"}</span>'

    return (
        f'<div style="margin:10px 0 0;">'
        f'<div style="font-size:9px;font-weight:700;color:var(--muted);letter-spacing:0.1em;'
        f'text-transform:uppercase;margin-bottom:6px">{lock_icon} Locked Trade Plan{status_note}</div>'
        f'<div class="locked-plan-grid">'
        + _lv("EntryLocked", "Entry",  "#58a6ff")
        + _lv("SLLocked",    "SL",     "#f85149")
        + _lv("T1Locked",    "T1",     "#3fb950")
        + _lv("T2Locked",    "T2",     "#f5c542")
        + _lv("T3Locked",    "T3",     "#a371f7")
        + f'</div>'
        f'</div>'
    )


def _lifecycle_timeline_panel(history_df=None, plan_row=None) -> str:
    """
    Render Created → Active → T1 Hit → Closed/Expired timeline.

    Uses the explicit ActivatedAt / T1HitAt / ClosedAt timestamps and the
    PlanStatus field that enrich_scanner_row() attaches — no more fuzzy
    text-parsing of the human-readable status label.
    """
    nodes = [
        ("Created",  "🌱", "#58a6ff"),
        ("Active",   "⚡", "#3fb950"),
        ("T1 Hit",   "🎯", "#a371f7"),
        ("Closed",   "🏁", "#f5c542"),
    ]

    if plan_row is None:
        plan_row = {}
    status = str(plan_row.get("PlanStatus", "")).upper()

    fa  = plan_row.get("FirstActionable", "") or plan_row.get("first_actionable_date", "")
    act = plan_row.get("ActivatedAt", "")     or plan_row.get("activated_at", "")
    t1  = plan_row.get("T1HitAt", "")          or plan_row.get("t1_hit_at", "")
    cl  = plan_row.get("ClosedAt", "")          or plan_row.get("closed_at", "")
    # EXPIRED has no closed_at-style timestamp distinct from the generic
    # one — same field is reused, just labelled with the right node.
    is_expired = status == "EXPIRED"

    timestamps = {}
    if fa:  timestamps["Created"] = str(fa)[:10]
    if act: timestamps["Active"]  = str(act)[:10]
    if t1:  timestamps["T1 Hit"]  = str(t1)[:10]
    if cl:  timestamps["Closed"]  = str(cl)[:10]

    done_set = set()
    if status not in ("", "NO_PLAN"):
        done_set.add("Created")
    if status in ("ACTIVE", "T1_HIT", "CLOSED"):
        done_set.add("Active")
    if status in ("T1_HIT", "CLOSED") and t1:
        done_set.add("T1 Hit")
    if status == "CLOSED":
        done_set.add("Closed")

    final_label  = "Expired" if is_expired else "Closed"
    final_icon   = "⏳" if is_expired else "🏁"
    final_color  = "#8b949e" if is_expired else "#f5c542"
    if is_expired:
        done_set.add("Closed")  # the final node, whatever it's labelled
        timestamps["Closed"] = str(cl)[:10] if cl else timestamps.get("Closed", "")

    html = (
        '<div class="lifecycle-panel">'
        '<div class="lifecycle-title">Trade Lifecycle</div>'
        '<div class="lc-timeline">'
    )
    for i, (name, icon, color) in enumerate(nodes):
        disp_name  = final_label if name == "Closed" else name
        disp_icon  = final_icon  if name == "Closed" else icon
        disp_color = final_color if name == "Closed" else color
        done_cls   = "done" if name in done_set else "pending"
        bg_color   = disp_color if name in done_set else "transparent"
        ts_label   = timestamps.get(name, "")
        html += (
            f'<div class="lc-node {done_cls}">'
            f'<div class="lc-node-circle" style="background:{bg_color};border-color:{disp_color};'
            f'color:{"#0d1117" if name in done_set else disp_color}">{disp_icon}</div>'
            f'<div class="lc-node-label" style="color:{disp_color}">{disp_name}</div>'
            f'<div class="lc-node-date">{ts_label}</div>'
            f'</div>'
        )
        if i < len(nodes) - 1:
            connector_color = color if name in done_set else "rgba(255,255,255,0.08)"
            html += f'<div class="lc-connector" style="background:{connector_color}"></div>'

    html += '</div></div>'
    return html


def _render_html_table(df: pd.DataFrame) -> str:
    if df.empty:
        return '<div style="padding:2rem;text-align:center;color:#8b949e;font-size:0.8rem;">No data</div>'

    cols = list(df.columns)

    # ── Re-compute R:R using CMP ────────────────────────────────
    # We do this row-by-row in the cell renderer, so we keep CMP, SL, T1 accessible.
    # We'll pass the full row and compute inline.

    # ── Header ──────────────────────────────────────────────────
    header_cells = '<th class="col-stock">Stock</th>'
    for c in cols:
        if c == "Stock":
            continue
        if c == "R:R":
            rr_title = "Risk:Reward (CMP → T1)"
            rr_body  = "Calculated as:\n(T1 − CMP) / (CMP − SL)\n\nUses live CMP, not Entry price.\nGold ≥3.0 · Green ≥2.0 · Amber ≥1.5 · Red <1.5"
            header_cells += f'<th><span class="tip-underline" {_tip_attrs(rr_title, rr_body)}>R:R</span></th>'
        else:
            header_cells += _th_tooltip(c, c)

    rows_html = ""
    for rank, (_, row) in enumerate(df.iterrows(), 1):
        cells = f'<td class="col-rank">{rank}</td>'
        stock_sym = row.get("Stock", "—")
        cells += (
            f'<td class="col-stock">{_tv_link(str(stock_sym), row=row) if stock_sym != "—" else "—"}</td>'
        )

        for c in cols:
            if c == "Stock":
                continue
            val = row.get(c, None)

            if c == "Category":
                # Render as a coloured badge using _CAT_STYLE
                color, label = _CAT_STYLE.get(str(val) if val else "", ("#484f58", str(val) if val else "—"))
                cells += (
                    f'<td><span style="background:rgba(0,0,0,0.3);border:1px solid {color}33;'
                    f'border-radius:4px;padding:2px 7px;font-size:10px;font-weight:600;'
                    f'color:{color};white-space:nowrap">{label}</span></td>'
                )
            elif c == "Primary Blocker":
                blocker_val = str(val) if val else "—"
                b_color = "#f85149" if blocker_val not in ("", "—", "None") else "#8b949e"
                cells += (
                    f'<td style="font-size:11px;color:{b_color};white-space:nowrap;'
                    f'max-width:160px;overflow:hidden;text-overflow:ellipsis" '
                    f'title="{blocker_val}">{blocker_val}</td>'
                )
            elif c == "Signal Class":
                cells += _sc_table_badge(str(val) if val is not None else "")
            elif c == "Recommendation":
                cells += _recommendation_cell(
                    str(val).upper() if val is not None else "",
                    row.get("CV1_StructuralState"),
                )
            elif c in ("Stoch↑", "LL✓", "VWAP↺", "Inst✓"):
                rec = str(row.get("Recommendation", "")).strip().lower()
                cells += _promo_signal_cell(val) if rec in ("actionable", "execute", "elite") else '<td class="col-num" style="color:var(--muted)">—</td>'
            elif c == "Promo Score":
                rec = str(row.get("Recommendation", "")).strip().lower()
                cells += _promo_score_cell(val) if rec in ("actionable", "execute", "elite") else '<td class="col-num" style="color:var(--muted)">—</td>'
            elif c == "Setup Age":
                cells += f'<td>{_freshness_badge(val)}</td>'
            elif c == "Plan Status":
                cells += f'<td>{_trade_status_badge(val)}</td>'
            elif c == "Drift%":
                cells += _drift_cell(val)
            elif c == "Leadership":
                cells += _score_cell(val, invert=False, tooltip_key="Leadership")
            elif c == "Conviction":
                cells += _score_cell(val, invert=False, tooltip_key="Conviction")
            elif c == "Entry Quality":
                cells += _score_cell(val, invert=False, tooltip_key="Entry Quality")
            elif c == "Extension":
                cells += _ext_cell(val)
            elif c == "CMP":
                cells += _cmp_cell(val)
            elif c == "%Chg":
                cells += _chg_cell(val)
            elif c == "R:R":
                # Recompute using CMP
                cmp_rr = _compute_cmp_rr(row)
                cells += _rr_cell(cmp_rr if cmp_rr is not None else val)
            elif c == "Size%":
                cells += _size_cell(val)
            elif c in ("Entry", "SL", "T1", "T2", "LTP"):
                cells += _num_cell(val, "{:.2f}")
            elif c in ("Score", "Composite", "RS%"):
                cells += _score_cell(val)
            elif c == "Conv Gap":
                # Colour-code the gap: orange positive (Runner), grey neutral, blue negative
                try:
                    g = int(val)
                    if g >= 25:
                        color = "#f0883e"
                    elif g <= -25:
                        color = "#58a6ff"
                    else:
                        color = "#8b949e"
                    sign = "+" if g > 0 else ""
                    cells += f'<td class="col-num" style="color:{color};font-weight:600">{sign}{g}</td>'
                except (TypeError, ValueError):
                    cells += f'<td>—</td>'
            elif c == "Conv Profile":
                cells += f'<td>{_profile_badge(str(val)) if val else "—"}</td>'
            else:
                try:
                    v = float(val)
                    cells += f'<td class="col-num">{v:.1f}</td>'
                except (TypeError, ValueError):
                    cells += f'<td>{val if val is not None else "—"}</td>'

        rows_html += f"<tr>{cells}</tr>\n"

    return f"""
{_TOOLTIP_JS}
<div class="rt-wrap">
<table class="rt">
  <thead><tr>
    <th style="width:28px;text-align:right">#</th>
    {header_cells}
  </tr></thead>
  <tbody>
    {rows_html}
  </tbody>
</table>
</div>
"""


# ── DETAIL BREAKDOWN PANEL ────────────────────────────────────────


# ── (Score/Decision-Engine breakdown panels removed — Scanner Refactor.
#    CV1 sub-factor detail lives in _perstock_breakdown_table(), always
#    visible; Promotion Engine reasons live in _promotion_signals_table().)



# ── VALIDATION ROW ────────────────────────────────────────────────

def _validation_row_html(stock: str, sc: str, category: str) -> str:
    return (
        f'<div class="val-strip">'
        f'<div style="font-size:11px;font-weight:700;color:var(--text);width:80px;'
        f'font-family:\'JetBrains Mono\',monospace">{stock}</div>'
        f'<div class="val-label">CV1</div>'
        f'{_sc_badge(sc)}'
        f'<div class="val-label" style="margin-left:10px;">Legacy</div>'
        f'{_cat_badge(category)}'
        f'</div>'
    )



# ── FIB PULLBACK TAB RENDERER ──────────────────────────────────────────────────

_FIB_PB_BOOST_META = {
    "fib_grade_excellent": ("#22c55e", "★GZ"),
    "fib_grade_good":      ("#84cc16", "◎GZ"),
    "vcp":                 ("#38bdf8", "VCP"),
    "nr7":                 ("#a78bfa", "NR7"),
    "harmonic_bull":       ("#f59e0b", "🦋"),
    "squeeze_on":          ("#38bdf8", "SQZ"),
    "squeeze_release":     ("#f97316", "🚀REL"),
    "vol_surge":           ("#eab308", "VOL"),
}

def _ap_status_badge(status: str) -> str:
    """Status badge for the Active Plans tab — driven directly by the raw
    PlanStatus value (WAITING/ACTIVE/T1_HIT/CLOSED/EXPIRED), not fuzzy text."""
    s = str(status or "").upper()
    m = {
        "WAITING": ("ts-waiting",     "⏳ Waiting"),
        "ACTIVE":  ("ts-triggered",   "✅ Active"),
        "T1_HIT":  ("ts-t1",          "🎯 T1 Hit"),
        "CLOSED":  ("ts-invalidated", "⚪ Closed"),
        "EXPIRED": ("ts-expired",     "🔴 Expired"),
    }
    css, label = m.get(s, ("ts-waiting", s or "—"))
    return f'<span class="trade-status-badge {css}">{label}</span>'


def _ap_rec_badge(rec: str, empty_label: str = "Not in today's scan") -> str:
    """Recommendation badge — reuses the same colour scheme as the main
    scanner table (_CAT_STYLE) so Original vs Current reads consistently.

    `empty_label` is the text shown when `rec` is blank. Callers MUST pass
    the label that's actually true for their column — see
    `_ap_orig_rec_badge()` below for why "Not in today's scan" is wrong
    for the Original Recommendation column specifically.
    """
    rec = str(rec or "").strip()
    if not rec or rec in ("—", "nan", "None"):
        return f'<span style="color:var(--muted);font-size:10px">{empty_label}</span>'
    color, label = _CAT_STYLE.get(rec, ("#8b949e", rec))
    return (
        f'<span style="background:rgba(0,0,0,0.3);border:1px solid {color}33;'
        f'border-radius:4px;padding:2px 7px;font-size:10px;font-weight:600;'
        f'color:{color};white-space:nowrap">{label}</span>'
    )


def _mom_snapshot_badge(pct_chg: float, vol_ratio: float) -> str:
    """Render a %chg / vol-ratio momentum snapshot as a small badge —
    used for both Original and Current Momentum on MOM rows. Colour
    reflects direction (green/red on %chg), not a CV4 category, since
    there is no CV4 category to reflect here."""
    color = "#3fb950" if pct_chg > 0 else ("#f85149" if pct_chg < 0 else "#8b949e")
    sign  = "+" if pct_chg > 0 else ""
    return (
        f'<span style="background:rgba(0,0,0,0.3);border:1px solid {color}33;'
        f'border-radius:4px;padding:2px 7px;font-size:10px;font-weight:600;'
        f'color:{color};white-space:nowrap">{sign}{pct_chg:.1f}% · {vol_ratio:.1f}x vol</span>'
    )


def _ap_orig_rec_badge(rec: str, source: str = "", pct_chg: float = 0.0, vol_ratio: float = 0.0) -> str:
    """Original Recommendation/Momentum badge — NOT the same fallback as
    _ap_rec_badge()'s default. "Not in today's scan" describes the
    *Current* Recommendation column's meaning (symbol has since fallen
    out of the live scan universe) and is factually wrong here: the
    Original Recommendation is a locked field, frozen forever at mint
    time, that never depends on "today's scan" at all.

    [2026-09-08, SG request] For MOM (Momentum) rows, this now renders
    the actual Original Momentum snapshot (today's %chg / vol_ratio AT
    MINT, captured by _create_plan() into locked_pct_chg/
    locked_vol_ratio) instead of a placeholder string — a real,
    source-native "original thesis" reading rather than a blank CV4
    field with an explanatory label bolted on. Pre-migration MOM plans
    that never had a chance to capture that snapshot (both fields still
    0.0 — genuine 0/0 is not reachable for a qualified MOM candidate,
    see momentum_engine's MOMENTUM_MIN_PCT_CHG/MIN_VOL_RATIO gates) fall
    back to the old "No CV4 rec (Momentum entry)" text rather than
    showing a misleading 0.0%/0.0x.
    """
    if str(source or "").upper().strip() == "MOM":
        if pct_chg or vol_ratio:
            return _mom_snapshot_badge(pct_chg, vol_ratio)
        return _ap_rec_badge(rec, empty_label="No CV4 rec (Momentum entry)")
    return _ap_rec_badge(rec, empty_label="No recommendation locked")


def _ap_current_rec_badge(rec: str, source: str = "", pct_chg: float = 0.0, vol_ratio: float = 0.0) -> str:
    """Current Recommendation/Momentum badge — source-aware, unlike a
    plain `_ap_rec_badge(rec)` call.

    For MOM (Momentum) plans, `rec` would otherwise be today's live CV4
    Watch/Skip/etc. read for the symbol — but CV4's Leadership/
    Extension logic structurally excludes stocks that already moved
    today (see `_render_momentum_tab()`'s docstring), so a CV4 category
    on a momentum row isn't a real "current opinion" of the trade; CV4
    was never asked about it in the first place.

    [2026-09-08, SG request] So instead of a CV4 category, or a
    duplicate "No CV4 rec" placeholder that told you nothing had
    changed, MOM rows now show the actual Current Momentum read —
    today's live %chg/vol_ratio for the symbol if it's still in today's
    scan universe, letting Original vs Current Momentum genuinely be
    compared (has the move faded / is volume still confirming?) the
    same way Original vs Current Recommendation does for LS/PB. If the
    symbol has fallen out of today's scan universe entirely, falls back
    to the same "Not in today's scan" text LS/PB rows use.

    LS/PB rows are unaffected and keep the live CV4 Watch/Skip read.
    """
    if str(source or "").upper().strip() == "MOM":
        if pct_chg or vol_ratio:
            return _mom_snapshot_badge(pct_chg, vol_ratio)
        return _ap_rec_badge("", empty_label="Not in today's scan")
    return _ap_rec_badge(rec)


@st.cache_data(ttl=300, show_spinner=False)
def _plan_fallback_quote(symbol: str) -> dict:
    """Last-known price and day change for an open plan whose symbol is MISSING
    from the current scan (the live scanner saves progressively, and a symbol
    can also fail scoring). Without this the row showed no price, "nan%" PnL
    and no %Chg badge. Uses the same cached daily history the scanner uses to
    advance the plan. Returns {} when nothing usable, else
    {"cmp": float, "pct_chg": float | None}. pct_chg is None when the last bar
    is not today's while the market is open (stale — same rule as everywhere,
    utils.pct_change)."""
    try:
        from utils.market_data import fetch_ohlcv
        from utils.pct_change import is_stale_bar, to_finite
        df = fetch_ohlcv(symbol, period="1y", interval="1d")
        if df is None or df.empty:
            return {}
        last = to_finite(df["close"].iloc[-1])
        if last is None or last <= 0:
            return {}
        pct = None
        if len(df) >= 2 and not is_stale_bar(df.index[-1]):
            prev = to_finite(df["close"].iloc[-2])
            if prev and prev > 0:
                pct = round((last - prev) / prev * 100.0, 2)
        return {"cmp": last, "pct_chg": pct}
    except Exception:
        return {}


def _resolve_plan_quote(live: dict, sym: str):
    """(cmp, day %Chg) for an open-plan row: the scan row when it has a usable
    price, else the last-known quote — one rule for every plan table."""
    from utils.pct_change import to_finite
    cmp_px = to_finite(live.get("cmp")) or 0.0 if live else 0.0
    pct = live.get("pct_chg") if live else None
    if cmp_px <= 0:
        fb = _plan_fallback_quote(sym)
        cmp_px = fb.get("cmp") or 0.0
        if pct is None:
            pct = fb.get("pct_chg")
    return cmp_px, pct


def _exit_cfg_for_plans():
    """Same exit config the Portfolio page uses (its session copy if the user
    has tuned it there, else the engine default) so both pages agree."""
    from utils.exit_intelligence_engine import ExitIntelligenceConfig
    return st.session_state.get("portfolio_exit_cfg") or ExitIntelligenceConfig()


@st.cache_data(ttl=300, show_spinner=False)
def _plan_exit_status(symbol: str, entry_price: float, initial_stop: float,
                      entry_date: str, cfg_sig: str, category: str = "",
                      lm_score: float = -1.0, t1_price: float = 0.0,
                      t1_hit: bool = False, _cfg=None, prior_rec: str = "") -> dict:
    """Exit / ADD read for one open setup (cached 5 min per symbol/entry/stop/
    config/category/score/T1). cfg_sig keys the cache on the config; _cfg is the
    object itself (underscore = not hashed); lm_score < 0 means "not in today's
    scan". See utils.plan_exit_status."""
    from utils.market_data import fetch_ohlcv
    from utils.plan_exit_status import evaluate_exit
    try:
        df = fetch_ohlcv(symbol, period="1y", interval="1d")
    except Exception:
        df = None
    return evaluate_exit(
        symbol, entry_price, initial_stop, entry_date or None, df, _cfg,
        category=category or None, lm_score=(lm_score if lm_score >= 0 else None),
        t1_price=t1_price or None, t1_hit=t1_hit,
        prior_recommendation=prior_rec or None,
    )


def _resolve_plan_exit(plan, live: dict | None = None) -> dict:
    """Exit / ADD read for a plan; {} when it holds no position yet (WAITING
    etc.). `live` is today's scan row for the symbol (its norm_score gates ADD
    exactly as the Portfolio page's live scan score does); absent -> no gate."""
    from utils.plan_exit_status import is_open_status, plan_entry_date
    from utils.pct_change import to_finite
    if not is_open_status(plan.status):
        return {}
    cfg = _exit_cfg_for_plans()
    score = to_finite((live or {}).get("norm_score"))
    status = str(getattr(plan.status, "value", plan.status) or "").upper()
    # [2026-11-18 exit-criteria review] Remember the last engine tier shown for this position
    # (this browser session) and feed it back so the engine's hysteresis dead zone applies --
    # in a simulated healthy uptrend the pill flipped on 14.8% of days without it, 7.7% with it.
    # Safety-override EXITs (stop / structure break) are never stored as the prior.
    prior_store = st.session_state.setdefault("plan_exit_prior", {})
    pkey = f"{plan.symbol}|{float(plan.entry_locked or 0):.4f}|{float(plan.sl_locked or 0):.4f}"
    info = _plan_exit_status(
        str(plan.symbol), float(plan.entry_locked or 0), float(plan.sl_locked or 0),
        plan_entry_date(plan.activated_at, plan.created_at, plan.first_actionable_date) or "",
        repr(cfg),
        category=str(plan.locked_recommendation or plan.locked_category or ""),
        lm_score=round(score) if score is not None else -1.0,
        t1_price=float(plan.t1_locked or 0), t1_hit=(status == "T1_HIT"),
        _cfg=cfg, prior_rec=prior_store.get(pkey, ""),
    )
    rec = (info or {}).get("recommendation")
    if rec and not info.get("overridden"):
        prior_store[pkey] = rec
    return info


def _ap_pnl_cell(pnl_pct: float) -> str:
    # A DataFrame turns None into NaN in a float column, and `nan is None` is
    # False — NaN used to fall through and render as "nan%" (PVRINOX/GLAND/
    # PETRONET, 2026-10-14). to_finite maps None/NaN/inf/garbage to None.
    from utils.pct_change import to_finite
    pnl_pct = to_finite(pnl_pct)
    if pnl_pct is None:
        return '<td class="col-num" style="color:var(--muted)">—</td>'
    color = "#3fb950" if pnl_pct > 0 else ("#f85149" if pnl_pct < 0 else "#8b949e")
    sign  = "+" if pnl_pct > 0 else ""
    return f'<td class="col-num" style="color:{color};font-weight:700">{sign}{pnl_pct:.1f}%</td>'




def _render_active_plans_tab(df_aug: pd.DataFrame, preloaded_plans: dict | None = None,
                             settings: dict | None = None) -> None:
    """
    📋 Active Plans — the operational trading dashboard.

    Shows every ENTERED SetupPlan (Active / T1 Hit) regardless of
    what the scanner currently recommends for that stock today. This is
    the entire point of separating Trade Lifecycle from Scanner
    Recommendation: a stock can fall to SKIP in today's scan and this
    plan will still sit here, untouched, until price hits SL/target or
    a trader manually closes it.

    WAITING (pre-entry, not yet triggered) plans are deliberately
    excluded from this tab — "Active Setups" means a trade is actually
    open, not merely minted and pending entry. This only changes what
    this tab displays: load_open_setup_plans()/is_open()/open_states()
    (used by scanner_engine.py for duplicate-plan prevention and entry-
    trigger monitoring) are untouched and still treat WAITING as open —
    those plans are still being tracked and watched for entry, just not
    surfaced here. Mirrors the same TRACKED/MONITORING vs ACTIVE split
    utils.dore_options_persistence._lifecycle_group() already applies to
    the DORE Options Active Plans tab below.

    "Original Recommendation" is the locked thesis from the day the plan
    was minted. "Current Recommendation" is today's live scanner read for
    that symbol (if it's still in today's scan universe) — shown purely
    so a drifting recommendation can be cross-referenced against trade
    outcomes; it is never used to alter the plan itself.

    Both columns are source-aware for MOM (Momentum) rows: CV4 never
    evaluates momentum theses (see utils.momentum_engine), so instead of
    a CV4 category these columns show a real Original vs Current
    Momentum snapshot (%chg / vol_ratio at mint vs today) — see
    `_ap_orig_rec_badge()` / `_ap_current_rec_badge()`. Plans minted
    before this snapshot existed fall back to "No CV4 rec (Momentum
    entry)". LS/PB rows are unaffected either way.
    """
    try:
        from utils.supabase_client import load_open_setup_plans, close_setup_plan_manually, _is_available
    except Exception:
        st.warning("Setup persistence isn't available right now.")
        return

    if not _is_available():
        st.info("Supabase isn't configured, so Active Plans can't be loaded. Trade lifecycle persistence requires Supabase.")
        return

    from utils.setup_persistence import compute_pnl_pct

    open_plans = preloaded_plans if preloaded_plans is not None else load_open_setup_plans()
    # Active Setups = entered only (ACTIVE/T1_HIT) — WAITING plans are
    # pre-entry and excluded here (see docstring above).
    open_plans = {sym: plan for sym, plan in open_plans.items()
                  if str(getattr(plan, "status", "")).upper() in ("ACTIVE", "T1_HIT")}
    if not open_plans:
        st.info("No active (entered) trade plans right now. A plan is minted automatically the first time a stock reaches Actionable, Execute, or Elite (source LS) — or the first time a Pre-Breakout squeeze releases (source PB) — and moves to Active once price triggers entry.")
        return

    # Look up today's live price + current recommendation for symbols
    # still in today's scan universe. Symbols that have fallen out of the
    # scan entirely (e.g. delisted from the active universe) simply show
    # "Not in today's scan" — their locked levels and status are
    # unaffected either way.
    live_lookup = {}
    if df_aug is not None and not df_aug.empty and "Stock" in df_aug.columns:
        for _, r in df_aug.iterrows():
            sym = str(r.get("Stock", "")).upper().strip()
            live_lookup[sym] = {
                "cmp":         float(r.get("Entry", 0) or 0),
                "current_rec": str(r.get("Recommendation", r.get("Category", ""))),
                "priority":    trade_priority(r, settings),
                # [2026-10-05, SG request] scoring_core norm_score (0-100),
                # surfaced by scanner_engine as the "Score" column.
                "norm_score":  float(r.get("Score", 0) or 0),
                "pct_chg":     _fresh_pct_chg(r),
                "vol_ratio":   float(r.get("VolRatio", 0) or 0),
            }

    # [2026-10-05, SG request] PB and MOM are removed from the scanner
    # output — see utils.setup_persistence.ENABLE_PB_SOURCE/ENABLE_MOM_SOURCE.
    # Already-open PB/MOM plans keep advancing in the background (so their
    # outcomes are still recorded) but are not shown here.
    from utils.setup_persistence import ENABLE_PB_SOURCE, ENABLE_MOM_SOURCE
    _hidden_sources = set()
    if not ENABLE_PB_SOURCE:
        _hidden_sources.add("PB")
    if not ENABLE_MOM_SOURCE:
        _hidden_sources.add("MOM")
    open_plans = {sym: plan for sym, plan in open_plans.items()
                  if (getattr(plan, "source", "LS") or "LS").upper().strip() not in _hidden_sources}
    if not open_plans:
        st.info("No active (entered) trade plans right now. A plan is minted automatically the first time a stock reaches Actionable, Execute, or Elite (source LS) and moves to Active once price triggers entry.")
        return

    rows = []
    for sym, plan in open_plans.items():
        live   = live_lookup.get(sym, {})
        cmp_px, cur_pct = _resolve_plan_quote(live, sym)
        _exit = _resolve_plan_exit(plan, live)
        _score, _why = live.get("priority") or trade_priority(None)
        rows.append({
            "setup_id":     plan.setup_id,
            "Symbol":       sym,
            "Status":       plan.status.upper(),
            "Source":       getattr(plan, "source", "LS") or "LS",
            "ContribSources": getattr(plan, "contributing_sources", "") or "",
            "ConflictFlag":   bool(getattr(plan, "conflict_flag", False)),
            "ConflictReason": getattr(plan, "conflict_reason", "") or "",
            "Entry":        plan.entry_locked,
            "SourceEntries": getattr(plan, "source_entries", "") or "",
            "SL":           plan.sl_locked,
            "T1":           plan.t1_locked,
            "CurrentPrice": cmp_px,
            # None (not 0.0) when not eligible: a fake 0.0 reads as a real score.
            "Priority":     _score,
            "PriorityWhy":  _why,
            "PnLPct":       compute_pnl_pct(plan.entry_locked, cmp_px) if cmp_px > 0 else None,
            "DaysActive":   _compute_days_active_safe(plan.first_actionable_date),
            "CurrentRec":   live.get("current_rec", ""),
            "CurPctChg":    cur_pct,
            "ExitInfo":     _exit,
            "ExitRank":     ACTION_RANK.get(_exit.get("action"), RANK_UNKNOWN),
            "CurVolRatio":  live.get("vol_ratio", 0.0),
            "EntryTime":    _ap_entry_time(getattr(plan, "activated_at", ""), getattr(plan, "created_at", "")),
        })

    rows_df = pd.DataFrame(rows)

    # ── Summary stat row — WAITING dropped (this tab no longer shows
    # pre-entry plans, so it would always read 0) ───────────────────
    n_active  = int((rows_df["Status"] == "ACTIVE").sum())
    n_t1      = int((rows_df["Status"] == "T1_HIT").sum())
    st.markdown(
        '<div style="display:flex;gap:24px;margin-bottom:10px;font-family:var(--mono);">'
        f'<div><span style="font-size:18px;font-weight:700;color:#3fb950">{n_active}</span> '
        f'<span style="font-size:10px;color:var(--muted)">ACTIVE</span></div>'
        f'<div><span style="font-size:18px;font-weight:700;color:#a371f7">{n_t1}</span> '
        f'<span style="font-size:10px;color:var(--muted)">T1 HIT</span></div>'
        + exit_summary_html([(i or {}).get("action") for i in rows_df["ExitInfo"]])
        + '</div>',
        unsafe_allow_html=True,
    )

    # ── Today's vs Previous Days' setups ────────────────────────────
    # [2026-09-08, SG request] Two tabs so a trader can see "what's new
    # today" separately from "what's been running since before" without
    # scrolling through one long merged list. DaysActive == 0 means
    # first_actionable_date (entry-trigger date) is today; everything
    # else has been open since some earlier session. Purely a display
    # split — both tabs read from the SAME open_plans/rows_df, nothing
    # about lifecycle, corroboration, or the manual-close control below
    # changes; a plan simply moves from "Today's" to "Previous Days'"
    # on its own the next calendar day, the same way DaysActive itself
    # already increments.
    today_tab, prev_tab = st.tabs(["🆕 Today's Setups", "📅 Previous Days' Setups"])
    with today_tab:
        _render_active_plans_table_body(
            rows_df[rows_df["DaysActive"] == 0], df_aug, key_suffix="today",
            empty_msg="No setups have triggered entry yet today.", settings=settings,
        )
    with prev_tab:
        _render_active_plans_table_body(
            rows_df[rows_df["DaysActive"] >= 1], df_aug, key_suffix="prev",
            empty_msg="No setups carried over from a previous day are currently open.",
            settings=settings,
        )


# [2026-10-12, SG request] The "FP" source column is hidden from the Active
# Setups table (display only -- FP plans are still minted/tracked; only the
# column is not drawn). Header and cells both read _ap_source_columns() so the
# two can no longer drift apart, as the old hardcoded <th>FP</th><th>CV4</th>
# header would have the moment PB/MOM were re-enabled.
_AP_SHOW_FP_COLUMN = False


def _ap_source_columns() -> list[str]:
    """Visible per-source entry columns, in display order."""
    from utils.setup_persistence import ENABLE_PB_SOURCE, ENABLE_MOM_SOURCE
    cols = []
    for c in ("PB", "MOM", "FP", "CV4"):
        if c == "PB" and not ENABLE_PB_SOURCE:
            continue
        if c == "MOM" and not ENABLE_MOM_SOURCE:
            continue
        if c == "FP" and not _AP_SHOW_FP_COLUMN:
            continue
        cols.append(c)
    return cols


# [2026-11-04, SG request] The per-source column keyed "CV4" is displayed as
# "Entry". The internal key stays "CV4" (tests, _ap_per_source_cells and the
# LS<->CV4 source mapping all use it); only the header text changes.
_AP_SOURCE_HEADER_LABEL = {"CV4": "Entry"}


def _ap_source_header_label(col: str) -> str:
    return _AP_SOURCE_HEADER_LABEL.get(col, col)


def _ap_parse_ts(v):
    """Parse an ISO / Postgres timestamp string to an aware UTC datetime, or None."""
    t = str(v or "").strip()
    if len(t) < 10:
        return None
    try:
        dt = datetime.fromisoformat(t.replace(" ", "T", 1).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        from datetime import timezone as _tz
        dt = dt.replace(tzinfo=_tz.utc)
    return dt


def _ap_entry_time(activated_at, created_at) -> tuple[str, bool]:
    """(HH:MM:SS IST, approx) for the Entry column.

    Uses activated_at. Plans activated before 2026-11-04 stored only a date
    there (midnight UTC, no real time); for those the plan's created_at time is
    used when it is on the same day (a plan is normally minted and entered in
    the same scan), flagged approx. Otherwise ("", False) -> the cell shows no
    time rather than a made-up one."""
    from utils.time_utils import IST
    act = _ap_parse_ts(activated_at)
    if act is not None and (act.hour, act.minute, act.second) != (0, 0, 0):
        return act.astimezone(IST).strftime("%H:%M:%S"), False
    cre = _ap_parse_ts(created_at)
    if cre is not None and (act is None or cre.date() == act.date()):
        return cre.astimezone(IST).strftime("%H:%M:%S"), True
    return "", False


def _ap_priority_cell(score, why: str = "") -> str:
    """Trade Priority Score, or "—" with the failed eligibility check on hover."""
    from utils.pct_change import to_finite
    f = to_finite(score)
    if f is None:
        tip = html.escape(f"Not ranked: {why or 'not eligible'}", quote=True)
        return f'<td class="col-num" style="color:var(--muted)" title="{tip}">—</td>'
    return f'<td class="col-num" style="font-weight:700">{f:.1f}</td>'


def _ap_volume_cell(vol_ratio, conflict_flag=False, conflict_reason="") -> str:
    """Volume cell for the Active Setups table. [2026-10-12, SG request]
    Always shows the volume ratio -- it used to be replaced by a red
    "Conflict" label on conflicted plans, hiding the number. The conflict is
    still available as a hover tooltip on the cell."""
    try:
        v = float(vol_ratio)
        txt = f"{v:.1f}x" if (math.isfinite(v) and v > 0) else "—"
    except (TypeError, ValueError):
        txt = "—"
    tip = ""
    if conflict_flag:
        reason = html.escape(str(conflict_reason or "Conflict"), quote=True)
        tip = f' title="Conflict: {reason}"'
    return f'<td class="col-num"{tip}>{txt}</td>'


def _render_active_plans_table_body(rows_df: pd.DataFrame, df_aug: pd.DataFrame,
                                     key_suffix: str, empty_msg: str,
                                     settings: dict | None = None) -> None:
    """
    The actual Active Setups table + CV4 breakdown + manual-close
    control — factored out of _render_active_plans_tab() so it can be
    rendered twice (Today's / Previous Days', see that function's
    "Today's vs Previous Days'" section) against two different
    pre-filtered slices of the same rows_df, without duplicating this
    whole block. `key_suffix` keeps each tab's widgets (sort selectbox,
    close-trade controls) on distinct Streamlit widget keys — reusing
    the same key across both tabs would raise a DuplicateWidgetID error
    the moment both tabs are mounted at once (Streamlit tabs render all
    of their content up front, not lazily on click).
    """
    if rows_df.empty:
        st.caption(empty_msg)
        return

    sort_key = st.selectbox(
        "Sort by", ["Trade priority ↓", "Days Active (low → high)", "PnL% ↓", "Exit status (urgent first)", "Symbol A→Z"],
        key=f"active_plans_sort_{key_suffix}", label_visibility="collapsed",
    )
    if sort_key == "PnL% ↓":
        rows_df = rows_df.sort_values("PnLPct", ascending=False, na_position="last")
    elif sort_key == "Trade priority ↓":
        # Unranked (ineligible) open trades stay visible, at the bottom.
        rows_df = rows_df.sort_values(["Priority", "DaysActive", "Symbol"],
                                      ascending=[False, True, True], na_position="last")
    elif sort_key == "Exit status (urgent first)":
        rows_df = rows_df.sort_values(["ExitRank", "DaysActive"], ascending=[True, True])
    elif sort_key == "Symbol A→Z":
        rows_df = rows_df.sort_values("Symbol")
    else:
        rows_df = rows_df.sort_values("DaysActive", ascending=True)

    # ── Table ───────────────────────────────────────────────────────
    header = (
        '<tr><th>#</th><th class="col-stock">Symbol</th>'
        '<th title="Exit Intelligence Engine — the same read as the Portfolio page (EXIT / REDUCE / HOLD / ADD)">Exit</th>'
        '<th title="40% Conviction + 35% Entry Quality + 25% Leadership, eligible stocks only (unvalidated weights)">Trade Priority</th>'
        '<th>Volume</th><th>CMP</th>'
        + "".join(f"<th>{_ap_source_header_label(_c)}</th>" for _c in _ap_source_columns())
        + '<th>SL (CV4)</th><th>T1 (CV4)</th><th>PnL%</th>'
        '<th>No of Days</th></tr>'
    )
    # [2026-09-09, SG request] Row tint by "latest source" — the plan's
    # own r["Source"] field IS whichever source most recently owns this
    # plan (the minting source, or the corroborating source if the plan
    # was re-keyed onto it — see _corroborate_cross_source(), it never
    # changes plan.source itself, so this reads the ORIGINAL minting
    # source, not necessarily the most-recently-corroborating one; there
    # is no separate "last touched by" field on SetupPlan today, this is
    # the closest available proxy).
    _ROW_CLASS = {"LS": "ap-row-cv4", "PB": "ap-row-pb", "MOM": "ap-row-mom", "FP": "ap-row-fp"}
    body = ""
    for rank, (_, r) in enumerate(rows_df.iterrows(), 1):
        def _px(v):
            try:
                return f"₹{float(v):,.2f}" if float(v) > 0 else "—"
            except (TypeError, ValueError):
                return "—"
        _vol_cell = _ap_volume_cell(r["CurVolRatio"], r["ConflictFlag"], r["ConflictReason"])
        _row_class = _ROW_CLASS.get(str(r["Source"]).upper().strip(), "")
        body += (
            f'<tr class="{_row_class}"><td class="col-rank">{rank}</td>'
            f'<td class="col-stock">{_tv_link(r["Symbol"], pct_chg=r["CurPctChg"])}</td>'
            + exit_pill_html(r["ExitInfo"])
            + _ap_priority_cell(r["Priority"], r["PriorityWhy"])
            + _vol_cell
            + f'<td class="col-num">{_px(r["CurrentPrice"])}</td>'
            f'{_ap_per_source_cells(r["Source"], r["ContribSources"], r["SourceEntries"], r["Entry"], r["EntryTime"])}'
            f'<td class="col-num">{_px(r["SL"])}</td>'
            f'<td class="col-num">{_px(r["T1"])}</td>'
            + _ap_pnl_cell(r["PnLPct"])
            + f'<td class="col-num">{int(r["DaysActive"])}d</td>'
            + '</tr>'
        )
    st.markdown(
        f'<table class="ap-table"><thead>{header}</thead><tbody>{body}</tbody></table>',
        unsafe_allow_html=True,
    )

    # ── CV4 Stock Breakdown Summary — every symbol in THIS slice,
    #    wrapped exactly like the Actionable tab's own "🔬 Stock
    #    Breakdown Summary" expander (_perstock_breakdown_table()).
    if df_aug is not None and not df_aug.empty and "Stock" in df_aug.columns:
        _ap_symbols = set(rows_df["Symbol"].tolist())
        _ap_breakdown_subset = df_aug[df_aug["Stock"].isin(_ap_symbols)]
        _ap_pills_html = _perstock_breakdown_table(_ap_breakdown_subset, dark=True, settings=settings)
        if _ap_pills_html:
            with st.expander("🔬 Stock Breakdown Summary", expanded=False):
                st.markdown(_ap_pills_html, unsafe_allow_html=True)
        if (settings or {}).get("cv5_shadow_enabled"):
            with st.expander("🧪 CV5 Shadow Breakdown", expanded=False):
                st.markdown(cv5_table_html(_ap_breakdown_subset), unsafe_allow_html=True)


def _compute_days_active_safe(first_actionable_date: str) -> int:
    try:
        from utils.setup_persistence import _compute_days_active
        return _compute_days_active(first_actionable_date)
    except Exception:
        return 0


def _ap_one_source_badge(src: str) -> str:
    """Single LS/PB/MOM/FP colour badge — extracted out of
    _ap_source_badge() so _ap_source_badges_with_entries() (below) can
    reuse the exact same colours/tooltips per-badge instead of
    duplicating them."""
    src = src.upper().strip()
    if src == "PB":
        return ('<span style="background:#f97316;color:#0d1117;font-weight:700;font-size:10px;'
                'border-radius:4px;padding:1px 6px;" title="Pre-Breakout squeeze-release">PB</span>')
    if src == "MOM":
        return ('<span style="background:#a371f7;color:#0d1117;font-weight:700;font-size:10px;'
                'border-radius:4px;padding:1px 6px;" title="Momentum — same-day volume/rank mover, independent of CV4">MOM</span>')
    if src == "FP":
        return ('<span style="background:#3fb950;color:#0d1117;font-weight:700;font-size:10px;'
                'border-radius:4px;padding:1px 6px;" title="Five Pillars — Structure/Acceptance/Reversal/Leadership/Momentum, independent of CV4">FP</span>')
    # [2026-09-08 fix — SG report: LS badge has no color like the
    # others] Was falling through to a plain muted-gray badge with
    # no distinct color at all, unlike PB/MOM/FP's own colors above
    # — reused the same blue (#58a6ff) this file's DORE Options
    # Engine panel already uses for its own "LS" badge (_fmt_source,
    # ~line 3746) so "LS" reads the same color everywhere in this
    # file, not just here.
    # [2026-09-08, SG request — "LS needs a good name as per logic"]
    # Internal source code stays "LS" everywhere (DB rows, contributing_
    # sources strings, load_open_setup_plans_by_source("LS"), etc.) —
    # only the DISPLAYED label changes. "LS" (Live Scanner) was named
    # after the mechanism that promotes a plan (a scan cycle running),
    # not the signal logic, unlike PB/MOM/FP which are all named after
    # their actual engine (Pre-Breakout squeeze, Momentum, Five
    # Pillars). The engine LS actually promotes off is CV4's own
    # Actionable/Execute/Elite tiers — the CV4 pillar scores —
    # so "CV4" is
    # the equivalent logic-named label for this source, same pattern as
    # the other three.
    return ('<span style="background:#58a6ff;color:#0d1117;font-weight:700;font-size:10px;'
            'border-radius:4px;padding:1px 6px;" title="CV4 — Actionable/Execute/Elite tier promotion (internal source code: LS)">CV4</span>')


def _ap_ordered_sources(source: str, contributing_sources: str = "") -> list[str]:
    """Primary minting source first, then any corroborating sources,
    de-duplicated — shared ordering logic between _ap_source_badge()
    and _ap_source_badges_with_entries()."""
    primary = str(source or "LS").upper().strip()
    all_srcs = [primary] + [s.strip().upper() for s in str(contributing_sources or "").split(",") if s.strip()]
    seen, ordered = set(), []
    for s in all_srcs:
        if s and s not in seen:
            seen.add(s)
            ordered.append(s)
    return ordered


def _ap_source_badge(source: str, contributing_sources: str = "") -> str:
    """
    LS/PB/MOM/FP badge(s) for the Active Setups table. [2026-09-08, SG
    request — single-symbol-persistent Active Setups across LS/PB/MoM/
    FivePillars] Now renders ONE badge per corroborating source, not
    just the plan's original minting source — e.g. a plan minted by LS
    that Momentum and Five Pillars later corroborated onto (see
    utils.setup_persistence._corroborate_cross_source()) shows
    "LS  MOM  FP" side by side, so it's visible at a glance that
    multiple independent signals agree on this symbol, not just one.
    `contributing_sources` is SetupPlan.contributing_sources verbatim
    (comma-joined, e.g. "MOM,FP") — `source` (the plan's original
    minting source) is always shown first and de-duplicated against it.

    No per-source entry price here — see
    _ap_source_badges_with_entries() for the Active Setups table's own
    combined Source/Entry cell, which stacks each badge with its own
    individual entry underneath. This plain version is kept for any
    other caller that just wants the badges with no entry price at all.
    """
    return " ".join(_ap_one_source_badge(s) for s in _ap_ordered_sources(source, contributing_sources))


def _ap_source_badges_with_entries(source: str, contributing_sources: str, source_entries_json: str, fallback_entry: float) -> str:
    """
    Active Setups table's "Source / Entry" cell — one badge per
    contributing source (same order/colours as _ap_source_badge()),
    each stacked directly above ITS OWN individual entry price, not one
    shared number under every badge. [2026-09-08, SG request]

    `source_entries_json` is SetupPlan.source_entries verbatim (JSON
    text, e.g. '{"LS": 228.0, "MOM": 230.5}' — see utils.
    setup_persistence._set_source_entry()/_source_entries_dict()).
    `fallback_entry` is the plan's one frozen entry_locked — used for
    any source in the badge row that ISN'T in that map yet (plans
    minted/corroborated before this field existed), so every badge
    always shows *some* price rather than a blank cell.
    """
    import json as _json
    try:
        entries = {str(k).upper(): float(v) for k, v in _json.loads(source_entries_json or "{}").items() if v}
    except Exception:
        entries = {}

    def _px(v):
        try:
            return f"₹{float(v):,.2f}" if float(v) > 0 else "—"
        except (TypeError, ValueError):
            return "—"

    cells = []
    for s in _ap_ordered_sources(source, contributing_sources):
        px = entries.get(s, fallback_entry)
        cells.append(
            f'<div style="margin-bottom:2px;">{_ap_one_source_badge(s)} '
            f'<span class="col-num" style="font-size:11px;">{_px(px)}</span></div>'
        )
    return "".join(cells)


def _ap_per_source_cells(source: str, contributing_sources: str, source_entries_json: str, fallback_entry: float,
                         entry_time: tuple = ("", False)) -> str:
    """
    Active Setups table's four individual per-source columns (CV4, PB,
    MOM, FP) — [2026-09-08, SG request: "individual columns for each
    source, tick when activated, entry price below"] replaces the
    single stacked "Source / Entry" cell _ap_source_badges_with_entries()
    rendered — same underlying data (SetupPlan.contributing_sources /
    source_entries), just one column PER source instead of one combined
    column with all badges stacked in it. That source's own entry price
    appears in its column only if that source is actually contributing
    to this plan (see _ap_ordered_sources()); every other source's
    column for this row is a plain "—".

    [2026-09-10, SG request: "make a color label on the entry price in
    each source.. remove the tick mark"] The ✓ this originally rendered
    above the price is gone — the price itself is now colored with that
    source's own badge color (PB orange / MOM purple / FP green / CV4
    blue) instead, so which source populated a cell is still visible at
    a glance without a separate tick.

    Returns four complete "<td>...</td>" cells concatenated, in the
    fixed CV4/PB/MOM/FP header order — NOT a single cell's inner HTML,
    unlike _ap_source_badges_with_entries() above. Caller must not wrap
    this in its own extra <td> (see the table body loop above).
    """
    import json as _json
    try:
        entries = {str(k).upper(): float(v) for k, v in _json.loads(source_entries_json or "{}").items() if v}
    except Exception:
        entries = {}

    def _px(v):
        try:
            return f"₹{float(v):,.2f}" if float(v) > 0 else "—"
        except (TypeError, ValueError):
            return "—"

    active = set(_ap_ordered_sources(source, contributing_sources))
    cells = []
    # [2026-09-10, SG request: "make a color label on the entry price in
    # each source.. remove the tick mark"] Replaces the uniform green ✓
    # every source used to render with (all four columns looked
    # identical except for which one was populated) — the entry price
    # itself is now colored per-source, using the exact same colors
    # _ap_one_source_badge() already uses for that source's badge
    # elsewhere in this file (PB orange / MOM purple / FP green /
    # CV4 blue), so a glance at the color tells you which source this
    # entry came from without needing the column header.
    _SOURCE_COLOR = {"PB": "#f97316", "MOM": "#a371f7", "FP": "#3fb950", "LS": "#58a6ff"}
    # [2026-09-09, SG request] Column order follows SG's assumed typical
    # hit sequence — PB (pre-breakout coiling) fires first, then MOM
    # (same-day volume mover) or FP (Five Pillars) corroborate, CV4
    # (the original LS/Actionable read) last — rather than the
    # alphabetical-ish CV4/PB/MOM/FP order this shipped with. Purely a
    # column-order/display change; doesn't touch which source actually
    # minted vs corroborated (that's still source/contributing_sources,
    # unchanged) or _ap_ordered_sources()'s own minting-first ordering
    # (that function is for the separate combined-badge callers —
    # _ap_source_badge()/_ap_source_badges_with_entries() — which
    # aren't used by this table anymore, only kept for any other
    # caller wanting a single combined badge string).
    # [2026-10-05, SG request] PB/MOM columns dropped while those sources
    # are disabled (utils.setup_persistence.ENABLE_*_SOURCE); the table
    # header in _render_active_plans_table_body() matches.
    _cols = _ap_source_columns()   # single source of truth shared with the table header
    for s in _cols:
        # Internal source code for the LS/CV4 column is still "LS" in
        # SetupPlan/DB (see _ap_one_source_badge()'s own docstring on
        # why the DISPLAYED label is "CV4") — map the header name back
        # to that internal code only for this lookup.
        _src_code = "LS" if s == "CV4" else s
        if _src_code in active:
            px = entries.get(_src_code, fallback_entry)
            _color = _SOURCE_COLOR.get(_src_code, "#3fb950")
            # [2026-11-04, SG request] entry TIME (not date) beneath the price,
            # on the CV4/"Entry" column only: the time belongs to the plan's
            # entry, not to each corroborating source.
            _t_html = ""
            _et, _approx = entry_time if entry_time else ("", False)
            if _src_code == "LS" and _et:
                _t_tip = (' title="Approximate: plan creation time (entered before exact entry times were saved)"'
                          if _approx else ' title="Time entry triggered (IST)"')
                _t_html = (f'<div style="color:var(--muted);font-size:10px;font-weight:400;"{_t_tip}>'
                           f'{"~" if _approx else ""}{_et}</div>')
            cells.append(
                f'<td class="col-num" style="text-align:center;">'
                f'<div style="color:{_color};font-weight:700;">{_px(px)}</div>{_t_html}</td>'
            )
        else:
            cells.append('<td class="col-num" style="text-align:center;color:var(--muted);">—</td>')
    return "".join(cells)


def _render_momentum_tab(df_aug: pd.DataFrame) -> None:
    """
    ⚡ Momentum — an independent setup source, NOT a CV4 tab.

    [2026-09-05, SG request] Built after finding that every single
    day's #1 NSE gainer (19/19 sessions checked) was tagged Skip by
    CV4 — CV4's Leadership/Extension logic structurally excludes a
    stock that already moved today, by design. This tab surfaces what
    CV4 is built to exclude: symbols qualifying purely on today's
    volume-confirmed %chg / day-rank, via utils.momentum_engine, with
    zero dependency on Recommendation/Category/Score.

    Deliberately shows WAITING plans too, unlike Active Setups (which
    excludes WAITING on purpose — see that tab's docstring). Active
    Setups treats "not yet entered" as "not yet a real trade"; here the
    point is the opposite — a MOM candidate flagged today IS the thing
    you'd want to see today, entered or not, before its 5-day window
    (vs LS/PB's 20d) runs out. "CV4 Read" is shown per row purely as
    cross-reference context (does CV4 happen to also like this stock,
    e.g. an already-established leader having a big day) — it never
    gates anything here and a Skip/blank CV4 read is completely normal
    and expected for most rows in this tab.
    """
    try:
        from utils.supabase_client import load_open_setup_plans_by_source, close_setup_plan_manually, _is_available
    except Exception:
        st.warning("Setup persistence isn't available right now.")
        return

    if not _is_available():
        st.info("Supabase isn't configured, so Momentum plans can't be loaded. Trade lifecycle persistence requires Supabase.")
        return

    from utils.setup_persistence import compute_pnl_pct

    open_plans = load_open_setup_plans_by_source("MOM")
    if not open_plans:
        st.info(
            "No open Momentum plans right now. A MOM plan is minted independently of CV4/Recommendation — "
            "purely off today's volume-confirmed %chg or day-rank (see utils.momentum_engine). "
            "It ages out after 5 days if SL/T1/T2 is never hit (vs 20 days for LS/PB)."
        )
        return

    # Today's %chg / vol ratio / CV4 read, for symbols still in today's
    # scan universe — purely informational, same non-gating contract as
    # _render_active_plans_tab()'s "Current Recommendation" column.
    live_lookup = {}
    if df_aug is not None and not df_aug.empty and "Stock" in df_aug.columns:
        for _, r in df_aug.iterrows():
            sym = str(r.get("Stock", "")).upper().strip()
            live_lookup[sym] = {
                "cmp":       float(r.get("Entry", 0) or 0),
                "pct_chg":   _fresh_pct_chg(r),
                "vol_ratio": float(r.get("VolRatio", 0) or 0),
                "cv4_read":  str(r.get("Recommendation", r.get("Category", ""))),
            }

    rows = []
    for sym, plan in open_plans.items():
        live   = live_lookup.get(sym, {})
        cmp_px, cur_pct = _resolve_plan_quote(live, sym)
        _exit = _resolve_plan_exit(plan, live)
        rows.append({
            "setup_id":     plan.setup_id,
            "Symbol":       sym,
            "Status":       str(getattr(plan.status, "value", plan.status) or "").upper(),
            "Entry":        plan.entry_locked,
            "SL":           plan.sl_locked,
            "T1":           plan.t1_locked,
            "T2":           plan.t2_locked,
            "CurrentPrice": cmp_px,
            "PnLPct":       compute_pnl_pct(plan.entry_locked, cmp_px) if cmp_px > 0 and plan.entry_locked else None,
            "DaysActive":   _compute_days_active_safe(plan.first_actionable_date),
            "PctChgToday":  cur_pct,
            "ExitInfo":     _exit,
            "ExitRank":     ACTION_RANK.get(_exit.get("action"), RANK_UNKNOWN),
            "VolRatio":     live.get("vol_ratio"),
            "CV4Read":      live.get("cv4_read", ""),
        })

    rows_df = pd.DataFrame(rows)

    n_waiting = int((rows_df["Status"] == "WAITING").sum())
    n_active  = int((rows_df["Status"] == "ACTIVE").sum())
    n_t1      = int((rows_df["Status"] == "T1_HIT").sum())
    st.markdown(
        '<div style="display:flex;gap:24px;margin-bottom:10px;font-family:var(--mono);">'
        f'<div><span style="font-size:18px;font-weight:700;color:#8b949e">{n_waiting}</span> '
        f'<span style="font-size:10px;color:var(--muted)">WAITING</span></div>'
        f'<div><span style="font-size:18px;font-weight:700;color:#3fb950">{n_active}</span> '
        f'<span style="font-size:10px;color:var(--muted)">ACTIVE</span></div>'
        f'<div><span style="font-size:18px;font-weight:700;color:#a371f7">{n_t1}</span> '
        f'<span style="font-size:10px;color:var(--muted)">T1 HIT</span></div>'
        + exit_summary_html([(i or {}).get("action") for i in rows_df["ExitInfo"]])
        + '</div>',
        unsafe_allow_html=True,
    )
    st.caption("5-day max hold (vs 20d for LS/PB) — momentum decays fast. Entry/SL/T1/T2 are ATR-based (1.5×/1.5×/3× ATR), not CV4's structural swing levels.")

    sort_key = st.selectbox(
        "Sort by", ["Days Active (low → high)", "PnL% ↓", "%Chg Today ↓", "Exit status (urgent first)", "Symbol A→Z"],
        key="momentum_plans_sort", label_visibility="collapsed",
    )
    if sort_key == "PnL% ↓":
        rows_df = rows_df.sort_values("PnLPct", ascending=False, na_position="last")
    elif sort_key == "%Chg Today ↓":
        rows_df = rows_df.sort_values("PctChgToday", ascending=False, na_position="last")
    elif sort_key == "Exit status (urgent first)":
        rows_df = rows_df.sort_values(["ExitRank", "DaysActive"], ascending=[True, True])
    elif sort_key == "Symbol A→Z":
        rows_df = rows_df.sort_values("Symbol")
    else:
        rows_df = rows_df.sort_values("DaysActive", ascending=True)

    header = (
        '<tr><th>#</th><th class="col-stock">Symbol</th><th>Status</th>'
        '<th title="Exit Intelligence Engine — the same read as the Portfolio page (EXIT / REDUCE / HOLD / ADD)">Exit</th>'
        '<th>Entry</th><th>SL</th><th>T1</th><th>T2</th><th>Current Price</th><th>PnL%</th>'
        '<th>Days Active</th><th>%Chg Today</th><th>Vol Ratio</th><th>CV4 Read (context only)</th></tr>'
    )
    body = ""
    for rank, (_, r) in enumerate(rows_df.iterrows(), 1):
        def _px(v):
            try:
                return f"₹{float(v):,.2f}" if float(v) > 0 else "—"
            except (TypeError, ValueError):
                return "—"
        def _pct(v):
            from utils.pct_change import to_finite
            fv = to_finite(v)          # NaN/None -> "—" (float(nan) used to render "+nan%")
            if fv is None:
                return '<td class="col-num" style="color:var(--muted)">—</td>'
            color = "#3fb950" if fv > 0 else ("#f85149" if fv < 0 else "#8b949e")
            return f'<td class="col-num" style="color:{color}">{fv:+.2f}%</td>'
        def _ratio(v):
            try:
                return f'<td class="col-num">{float(v):.2f}x</td>'
            except (TypeError, ValueError):
                return '<td class="col-num">—</td>'
        body += (
            f'<tr><td class="col-rank">{rank}</td>'
            f'<td class="col-stock">{_tv_link(r["Symbol"], pct_chg=r["PctChgToday"])}</td>'
            f'<td>{_ap_status_badge(r["Status"])}</td>'
            + exit_pill_html(r["ExitInfo"])
            + f'<td class="col-num">{_px(r["Entry"])}</td>'
            f'<td class="col-num">{_px(r["SL"])}</td>'
            f'<td class="col-num">{_px(r["T1"])}</td>'
            f'<td class="col-num">{_px(r["T2"])}</td>'
            f'<td class="col-num">{_px(r["CurrentPrice"])}</td>'
            + _ap_pnl_cell(r["PnLPct"])
            + f'<td class="col-num">{int(r["DaysActive"])}d</td>'
            + _pct(r["PctChgToday"])
            + _ratio(r["VolRatio"])
            + f'<td>{_ap_rec_badge(r["CV4Read"])}</td>'
            '</tr>'
        )
    st.markdown(
        f'<table class="ap-table"><thead>{header}</thead><tbody>{body}</tbody></table>',
        unsafe_allow_html=True,
    )

    # ── Manual exit control — same pattern as Active Setups ──────────
    closeable = rows_df[rows_df["Status"].isin(["WAITING", "ACTIVE", "T1_HIT"])]
    with st.expander("🚪 Close a Momentum trade manually", expanded=False):
        if closeable.empty:
            st.caption("No open Momentum trades available to manually close.")
        else:
            sym_choice = st.selectbox(
                "Trade to close", closeable["Symbol"].tolist(), key="mom_close_symbol",
            )
            reason = st.text_input(
                "Reason (optional)", value="Manual exit", key="mom_close_reason",
            )
            if st.button("Close trade", key="mom_close_btn", type="primary"):
                _row = closeable[closeable["Symbol"] == sym_choice].iloc[0]
                ok = close_setup_plan_manually(_row["setup_id"], reason=reason or "Manual exit")
                if ok:
                    st.success(f"{sym_choice} closed.")
                    st.rerun()
                else:
                    st.error(f"Could not close {sym_choice} — it may already be closed.")


def _render_pre_breakout_tab(records: list, df: pd.DataFrame, mode: str) -> None:
    """
    Pre-Breakout Scan — table styled identically to the main scanner table.
    Criteria: trend_up AND (squeeze_on OR squeeze_release) AND 45 <= RSI <= 70
    Stocks coiling (volatility contracted, energy building) or whose squeeze
    just fired (momentum burst starting) — i.e. "about to move" / "just
    starting to move", as opposed to already-extended Actionable/Elite names.
    """
    if not records:
        st.info("No stocks meet SETUP_PRE_BREAKOUT criteria in this scan.")
        return

    # ── Controls row ─────────────────────────────────────────────────────────
    col_sort, col_dl = st.columns([3, 1])
    with col_sort:
        sort_mode = st.selectbox(
            "Sort by",
            ["Squeeze Release first", "Vol Ratio ↓", "Score ↓", "Symbol A→Z"],
            key="pre_breakout_sort",
            label_visibility="collapsed",
        )

    display_records = list(records)
    if sort_mode == "Squeeze Release first":
        display_records.sort(key=lambda r: (
            0 if bool(r.get("_squeeze_release", False)) else 1,
            -float(r.get("VolRatio") or r.get("_vol_ratio") or 0),
        ))
    elif sort_mode == "Vol Ratio ↓":
        display_records.sort(key=lambda r: -(float(r.get("VolRatio") or r.get("_vol_ratio") or 0)))
    elif sort_mode == "Score ↓":
        display_records.sort(key=lambda r: -(float(r.get("Score") or 0)))
    else:
        display_records.sort(key=lambda r: str(r.get("Symbol") or r.get("Stock") or ""))

    # ── Cell helpers — mirror the main table's helpers ────────────────────────
    def _pb_num(v, fmt="{:.2f}", color=None):
        try:
            fv = float(v)
            s  = fmt.format(fv)
            style = f'style="color:{color}"' if color else ""
            return f'<td class="col-num" {style}>{s}</td>'
        except (TypeError, ValueError):
            return '<td class="col-num">—</td>'

    def _pb_ltp(v):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return '<td class="col-num" style="color:var(--muted)">—</td>'
        return (
            f'<td class="col-num" style="color:var(--text);font-weight:600;'
            f'font-variant-numeric:tabular-nums">₹{fv:,.2f}</td>'
        )

    def _pb_vol_ratio(v):
        try:
            fv = float(v)
            color = "#3fb950" if fv >= 1.5 else "#84cc16" if fv >= 1.0 else "#8b949e"
            return f'<td class="col-num" style="color:{color};font-weight:700">{fv:.2f}x</td>'
        except (TypeError, ValueError):
            return '<td class="col-num">—</td>'

    def _pb_score(v):
        try:
            fv = float(v)
            color = "#3fb950" if fv >= 80 else "#d29922" if fv >= 60 else "#f85149"
            pct   = min(int(fv), 100)
            return (
                f'<td class="col-num">'
                f'<div class="score-cell">'
                f'<span class="score-num" style="color:{color}">{int(fv)}</span>'
                f'<div class="score-bar"><div class="score-fill" style="width:{pct}%;background:{color}"></div></div>'
                f'</div></td>'
            )
        except (TypeError, ValueError):
            return '<td class="col-num">—</td>'

    def _pb_tier(v):
        # [Scanner Refactor] Use the same TIER_STYLE lookup as the main
        # scanner table so this tab's Recommendation badge always matches
        # the colors/labels shown everywhere else — one Recommendation,
        # one visual language, no competing tier scheme.
        from utils.conviction_score_v1 import TIER_STYLE
        style = TIER_STYLE.get(str(v), {"color": "#8b949e", "label": str(v) if v else "—"})
        color = style["color"]
        label = style.get("label", str(v) or "—")
        return (
            f'<td><span style="background:{color}22;border:1px solid {color}55;color:{color};'
            f'font-size:0.68rem;padding:1px 7px;border-radius:4px;font-weight:700;">{label}</span></td>'
        )

    def _pb_boosts(boosts):
        if not boosts:
            return '<td class="col-num" style="color:var(--muted)">—</td>'
        badges = ""
        for b in boosts:
            bc, bl = _FIB_PB_BOOST_META.get(b, ("#8b949e", b))
            badges += (
                f'<span style="background:{bc}22;border:1px solid {bc}55;color:{bc};'
                f'font-size:0.65rem;padding:1px 5px;border-radius:3px;margin-right:3px;'
                f'font-weight:700;white-space:nowrap;">{bl}</span>'
            )
        return f'<td style="white-space:nowrap">{badges}</td>'

    def _pb_gate_score(v, threshold, label, compare_v=None):
        """Score cell that turns red when below the admission gate threshold.

        `compare_v` lets the cell display one number (e.g. raw EQ) while
        gating on a different one (e.g. composite) — needed for v3 where
        EQ has no standalone floor and only matters via its 30% composite
        weight (see utils/conviction_score_v1.py classify_tier_v3()).
        """
        try:
            fv    = float(v)
            gate_v = float(compare_v) if compare_v is not None else fv
            fail  = gate_v < threshold
            color = "#f85149" if fail else "#3fb950" if gate_v >= threshold * 1.2 else "#d29922"
            pct   = min(int(fv), 100)
            tip   = f'title="Gate: ≥{threshold} — {"FAILING" if fail else "OK"}"'
            icon  = "✖" if fail else ""
            return (
                f'<td class="col-num" {tip}>'
                f'<div class="score-cell">'
                f'<span class="score-num" style="color:{color}">{int(fv)}{icon}</span>'
                f'<div class="score-bar"><div class="score-fill" style="width:{pct}%;background:{color}"></div></div>'
                f'</div></td>'
            )
        except (TypeError, ValueError):
            return '<td class="col-num">—</td>'

    # ── Build thead ───────────────────────────────────────────────────────────
    _COLS = [
        ("STOCK",      "col-stock"), ("SCORE",      ""),  ("SQUEEZE",   ""),
        ("RSI",        ""),          ("VOL RATIO",  ""),  ("LTP",       ""),
        ("ENTRY",      ""),          ("SL",          ""),  ("T1",        ""),
        ("T2",         ""),          ("LEADERSHIP",  ""),  ("CONVICTION",""),
        ("EQ",         ""),          ("BOOSTS",      ""),  ("TIER",      ""),
    ]
    # Gate threshold tooltips on headers — mirror CV1 v3's actual
    # classify_tier_v3() gate (utils/conviction_score_v1.py, backtest-fit
    # 2026-07): Leadership >= 60 AND Conviction >= 70 AND the equal-weight
    # (1/3 each) composite >= 60 to reach Actionable.
    _HEADER_TIPS = {
        "LEADERSHIP": 'title="CV1 Leadership — gate: Leadership ≥ 60 (v3 floor)"',
        "CONVICTION": 'title="CV1 Conviction — gate: Conviction ≥ 70 (v3 floor)"',
        "EQ":         'title="CV1 Entry Quality — no standalone floor in v3; gates via equal-weight composite ≥ 60"',
        "SQUEEZE":    'title="Bollinger squeeze state — COILING = energy building, not fired yet; RELEASED = squeeze just fired"',
    }
    thead = (
        '<thead><tr>'
        '<th style="width:28px;text-align:right">#</th>'
        + "".join(
            f'<th class="{cls}" {_HEADER_TIPS.get(h,"")}>{h}</th>'
            for h, cls in _COLS
        )
        + '</tr></thead>'
    )

    # ── Build rows ────────────────────────────────────────────────────────────
    rows_html = ""
    for rank, r in enumerate(display_records, 1):
        sym    = r.get("Symbol") or r.get("Stock") or "?"
        rsi    = r.get("RSI") or r.get("_rsi") or 0
        vol_r  = r.get("VolRatio") or r.get("_vol_ratio") or 0
        tier   = r.get("Recommendation") or r.get("Tier") or "—"
        boosts = r.get("_pre_breakout_boosts") or []
        # [Scanner Refactor] CV1 is the single source of truth for setup
        # quality — this tab reads CV1_* directly so it stays consistent
        # with the Recommendation/Tier shown in the same row everywhere else.
        ls     = r.get("CV1_Leadership",   0)
        cv     = r.get("CV1_Conviction",   0)
        eq     = r.get("CV1_EntryQuality", 0)
        composite = r.get("CV1_Composite", 0) or (
            (float(ls or 0) + float(cv or 0) + float(eq or 0)) / 3
        )

        # Squeeze state label
        if bool(r.get("_squeeze_release", False)):
            sq_state = ("RELEASED", "#f97316")
        elif bool(r.get("_squeeze_on", False)):
            sq_state = ("COILING", "#38bdf8")
        else:
            sq_state = ("—", "#8b949e")
        sq_cell = (
            f'<td><span style="background:{sq_state[1]}22;border:1px solid {sq_state[1]}55;'
            f'color:{sq_state[1]};font-size:0.68rem;padding:2px 8px;border-radius:4px;'
            f'font-weight:700;">{sq_state[0]}</span></td>'
        )

        rows_html += (
            f'<tr>'
            f'<td class="col-rank">{rank}</td>'
            f'<td class="col-stock">{_tv_link(sym, row=r)}</td>'
            + _pb_score(r.get("Score"))
            + sq_cell
            + _pb_num(rsi, "{:.0f}")
            + _pb_vol_ratio(vol_r)
            + _pb_ltp(r.get("LTP"))
            + _pb_num(r.get("Entry"), "{:.2f}")
            + _pb_num(r.get("SL"),    "{:.2f}", color="#f85149")
            + _pb_num(r.get("T1"),    "{:.2f}", color="#58a6ff")
            + _pb_num(r.get("T2"),    "{:.2f}", color="#3fb950")
            + _pb_gate_score(ls, 40, "Leadership")
            + _pb_gate_score(cv, 55, "Conviction")
            + _pb_gate_score(eq, 65, "EQ", compare_v=composite)
            + _pb_boosts(boosts)
            + _pb_tier(tier)
            + '</tr>\n'
        )

    n = len(display_records)
    subtitle = (
        f'<span style="color:var(--muted);font-size:0.72rem;">'
        f'<code style="color:#f97316;background:var(--bg2);padding:1px 6px;border-radius:3px;">'
        f'trend_up AND (squeeze_on OR squeeze_release) AND 45 ≤ RSI ≤ 70</code>'
        f'&nbsp;·&nbsp;{n} stock{"s" if n != 1 else ""}</span>'
    )
    st.markdown(subtitle, unsafe_allow_html=True)

    table_html = f"""
<div class="rt-wrap">
<table class="rt">
  {thead}
  <tbody>
    {rows_html}
  </tbody>
</table>
</div>
"""
    st.markdown(table_html, unsafe_allow_html=True)

    # Download
    with col_dl:
        if not df.empty:
            st.download_button(
                "⬇️ CSV", data=df.to_csv(index=False),
                file_name=f"pre_breakout_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", key="dl_PRE_BREAKOUT",
            )


# ── MARKET INTELLIGENCE — continuous, decoupled from Run Scan ──────────
# 2026-07-16: previously all of this (Nifty/Sensex live quotes, EMA levels,
# nearest-expiry OI resistance) only fetched once per manual "Run Scan"
# click, inside the same block that kicks off the full 500-symbol
# historical fetch + scoring pass. Those are two different things running
# on two different natural cadences: a live quote should be seconds-fresh,
# a 500-symbol historical rescan is a deliberate, manual action. Coupling
# them meant the market intel strip was only ever as fresh as the last
# time someone clicked Run Scan — stale for however long between scans.
#
# st.fragment(run_every=...) reruns ONLY this function on its own timer,
# independent of the rest of the page and of any button click. It always
# uses Upstox first (live quotes) with yfinance fallback only if the
# token's missing/expired or the request fails — see fetch_index_quote()/
# fetch_oi_resistance() in utils/upstox_client.py. The Run Scan button's
# `source` selector (yfinance/upstox) is unrelated to this — that toggle
# controls the historical OHLCV fetch for scoring, not the live strip.
# ── FIVE PILLARS TAB (embedded, 2026-08-14 SG request) ──────────────
# Pulled in from the former standalone pages/five_pillars.py page (that
# page's own nav entry was removed from app.py per [2026-08-14 SG
# request] — the module file itself is kept, unchanged, purely as a
# shared library: this tab still reuses its CSS/promotion-engine/
# per-cell-rendering helpers directly (no logic duplicated here) so the
# scoring/formatting stays in exactly one place.
#   - single tab, no Elite/Execute/Watch/Developing/Avoid sub-tabs
#   - single merged table (no column split) — Elite/Execute/Watch rows
#     together, differentiated by a "State" badge column
#   - Developing and Avoid are NOT shown at all (by design — this is a
#     "what's close to actionable" view, not a full-universe ranking)
#   - the classification-count card grid is removed
#   - no Sort by control — table sorts by Final Score, highest first
import pages.five_pillars as _fp_mod
from utils.pillar_engine import (
    CLASS_ELITE, CLASS_EXECUTE, CLASS_WATCH, CLASS_AVOID,
    PTS_STRUCTURE, PTS_ACCEPTANCE, PTS_REVERSAL, PTS_LEADERSHIP, PTS_MOMENTUM,
)

_FP_TAB_CLASSES = (CLASS_ELITE, CLASS_EXECUTE, CLASS_WATCH)


def _build_five_pillars_merged_table_html(df: pd.DataFrame) -> str:
    """Elite/Execute/Watch rows together in one table, State column
    (via pages.five_pillars._class_badge) replacing the old column
    split. Reuses the same per-cell helpers pages/five_pillars.py's own
    _build_table_html() uses — only the header/row assembly differs
    (adds the State column, drops nothing else)."""
    if df.empty:
        return '<div class="fp-empty"><div class="icn">📡</div>No candidates in this scan.</div>'

    headers = [
        "Stock", "State", "Final", "LTP", "Chg%", "Leadership", "Structure",
        "Opp Bonus", "Momentum", "Acceptance", "RSI", "Entry", "SL", "T1", "T2",
    ]
    header_html = "".join(f"<th>{h}</th>" for h in headers)

    rows_html = ""
    for _, row in df.iterrows():
        sym = row.get("Stock", "—")
        ltp = row.get("CMP", row.get("Entry"))
        cells  = f'<td class="fp-stock">{_tv_link(sym, css_class="fp-tv", row=row)}</td>'
        cells += _fp_mod._class_badge(row.get("FP_EffectiveClass", ""))
        cells += _fp_mod._final_score_cell(row.get("FP_FinalScore"))
        cells += _fp_mod._num_cell(ltp)
        cells += _fp_mod._pct_cell(_fresh_pct_chg(row))
        cells += _fp_mod._pillar_bar(row.get("FP_Leadership"), PTS_LEADERSHIP)
        cells += _fp_mod._pillar_bar(row.get("FP_Structure"), PTS_STRUCTURE)
        cells += _fp_mod._pillar_bar(row.get("FP_Reversal"), PTS_REVERSAL)
        cells += _fp_mod._pillar_bar(row.get("FP_Momentum"), PTS_MOMENTUM)
        cells += _fp_mod._pillar_bar(row.get("FP_Acceptance"), PTS_ACCEPTANCE)
        cells += _fp_mod._num_cell(row.get("_fp_rsi_val"), "{:.0f}")
        cells += _fp_mod._num_cell(row.get("Entry"))
        cells += _fp_mod._num_cell(row.get("SL"))
        cells += _fp_mod._num_cell(row.get("T1"))
        cells += _fp_mod._num_cell(row.get("T2"))
        rows_html += f"<tr>{cells}</tr>"

    return (
        f'<div class="fp-table-wrap"><table class="fp-table">'
        f'<thead><tr>{header_html}</tr></thead><tbody>{rows_html}</tbody></table></div>'
    )


def _render_five_pillars_tab(df_aug: pd.DataFrame) -> None:
    st.markdown(_fp_mod._CSS, unsafe_allow_html=True)

    if df_aug.empty:
        st.info("No scan data. Run a scan above first.")
        return

    if "FP_FinalScore" not in df_aug.columns:
        st.warning(
            "This scan was run before the Five Pillars engine was added. "
            "Click **▶ Run Scan** again to populate Structure / Acceptance / "
            "Reversal / Leadership / Momentum scores."
        )
        return

    # ── Promotion Engine — Execute -> Elite (same computation as the
    #    former standalone page; cached onto df_aug so it only runs once
    #    per scan even though this tab's content block runs on every
    #    rerun of Live Scanner, not just when this tab is the active
    #    one — st.tabs() content isn't lazy. See other lazy-tab call
    #    sites (st.segmented_control/st.radio) if this needs to be
    #    deferred later for performance. ─────────────────────────────
    if "FP_EffectiveClass" not in df_aug.columns:
        _promo_cols = {"FP_Elite": [], "FP_EffectiveClass": []}
        for _, _r in df_aug.iterrows():
            _promo = _fp_mod.evaluate_promotion(_r, regime=_r.get("regime"))
            _base_cls = _r.get("FP_Class", CLASS_AVOID)
            _eff_cls = CLASS_ELITE if _promo.promoted else _base_cls
            _promo_cols["FP_Elite"].append(_promo.promoted)
            _promo_cols["FP_EffectiveClass"].append(_eff_cls)
        for _col, _vals in _promo_cols.items():
            df_aug[_col] = _vals

    # ── Single merged table — Elite/Execute/Watch rows together,
    #    State column carries the badge. Developing/Avoid excluded.
    #    Sorted by Final Score, highest first (no sort control). ─────
    subset = df_aug[df_aug["FP_EffectiveClass"].isin(_FP_TAB_CLASSES)].copy()
    if subset.empty:
        st.info("No Elite / Execute / Watch candidates in this scan.")
        return
    subset = subset.sort_values("FP_FinalScore", ascending=False)
    st.markdown(_build_five_pillars_merged_table_html(subset), unsafe_allow_html=True)


def _sc_counts_html(df: pd.DataFrame) -> str:
    sc_col = "Recommendation"
    if sc_col not in df.columns:
        return ""
    counts = df[sc_col].value_counts()
    parts = []
    for sc in _CAT_ORDER:
        n = counts.get(sc, 0)
        if n == 0:
            continue
        color, label = _CAT_STYLE.get(sc, ("#484f58", sc))
        parts.append(
            f'<span class="sc-count-pill">'
            f'<span class="sc-dot" style="background:{color}"></span>'
            f'<span class="sc-count-label">{label}:</span>'
            f'<span class="sc-count-num" style="color:{color}">{n}</span>'
            f'</span>'
        )
    if not parts:
        return ""
    return '<div class="sc-counts">' + "".join(parts) + '</div>'


# ── DORE OPTIONS ENGINE ─────────────────────────────────────────────
# [2026-07-27] Moved here from pages/dashboard.py — the Options
# Opportunity Engine now renders on the Scanner page, right after the
# Scanner's own Elite/Execute/Actionable/... output (see render()
# below).
# 2026-07-20: DORE is architecturally independent of MasterScanner
# (shares only the Market Data Layer — see docs/DORE_2_0_ARCHITECTURE.md
# Principle 2.1).
# 2026-07-31: removed the Futures tab and all reading of the legacy
# "fo_scan" snapshot from this page — utils/fo_scan.py and
# utils/dore_engine.py are untouched and keep running on their own
# scheduler loop, they're just no longer read or rendered here. See
# _dore_options_plan_table_html below for the Options pipeline.


def _dore_options_plan_table_html(df: pd.DataFrame, scan_time=None) -> str:
    """[2026-07-31] DORE Options Engine Integration — renders the
    utils.dore_options_engine/utils.dore_options_scan pipeline's output
    (one OptionTradePlan per row, from utils.scan_state's
    "dore_options_scan" snapshot section). This is the Scanner page's
    only options table (the legacy fo_scan/dore_engine options table
    and its engine-choice toggle were removed, and the Futures tab was
    removed entirely — this page no longer reads the "fo_scan"
    snapshot at all).

    Column set: this engine emits a complete plan (primary/conservative/
    aggressive strikes, entry zone, POP, confidence score) rather than a
    single-recommendation + Action-tier shape.

    scan_time: 2026-08-07 — this cycle's snapshot created_at (the
    dore_opt_meta the caller already loaded via load_snapshot_meta), used
    as the timestamp for rows with no plan_created_at of their own (i.e.
    fresh/unlocked candidates below MIN_CONFIDENCE_TO_ACTIVATE — see
    utils.dore_options_persistence). Using the actual scan-cycle time
    here, not render-time "now", means the value is stable across
    reruns/page-refreshes of the SAME cycle and only advances when a new
    scan genuinely completes. Falls back to render-time now() if the
    caller doesn't have a meta timestamp handy (fail-soft, matches this
    page's existing pattern elsewhere).
    """
    # [2026-08] Post-Neon-migration fix: created_at now arrives as a
    # tz-aware datetime.datetime (psycopg2 RealDictCursor on a
    # timestamptz column), not the ISO string the old Supabase/
    # PostgREST client returned. pd.Timestamp(..., tz="UTC") raises if
    # the input is already tz-aware, so localize only when naive.
    if scan_time is not None:
        scan_time = pd.Timestamp(scan_time)
        scan_time = scan_time.tz_localize("UTC") if scan_time.tzinfo is None else scan_time.tz_convert("UTC")
    else:
        scan_time = pd.Timestamp.now(tz="UTC")

    def _esc_attr(s):
        # [2026-08-10] Minimal HTML-attribute escape for values (like
        # blocked_reason) that originate from backend logic rather than
        # a closed set of known strings, before dropping them into a
        # title="..." attribute below.
        import html as _html
        return _html.escape(str(s), quote=True)

    def _fmt_money(v):
        return f"₹{v:,.2f}" if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_num(v, decimals=0):
        return f"{v:,.{decimals}f}" if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_text(v):
        return v if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_score(v):
        return f"{v:.0f}" if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_entry_zone(v):
        # entry_zone is a (low, high) tuple/list; JSON round-trips it as
        # a 2-element list.
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        try:
            lo, hi = v[0], v[1]
            if lo is None or hi is None:
                return "—"
            return f"₹{lo:,.2f} – ₹{hi:,.2f}"
        except Exception:
            return "—"

    def _confidence_style(score):
        if score is None or (isinstance(score, float) and pd.isna(score)):
            return ("#8b949e", "⚪")
        if score >= 75:
            return ("#3fb950", "🟢")
        if score >= 55:
            return ("#58a6ff", "🔵")
        if score >= 35:
            return ("#d29922", "🟡")
        return ("#8b949e", "⚪")

    def _fmt_pct_chg(v):
        # Colored +/- % — used here for the option contract's OWN %Chg
        # (premium vs its prior close), not the underlying's.
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return '<span style="color:var(--muted)">—</span>'
        color = "#3fb950" if v >= 0 else "#f85149"
        return f'<span style="color:{color};font-weight:600;">{"+" if v >= 0 else ""}{v:.2f}%</span>'

    def _fmt_current_premium(row):
        # "₹123.45 (+2.10%)" — current premium with the contract's own
        # %Chg vs its previous close folded in, 2026-07-31.
        cur = row.get("current_premium")
        if cur in (None, "") or pd.isna(cur):
            return "—"
        pct = row.get("premium_change_pct")
        return f'{_fmt_money(cur)} {_fmt_pct_chg(pct)}'

    def _fmt_drift(row):
        # Drift % — how far the live premium has moved from the ONE
        # saved entry locked the first time this contract was seen
        # (utils.dore_options_persistence), not from this tick's own
        # primary premium. "—" until a locked entry/Supabase connection
        # exists (fail-soft, see enrich_trade_plans_with_persistence).
        entry = row.get("entry_locked")
        drift = row.get("drift_pct")
        if entry in (None, "") or pd.isna(entry):
            # [2026-08-18] Same-symbol/direction duplicates are no longer
            # a case that reaches this row at all — a second setup on a
            # stock that already has an open plan is dropped in
            # enrich_trade_plans_with_persistence() before it's ever
            # returned, so there's nothing here to explain for that case
            # anymore. entry_locked can still be None for two other
            # reasons though: the row is fresh/below MIN_CONFIDENCE_TO_
            # TRACK (nothing to explain — plain "—"), or it cleared that
            # floor but the portfolio cap or the pre-breakout guard is
            # holding it back (blocked_reason set — shown as a tooltip).
            reason = row.get("blocked_reason")
            if reason:
                return (f'<span style="color:var(--muted);cursor:help;" '
                        f'title="{_esc_attr(str(reason))}">— ⓘ</span>')
            return '<span style="color:var(--muted)">—</span>'
        entry_html = f'<div style="color:var(--muted);font-size:11px;">Entry {_fmt_money(entry)}</div>'
        return f'{_fmt_pct_chg(drift)}{entry_html}'

    def _fmt_plan_status(row):
        # 2026-08-08: "Plan" column trimmed down to just the time (no
        # date) — moved next to Confidence, so it reads as a quick
        # "what time did this get picked up" glance rather than a full
        # status badge. Rendered in the normal text color (not muted)
        # since it sits right next to Confidence now and should be easy
        # to read at a glance, not treated as secondary metadata.
        #
        # 2026-08-07: a row with no plan_status_label is NOT necessarily
        # "unknown" — it's usually just a fresh/unlocked candidate below
        # MIN_CONFIDENCE_TO_ACTIVATE that never got a persisted Active
        # Plan (see enrich_trade_plans_with_persistence's fail-soft path
        # in utils.dore_options_persistence — this is the SAME shape a
        # total persistence outage produces, so this function genuinely
        # can't tell the two cases apart from the row alone; either way,
        # this cycle's scan_time is still an accurate "last seen" for
        # the row). Shown lighter/un-bolded to read as "seen this cycle,
        # not (yet) a locked plan" rather than a tracked Plan's own time.
        label = row.get("plan_status_label")
        if label in (None, "") or (isinstance(label, float) and pd.isna(label)):
            # Match _to_ist_display()'s convention (utils/dore_options_persistence.py)
            # — every other timestamp in this table is IST, not UTC.
            ts = scan_time.tz_convert("Asia/Kolkata").strftime("%H:%M")
            return f'<span style="color:var(--muted);font-size:12px;">{ts}</span>'
        import re
        m = re.search(r"since\s+(?:\d{4}-\d{2}-\d{2}\s+)?(\d{1,2}:\d{2})\)\s*$", str(label))
        if m:
            ts = m.group(1)
        else:
            m2 = re.search(r"since\s+(.+?)\)\s*$", str(label))
            ts = m2.group(1) if m2 else str(label)
        return f'<span style="color:var(--text);font-weight:600;font-size:12px;">{ts}</span>'

    def _fmt_source(row):
        # [2026-08-08, SG request] "PB" (Pre-Breakout squeeze-release
        # exemption) vs "LS" (ordinary Live Scanner ranking) — see
        # utils.dore_options_engine.OptionTradePlan.source's docstring.
        src = row.get("source")
        if src == "PB":
            return ('<span style="color:#d29922;font-weight:700;font-size:11px;'
                    'background:rgba(210,153,34,0.12);border:1px solid rgba(210,153,34,0.3);'
                    'border-radius:4px;padding:1px 6px;" title="Pre-Breakout squeeze-release">PB</span>')
        if src == "LS":
            return ('<span style="color:#58a6ff;font-weight:700;font-size:11px;'
                    'background:rgba(88,166,255,0.10);border:1px solid rgba(88,166,255,0.28);'
                    'border-radius:4px;padding:1px 6px;" title="Live Scanner">LS</span>')
        return '<span style="color:var(--muted)">—</span>'

    # [2026-08-10, SG request] Raised from 65 -> 70 to match
    # MIN_CONFIDENCE_TO_ACTIVATE (utils/dore_options_persistence.py) —
    # user didn't want the table filled with sub-70 candidates that
    # can never mint a locked Active Plan anyway (see MIN_CONFIDENCE_
    # TO_ACTIVATE gate in enrich_trade_plans_with_persistence). Rows
    # below 70 are still ranked/scored internally, just not surfaced
    # here.
    #
    # [2026-09-09, SG request] Index rows (NIFTY/BANKNIFTY/SENSEX) use
    # MIN_CONFIDENCE_TO_TRACK_INDEX (50) instead of the flat 70 —
    # matching the same index-specific mint floor
    # _min_confidence_to_track() now applies in dore_options_persistence
    # (see that constant's docstring for why). Showing this table
    # filtered at 70 for indices while the mint gate underneath had
    # already dropped to 50 would hide exactly the rows that are now
    # trackable — same bug shape as the display floor silently
    # disagreeing with the mint floor before 2026-08-10 raised it to
    # match in the first place.
    if "confidence_score" in df.columns:
        # [Audit 2026-10-27] Same track_floor() the persistence layer mints
        # with, including the DTE-bucketed stock floors (80 at 0-2 DTE, 78 at
        # 3-5 DTE) -- the old flat 65/50 showed rows that could never track.
        from utils.dore_options_engine import track_floor
        conf = pd.to_numeric(df["confidence_score"], errors="coerce")
        _sym = df["symbol"] if "symbol" in df.columns else pd.Series("", index=df.index)
        _dte = pd.to_numeric(df["dte"], errors="coerce") if "dte" in df.columns else pd.Series(float("nan"), index=df.index)
        floor = pd.Series(
            [track_floor(str(s or ""), None if pd.isna(d) else int(d)) for s, d in zip(_sym, _dte)],
            index=df.index, dtype="float64",
        )
        df = df[conf >= floor]

    # [2026-09-09, SG request] "Allow only BUY NOW" — confidence_score
    # alone only says a candidate CLEARED the technical bar; it says
    # nothing about whether NOW is actually the moment to enter. That's
    # what entry_trigger_status carries (utils/dore_live_state.py's
    # _entry_trigger_status): "Triggered" means the current live premium
    # is inside the plan's own entry_zone right now; "Waiting" means the
    # setup qualified but price hasn't reached the entry zone yet — i.e.
    # exactly the gap between "well-scored" and "actually enterable now"
    # that was letting Waiting rows sit in this table indistinguishable
    # from Triggered ones. Only present on rows sourced from the
    # "dore_live_state" (Stage 2) snapshot — rows still on the raw
    # "dore_technical_plans" fallback (Stage 2 hasn't ticked yet this
    # session) have no entry_trigger_status at all, and are kept as-is
    # rather than filtered out on missing data.
    if "entry_trigger_status" in df.columns:
        trig = df["entry_trigger_status"]
        df = df[trig.isna() | (trig == "") | (trig == "Triggered")]

    # [2026-08-08, SG request] Today-only — a row whose Plan was locked
    # on a previous day (and just happens to still be OPEN) is carryover,
    # not something this cycle's scan actually produced. Rows with no
    # persisted plan at all are still kept: those ARE this cycle's fresh
    # output, they just haven't been promoted to a locked entry yet.
    # IST day boundary, matching utils.dore_options_persistence._today_str.
    from datetime import timedelta
    today_ist = (datetime.utcnow() + timedelta(hours=5, minutes=30)).date().isoformat()
    if "plan_created_date" in df.columns:
        created = df["plan_created_date"].astype(str)
        df = df[(created == "") | (created == "None") | (created == "nan") | (created == today_ist)]

    # [2026-09-17, SG request] Locked-out entirely, not just same-day —
    # "these aren't today's, stalled ones are rendering the premium
    # value". The Today-only filter above only ever catches carryover
    # from a PREVIOUS day; it does nothing about a plan minted earlier
    # THIS SAME day that's still open. And almost everything that
    # clears the confidence floor mints immediately (MIN_CONFIDENCE_TO_
    # ACTIVATE == the same floor filtered above), so most Live Scan rows
    # were, in practice, sitting here for hours -- live premium ticking
    # against a frozen (mint-time) entry zone/targets, decaying hard
    # (-46%, -75%...), looking like a fresh "Live Scan" pick when it's
    # actually an already-committed position that belongs to Active
    # Plans and nowhere else. Nothing is hidden overall -- every row
    # dropped here is still fully visible, with the same live premium,
    # in the Active Plans tab; this just stops the same info rendering
    # in both places under two different framings. A locked row is any
    # row with a plan_status_label (see _fmt_plan_status above) --
    # unlocked/fresh candidates (no persisted plan yet) are the only
    # ones this table shows now. Expect this table to be sparse most
    # of the time as a direct, accepted consequence -- confirmed with
    # SG rather than assumed, given how much it shrinks the table.
    if "plan_status_label" in df.columns:
        label = df["plan_status_label"]
        df = df[label.isna() | (label.astype(str).isin(["", "None", "nan"]))]

    # [2026-08-10, SG request] Most recent Plan time first — this is now
    # the PRIMARY sort key, with confidence_score only as the tiebreaker
    # for same-timestamp rows. Previously confidence_score was primary
    # and recency was just the tiebreaker, which meant the Plan column
    # visibly bounced around out of time order (e.g. a 71-confidence
    # 11:04 row could rank above a 72-confidence 00:01 row). See
    # plan_created_at / scan_time fallback notes below — unchanged.
    #
    # 2026-08-08, SG request: (superseded) Highest-confidence candidates
    # first. plan_created_at only exists for rows that cleared
    # MIN_CONFIDENCE_TO_ACTIVATE and got a locked Active Plan (see
    # enrich_trade_plans_with_persistence in utils/dore_options_persistence.py);
    # a row with none is, by definition, unlocked fresh output from THIS
    # cycle — timestamped with scan_time (the snapshot's own created_at,
    # passed in by the caller) rather than render-time now(), so it
    # doesn't drift on every page refresh within the same still-current
    # cycle.
    if "confidence_score" in df.columns:
        # [2026-08-08 fix] df.get("plan_created_at") returns a Series when
        # the column exists, but bare None when it's absent entirely — and
        # every row from the dore_technical_plans fallback (unlocked, no
        # Active Plan yet — see comment above) has NO plan_created_at
        # column at all, not just NaN values in one. pd.to_datetime(None,
        # ...) then returns a scalar NaT, which has no .fillna() method,
        # crashing here. Most commonly hit when dore_live_state is empty
        # (e.g. right after a manual clear, or before its first 60s tick)
        # and every candidate falls back to unlocked technical-plan rows.
        if "plan_created_at" in df.columns:
            sort_time = pd.to_datetime(df["plan_created_at"], errors="coerce", utc=True)
        else:
            sort_time = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
        scan_time_ts = pd.to_datetime(scan_time, errors="coerce", utc=True)
        sort_time = sort_time.fillna(scan_time_ts)
        df = df.assign(_sort_time=sort_time)
        df = df.sort_values(["_sort_time", "confidence_score"], ascending=[False, False], kind="stable")
        df = df.drop(columns=["_sort_time"])

    if df.empty:
        return ('<div style="color:var(--muted);padding:8px;">No unlocked candidates are above their tracking '
                'confidence floor (65 stocks, 50 indices, 78-80 for stocks within 5 days of expiry) and '
                'Triggered (entry zone reached) right now. Plans already minted are in Active Plans.</div>')

    def _fmt_trigger(row):
        status = row.get("entry_trigger_status")
        if status in (None, "") or (isinstance(status, float) and pd.isna(status)):
            return '<span style="color:var(--muted);font-size:12px;">—</span>'
        return ('<span style="color:#3fb950;font-weight:700;font-size:12px;">🟢 Triggered</span>'
                if status == "Triggered" else
                '<span style="color:#d29922;font-weight:600;font-size:12px;">⏳ Waiting</span>')

    # [2026-09-15, SG request] Surface the IV/skew-shift Phase 1 fields
    # (utils/iv_intraday_store.py — see handoff_dore_iv_skew_phase1.md)
    # in the Live Scan table. Display-only: purely renders ce_iv/pe_iv
    # and skew_trend_vs_open, does not read into any filter/sort/gate —
    # Phase 1's non-gating constraint is unaffected by this.
    _TREND_BADGE = {
        "TOWARD_FLAT":   ("↘", "#58a6ff"),
        "AWAY_FROM_FLAT": ("↗", "#d29922"),
        "INVERTED":      ("⇅", "#f85149"),
        "STABLE":        ("→", "#8b949e"),
        "OPENED_FLAT":   ("·", "#8b949e"),
    }

    def _fmt_iv_skew(row):
        direction = row.get("direction")
        ce_iv, pe_iv = row.get("ce_iv"), row.get("pe_iv")
        iv = ce_iv if direction == "CE" else pe_iv if direction == "PE" else None
        if iv in (None, "") or pd.isna(iv):
            return '<span style="color:var(--muted);font-size:12px;">—</span>'
        trend = row.get("skew_trend_vs_open")
        glyph, color = _TREND_BADGE.get(trend, ("", "var(--muted)"))
        delta = row.get("skew_delta_since_open")
        delta_txt = f" {glyph} {delta:+.1f}pp" if delta not in (None, "") and pd.notna(delta) and glyph else ""
        return (f'<span style="font-size:12px;">{iv:.1f}'
                f'<span style="color:{color};font-weight:600;">{delta_txt}</span></span>')

    # [2026-09-16, SG request] OptionTradePlan.reasons (Stage 6/7's
    # premium + OI/liquidity validation notes -- includes the PCR
    # supports/CONFLICTS/neutral-to-mixed line fixed above) already
    # flows live into this table's row data (dore_technical_plans/
    # dore_live_state's schema-flexible JSON snapshot), but was never
    # rendered anywhere -- a real conflict like a PCR that clears the
    # opposite direction's own threshold was previously invisible
    # without reading source. A ⚠ badge (hover for the full reasons
    # list) surfaces it without dedicating a wide column to prose.
    def _fmt_notes(row):
        reasons = row.get("reasons")
        if reasons is None or (isinstance(reasons, float) and pd.isna(reasons)):
            return '<span style="color:var(--muted);font-size:12px;">—</span>'
        if not isinstance(reasons, (list, tuple)):
            return '<span style="color:var(--muted);font-size:12px;">—</span>'
        has_conflict = any("CONFLICTS" in str(r) for r in reasons)
        tooltip = html.escape(" | ".join(str(r) for r in reasons))
        if has_conflict:
            return (f'<span title="{tooltip}" style="cursor:help;color:#f85149;'
                     f'font-weight:700;font-size:13px;">⚠ Conflict</span>')
        if not reasons:
            return '<span style="color:var(--muted);font-size:12px;">—</span>'
        return f'<span title="{tooltip}" style="cursor:help;color:var(--muted);font-size:12px;">ⓘ notes</span>'

    def _fmt_blast_badge(row):
        # Gamma-blast read (utils/dore_gamma_blast.py) -- OBSERVATION ONLY.
        # BLAST = convexity, a likely large move and affordable decay line
        # up on the primary strike; WATCH = most of it does. Hover for the
        # score and why. Nothing here changes a plan or its ranking.
        gb = row.get("gamma_blast")
        if not isinstance(gb, dict) or gb.get("level") not in ("BLAST", "WATCH"):
            return ""
        i = gb.get("inputs") or {}
        tip = [f"Gamma blast {gb.get('level')} - score {gb.get('score')}"]
        if i.get("days_left") is not None:
            tip.append(f"{i['days_left']}d to expiry")
        if i.get("fav_pct") is not None:
            tip.append(f"+{i['fav_pct']}% on a 1-sigma move")
        if i.get("stall_pct") is not None:
            tip.append(f"{i['stall_pct']}% if it stalls")
        if gb.get("capped_by"):
            tip.append(f"capped: {gb['capped_by']}")
        if "total_loss_if_stalls" in (gb.get("risk_flags") or []):
            tip.append("RISK: total loss if the underlying stalls")
        tip.append("observation only - not part of the score")
        tooltip = html.escape(" | ".join(tip))
        if gb.get("level") == "BLAST":
            _risk = " \u26a0" if "total_loss_if_stalls" in (gb.get("risk_flags") or []) else ""
            return (f'<span title="{tooltip}" style="cursor:help;color:#d29922;font-weight:700;'
                    f'font-size:13px;margin-right:6px;white-space:nowrap;">'
                    f'\u26a1 BLAST {_fmt_score(gb.get("score"))}{_risk}</span>')
        return (f'<span title="{tooltip}" style="cursor:help;color:var(--muted);font-size:12px;'
                f'margin-right:6px;white-space:nowrap;">\u26a1 watch {_fmt_score(gb.get("score"))}</span>')

    def _fmt_sector(r) -> str:
        """[2026-12-08] Sector strength (Sectors-page RotationStrength) and the confidence points it added.
        '--' when unavailable (plan loaded from the DB, sector too small, or the feature is off)."""
        import html as _html
        sec, stren = r.get("sector"), r.get("sector_strength")
        rot = r.get("sector_rotation")
        if sec and isinstance(rot, str) and rot:
            adj = float(r.get("sector_adj") or 0.0)
            col = "#3fb950" if adj > 0 else "#f85149" if adj < 0 else "var(--muted)"
            return (f'<span style="white-space:nowrap;">{_html.escape(str(sec))} '
                    f'<span style="color:{col};font-weight:700;">{_html.escape(rot)}</span>'
                    + (f' <span style="color:var(--muted);font-size:11px;">({adj:+.1f})</span>' if adj else "")
                    + '</span>')
        if not sec or stren is None or pd.isna(stren):
            return '<span style="color:var(--muted);">--</span>'
        stren = float(stren)
        adj = r.get("sector_adj")
        adj = 0.0 if adj is None or pd.isna(adj) else float(adj)
        col = "#3fb950" if stren >= 60 else "#d29922" if stren >= 40 else "#f85149"
        arrow = {"Rotating In": "\u2191", "Rotating Out": "\u2193"}.get(str(r.get("sector_direction") or ""), "")
        tip = _html.escape(f"{sec}: sector strength {stren:.0f}/100 {r.get('sector_direction') or ''}".strip()
                           + f" | confidence {adj:+.1f} pts")
        adj_txt = f' <span style="color:var(--muted);font-size:11px;">({adj:+.1f})</span>' if adj else ""
        return (f'<span title="{tip}" style="cursor:help;white-space:nowrap;">{_html.escape(str(sec))} '
                f'<span style="color:{col};font-weight:700;">{stren:.0f}{arrow}</span>{adj_txt}</span>')

    headers = ["Symbol", "Direction", "Source", "Sector", "Primary Strike", "Confidence", "Trigger", "IV", "Notes", "Plan",
               "Current Premium", "Entry Zone", "Stop Loss", "Target 1", "Target 2", "Saved Entry / Drift %",
               "POP %", "Expiry", "DTE"]

    rows_html = []
    for _, r in df.iterrows():
        conf = r.get("confidence_score")
        conf_color, conf_dot = _confidence_style(conf)
        direction = r.get("direction", "")
        dir_color = "#3fb950" if direction == "CE" else "#f85149" if direction == "PE" else "#8b949e"

        primary = r.get("primary") or {}
        if not isinstance(primary, dict):
            primary = {}
        strike = primary.get("strike")
        strike_label = f"{_fmt_text(direction)} {_fmt_num(strike)}".strip() if strike not in (None, "") else "—"
        strike_disp = _tv_option_link(r.get("symbol", ""), direction, strike, r.get("expiry", ""), label=strike_label)

        cells = [
            f'<td style="font-weight:700;">{_tv_link(r.get("symbol", "—"))}</td>',
            f'<td style="color:{dir_color};font-weight:700;">{_fmt_text(direction)}</td>',
            f'<td>{_fmt_source(r)}</td>',
            f'<td>{_fmt_sector(r)}</td>',
            f'<td style="font-weight:700;">{strike_disp}</td>',
            f'<td style="white-space:nowrap;"><span style="color:{conf_color};font-weight:700;">'
            f'{conf_dot} {_fmt_score(conf)}</span></td>',
            f'<td>{_fmt_trigger(r)}</td>',
            f'<td>{_fmt_iv_skew(r)}</td>',
            f'<td>{_fmt_blast_badge(r)}{_fmt_notes(r)}</td>',
            f'<td>{_fmt_plan_status(r)}</td>',
            f'<td>{_fmt_current_premium(r)}</td>',
            f'<td>{_fmt_entry_zone(r.get("entry_zone"))}</td>',
            f'<td>{_fmt_money(r.get("stop_loss"))}</td>',
            f'<td>{_fmt_money(r.get("target1"))}</td>',
            f'<td>{_fmt_money(r.get("target2"))}</td>',
            f'<td>{_fmt_drift(r)}</td>',
            f'<td>{_fmt_score(r.get("probability_of_profit"))}</td>',
            f'<td>{_fmt_text(r.get("expiry"))}</td>',
            f'<td>{_fmt_num(r.get("dte"))}</td>',
        ]
        rows_html.append(
            f'<tr style="background:{conf_color}14;border-left:3px solid {conf_color};">'
            + "".join(cells) + "</tr>"
        )

    header_html = "".join(
        f'<th style="text-align:left;padding:6px 10px;color:var(--muted);'
        f'font-size:11px;text-transform:uppercase;white-space:nowrap;">{h}</th>'
        for h in headers
    )
    return (
        '<div style="overflow-x:auto;">'
        '<table style="width:100%;border-collapse:collapse;font-size:13px;">'
        f'<thead><tr>{header_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table></div>'
        '<style>'
        'table td{padding:6px 10px;color:var(--text);border-bottom:1px solid rgba(255,255,255,0.05);white-space:nowrap;}'
        '.tv-link{color:inherit;text-decoration:none;border-bottom:1px dotted var(--muted);}'
        '.tv-link:hover{color:#58a6ff;border-bottom-color:#58a6ff;}'
        '</style>'
    )


def _fmt_blast_at_mint_html(row) -> str:
    """Gamma-blast read frozen at mint (utils/dore_gamma_blast.py) for the
    Active Plans / Closed tables. OBSERVATION ONLY. "--" = never evaluated
    (plan minted before the migration, or the detector didn't run);
    "none" = evaluated, no setup."""
    import html as _html
    lvl = row.get("gamma_blast_level_at_mint")
    if lvl not in ("BLAST", "WATCH", "NONE"):
        return ('<span style="color:var(--muted);cursor:help;" title="Not evaluated: the plan was minted '
                'before gamma-blast detection existed, or the detector did not run">--</span>')
    sc = row.get("gamma_blast_score_at_mint")
    sc_txt = "" if sc in (None, "") or pd.isna(sc) else f" {float(sc):.0f}"
    risk = row.get("gamma_blast_risk_at_mint") or ""
    tip = _html.escape(f"Gamma blast {lvl}{sc_txt} at mint"
                       + (" | RISK: total loss if the underlying stalls" if "total_loss_if_stalls" in str(risk) else "")
                       + " | observation only")
    if lvl == "BLAST":
        warn = " \u26a0" if "total_loss_if_stalls" in str(risk) else ""
        return (f'<span title="{tip}" style="cursor:help;color:#d29922;font-weight:700;'
                f'white-space:nowrap;">\u26a1 BLAST{sc_txt}{warn}</span>')
    if lvl == "WATCH":
        return (f'<span title="{tip}" style="cursor:help;color:var(--muted);white-space:nowrap;">'
                f'\u26a1 watch{sc_txt}</span>')
    # NONE = evaluated, no setup. Shown as "none" (score in the tooltip) so it
    # reads differently from "--" (never evaluated, above).
    return f'<span title="{tip}" style="cursor:help;color:var(--muted);">none</span>'


# [2026-11-04, SG request] Strike Status = where the plan is in its lifecycle:
# ACTIVE (entry triggered, trade open), ENTRY (entry conditions are ready / the
# premium is in the entry zone), WAITING (valid plan, not at entry yet).
# TRACKED (instant-of-mint candidate) is not shown in this table.
_STRIKE_STATUS_ORDER = {"ACTIVE": 0, "ENTRY": 1, "WAITING": 2, "TRACKED": 3}
_STRIKE_STATUS_BY_PLAN_STATUS = {
    "ACTIVE": "ACTIVE", "OPEN": "ACTIVE",
    "ENTRY_READY": "ENTRY", "IN_ENTRY_ZONE": "ENTRY",
    "WAITING_FOR_ENTRY": "WAITING",
    "TRACKED": "TRACKED",       # only ever shown in the "Pre-entry plans" panel, never the main table
}
_STRIKE_STATUS_STYLE = {
    "ACTIVE":  ("#3fb950", "Entry triggered; the trade is open."),
    "ENTRY":   ("#d29922", "Entry conditions are ready (or the premium is in the entry zone); entry has not been locked yet."),
    "WAITING": ("#8b949e", "Valid plan still waiting: premium is outside the entry zone, or this cycle's scan did not reproduce it."),
    "TRACKED": ("#6e7681", "Candidate seen by the scan; not yet evaluated for entry."),
}


def _strike_status(plan_status):
    """ACTIVE / ENTRY / WAITING / TRACKED for an open DORE plan status, or None for
    anything else (CLOSED, unknown). The MAIN table lists only ACTIVE plans
    (see _dore_row_listed); the rest appear in the Pre-entry panel."""
    return _STRIKE_STATUS_BY_PLAN_STATUS.get(str(getattr(plan_status, "value", plan_status) or "").upper().strip())


def _dore_row_listed(row) -> bool:
    """Which plans the primary DORE table lists: ACTIVE (entered) plans, plus -- only when
    primary_table_show_entry_recommendations is switched on -- HIGH-CONVICTION ENTRY recommendations.
    [2026-12-01, SG request: "pre-entry - not required"] The switch is OFF by default, so the table
    is ACTIVE plans only and the Pre-entry panel is gone. Pre-entry plans still exist in the database
    (a plan has to be tracked before it can enter); they are just not shown."""
    stt = _strike_status(row.get("status"))
    if stt == "ACTIVE":
        return True
    if stt == "ENTRY":
        from utils.dore_options_persistence import is_high_conviction_entry
        return is_high_conviction_entry(row)      # False unless the switch is on
    return False


def _dore_entry_time_key(row):
    """Sort key for 'latest entry first': the plan's entry_triggered_at as a UTC timestamp
    (negated so the newest sorts first). Rows with no / unparsable entry time sort last."""
    raw = row.get("entry_triggered_at")
    try:
        ts = pd.to_datetime(raw, utc=True, errors="coerce") if raw not in (None, "") else pd.NaT
    except Exception:
        ts = pd.NaT
    if pd.isna(ts):
        return (1, 0.0)
    return (0, -ts.timestamp())


def _dore_sort_latest_entry(rows):
    """Rows ordered by entry time, newest first (stable for ties; no-entry-time rows last)."""
    return sorted(rows, key=_dore_entry_time_key)


# [2026-11-26, SG request] The portfolio cap was removed, so the number of ACTIVE plans is no longer
# bounded at 10. The main table keeps its size: it shows the 10 most recent entries and anything
# beyond that goes into a collapsed "More active plans" panel (every open position stays visible).
DORE_ACTIVE_TABLE_MAX_ROWS = 10


def _dore_split_overflow(rows, limit=DORE_ACTIVE_TABLE_MAX_ROWS):
    """(shown, overflow): the first `limit` rows (callers pass them newest-entry-first) and the
    rest. A falsy / non-positive limit shows everything."""
    rows = list(rows)
    try:
        n = int(limit)
    except (TypeError, ValueError):
        return rows, []
    if n <= 0 or len(rows) <= n:
        return rows, []
    return rows[:n], rows[n:]


def _dore_primary_rows(rows, limit=None):
    """[2026-12-01, SG request] (entry_rows, active_shown, active_overflow) for the primary table.
    `rows` are the listed rows (_dore_row_listed). ENTRY recommendations come first, highest
    conviction first (they have no entry time; they are what you act on); ACTIVE plans follow, latest
    ENTRY TIME first. The 10-row cap applies to ACTIVE plans ONLY -- recommendations are already
    limited by the conviction bar, and an entered position must never be pushed out of view by one."""
    entry = [r for r in rows if _strike_status(r.get("status")) == "ENTRY"]
    active = [r for r in rows if _strike_status(r.get("status")) == "ACTIVE"]

    def _conf(r):
        try:
            v = float(r.get("confidence_at_entry"))
            return v if v == v else 0.0
        except (TypeError, ValueError):
            return 0.0
    entry.sort(key=lambda r: (-_conf(r), str(r.get("symbol") or "")))
    shown, overflow = _dore_split_overflow(_dore_sort_latest_entry(active),
                                           DORE_ACTIVE_TABLE_MAX_ROWS if limit is None else limit)
    return entry, shown, overflow


def _dore_split_rows(rows):
    """(listed, pre_entry): `listed` are the rows the primary table shows (_dore_row_listed:
    ACTIVE + high-conviction ENTRY); `pre_entry` is every other OPEN plan (the remaining ENTRY,
    WAITING, TRACKED), ordered ENTRY, WAITING, TRACKED, so nothing open silently disappears."""
    listed = [r for r in rows if _dore_row_listed(r)]
    pre = [r for r in rows if not _dore_row_listed(r) and _strike_status(r.get("status"))]
    pre.sort(key=lambda r: _STRIKE_STATUS_ORDER[_strike_status(r.get("status"))])
    return listed, pre


def _expected_price_view(row):
    """The stock TARGET the plan's expected move points to, in the plan's
    direction -- CE: spot + move (above), PE: spot - move (below) -- with the
    move and a SIGNED percentage that match that price by construction
    (pct = (price - spot) / spot). Returns a dict (price, spot, em, pct, up,
    approx) or None when it cannot be stated.

    Plans minted before expected_price_at_mint existed have no stored price,
    but the move (2 dp) and its percentage of spot (3 dp, numeric(8,3)) are
    stored, so spot = move / (pct/100) is recoverable to well under 0.1% --
    about +/-₹0.2 on the dearest stock. Those rows are returned with
    approx=True (price rounded to the 0.05 tick) so the UI can say so,
    instead of falling back to a direction-less +/- band."""
    def _n(v):
        try:
            if v is None or v == "" or isinstance(v, bool):
                return None
            f = float(v)
            return f if (f == f and abs(f) != float("inf")) else None
        except (TypeError, ValueError):
            return None
    em, pct, price = _n(row.get("expected_move_at_mint")), _n(row.get("expected_move_pct_at_mint")), \
        _n(row.get("expected_price_at_mint"))
    direction = row.get("direction")
    if em is None or em <= 0 or direction not in ("CE", "PE"):
        return None
    up = direction == "CE"
    approx = False
    if price is not None:
        spot = price - em if up else price + em
    elif pct is not None and pct > 0:
        spot = em / (pct / 100.0)
        price = round((spot + em if up else spot - em) / 0.05) * 0.05
        approx = True
    else:
        return None
    if spot <= 0:
        return None
    # pct is always re-derived from the displayed price, so price and % can never disagree
    return {"price": price, "spot": spot, "em": em,
            "pct": (price - spot) / spot * 100.0, "up": up, "approx": approx}


@st.cache_data(ttl=30, show_spinner=False)
def _dore_underlying_quotes(symbols: tuple) -> dict:
    """[2026-12-14, SG request] {SYMBOL: {"cmp", "pct_chg"}} for the Active Plans table: one batched
    Upstox full-quote call for the stocks (net_change gives the day % vs previous close) plus one
    quote per index, at CRITICAL priority and cached 30 s, so a page render costs at most a few
    calls per 30 s. Fail-soft: a symbol that cannot be quoted is simply absent (the cells show a
    dash). Deliberately no yfinance fallback -- that is the rate-limited path."""
    out: dict = {}
    try:
        from utils.upstox_budget import critical
        from utils.upstox_client import (_auth_headers, _fetch_quotes_batch, fetch_index_quote,
                                         resolve_instrument_key)
        if _auth_headers() is None:      # no Upstox token: nothing to call (and no instrument-master download)
            return out
        idx = {"NIFTY", "SENSEX", "BANKNIFTY"}
        with critical():
            for sym in symbols:
                if sym in idx:
                    q = fetch_index_quote(sym) or {}
                    px = q.get("price")
                    if px:
                        out[sym] = {"cmp": float(px), "pct_chg": q.get("pct_chg")}
            ikeys = {s: resolve_instrument_key(s) for s in symbols if s not in idx}
            ikeys = {s: k for s, k in ikeys.items() if k}
            if ikeys:
                rows = _fetch_quotes_batch(list(ikeys.values())) or {}
                k2s = {k: s for s, k in ikeys.items()}
                for k, row in rows.items():
                    sym = k2s.get(k)
                    last = row.get("last_price")
                    if not sym or not last:
                        continue
                    nc = row.get("net_change")
                    prev = (float(last) - float(nc)) if nc is not None else None
                    out[sym] = {"cmp": float(last),
                                "pct_chg": round(float(nc) / prev * 100.0, 2) if prev else None}
    except Exception:
        logger.exception("[scanner] Active Plans underlying quotes failed (non-fatal; cells show a dash)")
    return out


def _dore_live_zone_pcr_map(max_age_secs: int = 300) -> dict:
    """{(symbol, direction, strike, expiry): live strike PCR} from the already-cached dore_live_state
    snapshot. Rows older than max_age_secs are left out. Never raises."""
    out: dict = {}
    try:
        from utils.scan_state import load_snapshot_payload_cached
        snap = load_snapshot_payload_cached("dore_live_state") or {}
        now = datetime.now(timezone.utc)
        for r in (snap.get("payload") or {}).get("live_state") or []:
            try:
                v = r.get("live_zone_pcr")
                at = datetime.fromisoformat(str(r.get("last_refresh_timestamp")).replace("Z", "+00:00"))
                if v is None or pd.isna(v) or (now - at).total_seconds() > max_age_secs:
                    continue
                key = (r.get("symbol"), r.get("direction"),
                       round(float((r.get("primary") or {}).get("strike")), 1), str(r.get("expiry")))
                out[key] = float(v)
            except Exception:
                continue
    except Exception:
        logger.exception("[scanner] live strike PCR unavailable (non-fatal)")
    return out


def _dore_options_active_plans_table_html(df: pd.DataFrame) -> str:
    """[2026-08-01] DORE Options Engine — Active Plans tab. Renders every
    currently-OPEN DoreOptionsPlan (utils.dore_options_persistence.
    active_plan_rows() output), independent of whether this cycle's live
    scan reproduced the contract — see that function's docstring for why
    Last Known Premium/P&L here are "last known" (as of Last Seen) rather
    than freshly fetched. P&L is entry_locked vs last_premium — the same
    long-premium-position math as last_drift_pct, just also shown in ₹
    alongside the %.

    Column set is deliberately narrower than
    _dore_options_plan_table_html's live table: there's no qualification/
    conviction/entry-quality/regime breakdown here because those are
    THIS cycle's live scoring, not something a persisted plan carries —
    a plan can be Active for days after the underlying stops qualifying
    at all, same as the equity Active Plans tab's Original vs Current
    Recommendation split.
    """
    def _fmt_money(v):
        return f"₹{v:,.2f}" if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_text(v):
        return v if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_pct_chg(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return '<span style="color:var(--muted)">—</span>'
        color = "#3fb950" if v >= 0 else "#f85149"
        return f'<span style="color:{color};font-weight:600;">{"+" if v >= 0 else ""}{v:.2f}%</span>'

    def _fmt_last_premium(row):
        cur = row.get("last_premium")
        if cur in (None, "") or pd.isna(cur):
            return '<span style="color:var(--muted)">—</span>'
        return _fmt_money(cur)

    def _fmt_pnl(row):
        # Premium P&L for the locked long option position: last known
        # premium vs the ONE frozen entry_locked value — same numerator/
        # denominator as DoreOptionsPlan.last_drift_pct (utils.
        # dore_options_persistence._drift_pct), just also shown as an
        # absolute ₹-per-unit figure here rather than % alone. "—" until
        # this contract has been reproduced by a live cycle at least once
        # (last_premium is None on mint until then).
        cur = row.get("last_premium")
        entry = row.get("entry_locked")
        pct = row.get("last_drift_pct")
        if cur in (None, "") or pd.isna(cur) or entry in (None, "") or pd.isna(entry):
            return '<span style="color:var(--muted)">—</span>'
        # [2026-08] Post-Neon-migration: psycopg2 returns Postgres
        # numeric columns as decimal.Decimal, not the plain float the
        # old Supabase/PostgREST JSON client returned — Decimal-float
        # arithmetic raises TypeError, so cast both to float here.
        cur = float(cur)
        entry = float(entry)
        pnl_rupees = cur - entry
        color = "#3fb950" if pnl_rupees >= 0 else "#f85149"
        sign = "+" if pnl_rupees >= 0 else ""
        pct_html = _fmt_pct_chg(pct)
        return (f'<span style="color:{color};font-weight:700;">{sign}{_fmt_money(pnl_rupees)}</span> '
                f'{pct_html}')

    def _fmt_excursion(row, premium_key, pct_key):
        # [MFE/MAE tracking] Shared formatter for both MFE and MAE cells
        # — same Decimal/float-safety and "—" until first ACTIVE tick"
        # rules as _fmt_pnl above, just without the P&L sign convention
        # (an excursion premium is a level, not a gain/loss by itself;
        # the % alongside it already carries the color).
        val = row.get(premium_key)
        pct = row.get(pct_key)
        if val in (None, "") or pd.isna(val):
            return '<span style="color:var(--muted)">—</span>'
        pct_html = _fmt_pct_chg(pct) if pct is not None and not pd.isna(pct) else ""
        return f'{_fmt_money(val)} {pct_html}'.strip()

    def _fmt_last_seen(row):
        # [2026-08-08, SG request] Short TIME-only stamp (no date) — the
        # adjacent Days Active column already carries "how long ago" in
        # a much more scannable form, so the full "YYYY-MM-DD HH:MM"
        # here was redundant. last_seen_at is stored via _now_iso() =
        # datetime.now(timezone.utc).isoformat() (utils/dore_options_
        # persistence.py) — a genuine UTC timestamp — so this still
        # needs the same tz_convert(_IST) parsing as before, just a
        # narrower display format.
        ts = row.get("last_seen_at")
        if ts in (None, "") or pd.isna(ts):
            return '<span style="color:var(--muted)">Never reproduced</span>'
        try:
            ist_str = pd.to_datetime(ts).tz_convert(_IST).strftime("%H:%M")
        except Exception:
            ist_str = _fmt_text(ts)[11:16] or _fmt_text(ts)
        return f'<span style="color:var(--muted);font-size:11px;">{ist_str}</span>'

    def _f(v):
        """Float or None (handles None/NaN/Decimal/blank)."""
        try:
            if v is None or v == "" or (isinstance(v, float) and pd.isna(v)):
                return None
            return float(v)
        except (TypeError, ValueError):
            return None

    _DASH = '<span style="color:var(--muted)">—</span>'

    def _fmt_confidence(row):
        # [2026-10-28, SG request] confidence_at_entry = the plan's most
        # recent confidence_score (refreshed each fresh cycle while pre-
        # active, frozen at activation). Same bands as the Live Scan table.
        c = _f(row.get("confidence_at_entry"))
        if not c:                      # 0.0 is the dataclass default, i.e. never set
            return _DASH
        color, dot = (("#3fb950", "🟢") if c >= 75 else ("#58a6ff", "🔵") if c >= 55
                      else ("#d29922", "🟡") if c >= 35 else ("#8b949e", "⚪"))
        return f'<span style="color:{color};font-weight:700;white-space:nowrap;">{dot} {c:.0f}</span>'

    def _pre_mint_dash(what, row):
        # Blank because the plan predates the capture (nothing is recoverable),
        # versus blank because this plan's chain Greeks were unavailable at mint.
        if _f(row.get("expected_move_at_mint")) is None:
            tip = f"{what} was not recorded: this plan was minted before it was captured at mint."
        else:
            tip = f"{what} unavailable at mint (chain Greeks missing or failed the unit/validity checks)."
        return f'<span style="color:var(--muted);cursor:help;" title="{html.escape(tip)}">—</span>'

    def _plan_cal_days(row):
        """Calendar days from mint to expiry, or None."""
        try:
            d0 = datetime.fromisoformat(str(row.get("created_date"))[:10]).date()
            d1 = datetime.fromisoformat(str(row.get("expiry"))[:10]).date()
            n = (d1 - d0).days
            return n if n > 0 else None
        except Exception:
            return None

    def _fmt_expected_move(row):
        # The stock TARGET the expected move points to, in the plan's
        # direction (CE: above spot, PE: below), frozen at mint, with the
        # signed move and percentage underneath -- see _expected_price_view
        # (older rows get the price reconstructed from the stored move and
        # percentage, flagged "~").
        em = _f(row.get("expected_move_at_mint"))
        if em is None:
            return _pre_mint_dash("Expected move", row)
        view = _expected_price_view(row)
        src = row.get("expected_move_source_at_mint") or "ATR"
        days = _plan_cal_days(row)
        direction = row.get("direction")
        iv = _f(row.get("ce_iv_at_mint") if direction == "CE" else row.get("pe_iv_at_mint"))
        parts = []
        if view is not None:
            up, price, spot = view["up"], view["price"], view["spot"]
            sgn = "+" if up else "−"        # true minus, as everywhere else in this table
            color = "#3fb950" if up else "#f85149"
            other = spot - em if up else spot + em
            parts.append(
                f"Stock price the expected move points to in this plan's direction ({'above' if up else 'below'} spot): spot at mint "
                f"₹{spot:,.2f} {sgn} ₹{em:,.0f} = ₹{price:,.2f} ({sgn}{abs(view['pct']):.1f}%)"
                + (f", over the life to expiry ({days} days)" if days else ", over the life to expiry") + ". "
                f"The opposite side of the band is ₹{other:,.2f}. A 1-SD-style range, not a forecast.")
            if view["approx"]:
                parts.append("This plan was minted before the exact price was recorded; the target is "
                             "reconstructed from the stored move and percentage (good to about "
                             f"±₹0.2).")
            head = (f'<span style="color:{color};font-weight:600;">{"▲" if up else "▼"} '
                    f'{"~" if view["approx"] else ""}₹{price:,.2f}</span>'
                    f'<div style="font-size:11px;font-weight:400;color:var(--muted);">'
                    f'{sgn}₹{em:,.0f} ({sgn}{abs(view["pct"]):.1f}%)</div>')
        else:
            pct = _f(row.get("expected_move_pct_at_mint"))
            pct_txt = f" ({pct:.1f}%)" if pct is not None else ""
            parts.append(f"A ±₹{em:,.0f} band around spot at mint over the life to expiry"
                         + (f" ({days} days)" if days else "")
                         + ". This plan predates the exact price being recorded and its spot cannot be "
                           "recovered; not a forecast of direction.")
            head = f'±₹{em:,.0f}{pct_txt}'
        parts.append(f"Source: {src} (the engine takes the larger of the ATR-based and IV-based move).")
        if days:
            parts.append(f"Same basis over a 2-day hold: about ₹{em * (2.0 / days) ** 0.5:,.0f}.")
        pct_iv = _f(row.get("expected_move_pct_at_mint"))
        if iv and pct_iv:
            spot_est = em / (pct_iv / 100.0)
            parts.append(f"IV-implied 2-day move at {iv:.1f}% IV: about ₹{spot_est * iv / 100.0 * (2.0 / 365.0) ** 0.5:,.0f}.")
        return (f'<span style="white-space:nowrap;cursor:help;" title="{html.escape(" ".join(parts))}">'
                f'{head}</span>')

    def _fmt_strike_status(row):
        stt = _strike_status(row.get("status"))
        if stt is None:
            return _DASH
        color, tip = _STRIKE_STATUS_STYLE[stt]
        label = str(row.get("plan_status_label") or "")
        if label:
            tip = f"{tip} ({label})"
        return (f'<span style="color:{color};font-weight:700;cursor:help;white-space:nowrap;" '
                f'title="{html.escape(tip)}">{stt}</span>')

    def _fmt_theta(row):
        # ₹/day at mint. Withheld when the chain contradicted the configured
        # theta basis (theta_verified False) -- that is where theta_verified
        # is visible: hover any Theta cell.
        tv = row.get("greeks_theta_verified_at_mint")
        th = _f(row.get("greeks_theta_at_mint"))
        if tv is False:
            return ('<span style="color:#d29922;cursor:help;" title="Theta withheld: the feed\'s theta '
                    'time-basis contradicts greeks_theta_basis (theta_verified = False). Run '
                    'scripts/verify_upstox_greeks_units.py.">⚠ —</span>')
        if th is None:
            return _pre_mint_dash("Theta", row)
        state = {True: "verified (feed basis matches setting)", None: "not measurable at mint"}.get(tv, "unknown")
        return (f'<span style="cursor:help;" title="Theta in ₹ per day at mint. Basis check: {state}.">'
                f'{th:,.2f}</span>')

    def _fmt_gamma(row):
        g = _f(row.get("greeks_gamma_at_mint"))
        if g is None:
            return _pre_mint_dash("Gamma", row)
        return (f'<span style="cursor:help;" title="Gamma at mint: change in delta per ₹1 move in the underlying">'
                f'{g:.5f}</span>')

    if df.empty:
        return '<div style="color:var(--muted);padding:8px;">No open plans.</div>'

    def _fmt_iv(row):
        # [DORE table columns, options-buying UI request] Single "IV"
        # column reading whichever leg this plan's direction actually
        # trades — CE plans show ce_iv_at_mint, PE plans show
        # pe_iv_at_mint. Frozen-at-mint, same reasoning as
        # _fmt_pcr()/every other "_at_mint" field already on this table.
        direction = row.get("direction", "")
        iv = row.get("ce_iv_at_mint") if direction == "CE" else row.get("pe_iv_at_mint")
        if iv in (None, "") or pd.isna(iv):
            return '<span style="color:var(--muted)">—</span>'
        return f"{float(iv):.1f}%"

    live_pcr = _dore_live_zone_pcr_map()

    def _fmt_pcr(row):
        # STRIKE-level PCR only: put OI / call OI over the plan's strike +/- 2 strikes. Live value
        # from the 60s refresh; otherwise the at-mint value, muted. The chain-wide PCR is never
        # substituted. No bullish/bearish colour: not scored, and OTM call strikes read low.
        try:
            key = (row.get("symbol"), row.get("direction"), round(float(row.get("strike")), 1),
                   str(row.get("expiry")))
        except (TypeError, ValueError):
            key = None
        live = live_pcr.get(key)
        mint = row.get("zone_pcr_at_mint")
        mint = None if mint in (None, "") or pd.isna(mint) else float(mint)
        if live is not None:
            was = f"; {mint:.2f} at mint" if mint is not None else ""
            return (f'<span style="cursor:help;" title="Put OI / call OI, strike ±2 strikes, live{was}">'
                    f'{live:.2f}</span>')
        if mint is None:
            return '<span style="color:var(--muted)">—</span>'
        return (f'<span style="cursor:help;color:var(--muted)" title="Put OI / call OI, strike ±2 strikes, '
                f'at mint (no live reading)">{mint:.2f}</span>')

    # [2026-12-14, SG request] Live stock price, its day change, and how far the stock still has to
    # travel to reach the plan's strike. Live quotes (cached 30 s), not the at-mint snapshot.
    try:
        _quotes = _dore_underlying_quotes(tuple(sorted({str(x).upper() for x in df["symbol"].dropna()})))
    except Exception:
        _quotes = {}

    def _fmt_cmp(row):
        q = _quotes.get(str(row.get("symbol") or "").upper())
        if not q:
            return ('<span style="color:var(--muted);cursor:help;" '
                    'title="Live quote unavailable this refresh">—</span>')
        pct = q.get("pct_chg")
        if pct is None:
            sub = ""
        else:
            col = "#3fb950" if pct > 0 else "#f85149" if pct < 0 else "#8b949e"
            sub = (f'<div style="font-size:11px;font-weight:400;color:{col};">'
                   f'{"+" if pct > 0 else ""}{pct:.2f}%</div>')
        return (f'<span style="cursor:help;" title="Live stock price (up to about 30 s old) and day change '
                f'vs previous close">₹{q["cmp"]:,.2f}</span>{sub}')

    def _fmt_to_strike(row):
        q = _quotes.get(str(row.get("symbol") or "").upper())
        k = _f(row.get("strike"))
        if not q or k is None or q["cmp"] <= 0:
            return '<span style="color:var(--muted);">—</span>'
        cmp_px = q["cmp"]
        # Distance in the TRADE's direction: CE needs the stock to rise to the strike, PE to fall.
        dist = (k - cmp_px) if row.get("direction") == "CE" else (cmp_px - k)
        pct = dist / cmp_px * 100.0
        if dist > 0:
            head, sub, col = f"₹{dist:,.2f} ({pct:.1f}%)", "OTM", "#d29922"
            tip = f"Stock still has to move ₹{dist:,.2f} ({pct:.1f}%) {'up' if row.get('direction') == 'CE' else 'down'} to reach the strike."
        else:
            head, sub, col = f"₹{-dist:,.2f} ({-pct:.1f}%)", "ITM", "#3fb950"
            tip = f"Strike is already in the money by ₹{-dist:,.2f} ({-pct:.1f}%)."
        return (f'<span style="color:{col};cursor:help;white-space:nowrap;" title="{html.escape(tip)}">{head}</span>'
                f'<div style="font-size:11px;font-weight:400;color:var(--muted);">{sub}</div>')

    def _fmt_entry_locked(row):
        # Locked entry premium with the IST time the trade was entered
        # underneath (time only, as in Last Seen). entry_triggered_at is a UTC ISO stamp.
        price = _fmt_money(row.get("entry_locked"))
        ts = row.get("entry_triggered_at")
        t = ""
        if ts not in (None, "") and not (isinstance(ts, float) and pd.isna(ts)):
            try:
                dt = pd.to_datetime(ts)
                dt = dt.tz_localize("UTC") if dt.tzinfo is None else dt
                t = dt.tz_convert(_IST).strftime("%H:%M")
            except Exception:
                t = ""
        sub = (f'<div style="font-size:11px;font-weight:400;color:var(--muted);" '
               f'title="Entry time (IST)">{t}</div>') if t else ""
        return f"{price}{sub}"

    if df.empty:
        return '<div style="color:var(--muted);padding:8px;">No open plans.</div>'

    # [2026-09-16, SG request] pcr_conflict_note_at_mint (frozen at mint
    # — see DoreOptionsPlan's own docstring) is the one line worth a
    # trader knowing about later: whether the PCR at entry actively
    # cleared the OPPOSITE direction's own threshold (a real conflict
    # with this plan's direction), vs the routine "supports"/"neutral"
    # notes which aren't persisted at all. Same ⚠ badge/hover pattern
    # as the Live Scan tab's Notes column. Folded into the Strike PCR
    # cell itself now (see cells below) rather than its own column, to
    # match the requested column set exactly.
    def _fmt_pcr_conflict_title(row):
        note = row.get("pcr_conflict_note_at_mint")
        if note in (None, "") or (isinstance(note, float) and pd.isna(note)):
            return ""
        return f' title="{html.escape(str(note))}"'

    # [Options-buying UI request, column set locked to exactly this list
    # — Symbol/Direction/Strike/Strike PCR/IV/Last Known Premium/Entry
    # (Locked)/Stop Loss/Target 1/Target 2/P&L/Last Seen/Days Active/
    # Expiry/Source/Status.] Notes/MFE/MAE dropped from the previous,
    # wider column set to match this exactly — MFE/MAE excursion data is
    # still persisted (DoreOptionsPlan.mfe_premium/mae_premium) and can
    # be re-added as extra columns later if wanted; nothing about the
    # underlying data was removed, only these two display columns.
    # [2026-10-28, SG request] Column set: Symbol, Direction, Strike,
    # Confidence Score, Strike PCR, Expected Stock Move (a definite price in
    # the plan's direction), IV, Theta, Gamma, Blast, Last Known Premium,
    # Entry (Locked) with the entry time under the price,
    # Stop Loss, Target 1, Target 2, P&L, Last Seen, Days Active, Expiry.
    # Source and Status columns removed. The inactive/expired signal that
    # the Status column carried now shows as a dimmed row + row tooltip.
    headers = [
        # [2026-12-14, SG request] Order: Symbol, CMP, Expected Stock Move, Strike (+ direction), To Strike,
        # then the rest as before. Direction is no longer its own column; it sits beside the strike.
        ("Symbol", ""),
        ("CMP", "Live stock price and day change (quote up to about 30 s old)"),
        ("Expected Stock Move", "Stock price the 1-SD-style expected move points to in the plan's direction (CE above spot, PE below), to expiry, frozen at mint. Hover for the horizon, source and 2-day equivalent."),
        ("Strike", "Strike and direction (CE / PE)"),
        ("To Strike", "How far the stock still has to move, in the plan's direction, to reach the strike (OTM), or by how much the strike is already in the money (ITM)"),
        ("Strike Status", "Where the plan is: ACTIVE (entry triggered), ENTRY (entry conditions ready / premium in the entry zone), WAITING (valid, not at entry yet)."),
        ("Confidence Score", "DORE confidence_score (latest seen / at activation)"),
        ("Strike PCR", ""),
        ("IV", ""), ("Theta", "₹/day at mint; hover a cell for the theta-basis check"),
        ("Gamma", "Per ₹1 move in the underlying, at mint"),
        ("Blast", ""), ("Last Known Premium", ""),
        ("Entry (Locked)", "Locked entry premium; entry time (IST) underneath"),
        ("Stop Loss", ""), ("Target 1", ""), ("Target 2", ""), ("P&L", ""),
        ("Last Seen", ""), ("Days Active", ""), ("Expiry", ""),
    ]

    rows_html = []
    for _, r in df.iterrows():
        direction = r.get("direction", "")
        dir_color = "#3fb950" if direction == "CE" else "#f85149" if direction == "PE" else "#8b949e"
        conflict_title = _fmt_pcr_conflict_title(r)
        cells = [
            f'<td style="font-weight:700;">{_tv_link(r.get("symbol", "—"))}</td>',
            f'<td>{_fmt_cmp(r)}</td>',
            f'<td>{_fmt_expected_move(r)}</td>',
            f'<td style="white-space:nowrap;">{_tv_option_link(r.get("symbol", ""), direction, r.get("strike"), r.get("expiry", ""))} '
            f'<span style="color:{dir_color};font-weight:700;">{_fmt_text(direction)}</span></td>',
            f'<td>{_fmt_to_strike(r)}</td>',
            f'<td>{_fmt_strike_status(r)}</td>',
            f'<td>{_fmt_confidence(r)}</td>',
            f'<td{conflict_title} style="{"cursor:help;" if conflict_title else ""}">{_fmt_pcr(r)}</td>',
            f'<td>{_fmt_iv(r)}</td>',
            f'<td>{_fmt_theta(r)}</td>',
            f'<td>{_fmt_gamma(r)}</td>',
            f'<td>{_fmt_blast_at_mint_html(r)}</td>',
            f'<td>{_fmt_last_premium(r)}</td>',
            f'<td style="font-weight:700;">{_fmt_entry_locked(r)}</td>',
            f'<td>{_fmt_money(r.get("saved_stop_loss"))}</td>',
            f'<td>{_fmt_money(r.get("saved_target1"))}</td>',
            f'<td>{_fmt_money(r.get("saved_target2"))}</td>',
            f'<td>{_fmt_pnl(r)}</td>',
            f'<td>{_fmt_last_seen(r)}</td>',
            f'<td>{_fmt_text(r.get("plan_age_days"))}d</td>',
            f'<td>{_fmt_text(r.get("expiry"))}</td>',
        ]
        # The Status column is gone, so a plan past max holding / expiry that
        # the worker hasn't swept yet is dimmed and keeps its status text as
        # a row tooltip instead of silently looking like a live plan.
        row_attrs = ' class="ap-row"'
        if r.get("is_inactive"):
            row_attrs = (' class="ap-row" style="opacity:.55;" '
                         f'title="{html.escape(str(r.get("plan_status_label") or ""))}"')
        rows_html.append(f'<tr{row_attrs}>{"".join(cells)}</tr>')

    header_html = "".join(
        (f'<th title="{html.escape(tip)}" style="cursor:help;">{h}</th>' if tip else f'<th>{h}</th>')
        for h, tip in headers)
    return (
        '<div style="overflow-x:auto;">'
        f'<table class="ap-table"><thead><tr>{header_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )


# ── Greeks detail: field-level isolation helpers ─────────────────────────────
# [2026-12-21 F5/F6 follow-up] A malformed value in one field (or one plan) must not blank the rest of the
# detail. Each independent piece is built behind _gd_guard(): on failure it logs context once per process
# (never into the page) and shows a field-level warning in its place. Nothing here changes a Greek value,
# threshold or decision; invalid values are never turned into zeros.
_GD_LOGGED: set = set()
GD_MODEL_CAVEAT = ("Approximation validated against a zero-rate, no-dividend Black-Scholes model; "
                   "actual market behaviour may differ.")


def _gd_ctx(row) -> dict:
    g = row.get if hasattr(row, "get") else (lambda k, d=None: d)
    return {"symbol": g("symbol"), "direction": g("direction"), "strike": g("strike"), "expiry": g("expiry")}


def _gd_log(ctx: dict, field: str, exc=None, detail: str = "") -> None:
    """Log once per (contract, field, error type): a bad row would otherwise log on every rerun."""
    key = (str(ctx.get("symbol")), str(ctx.get("direction")), str(ctx.get("strike")), str(ctx.get("expiry")),
           field, type(exc).__name__ if exc is not None else detail)
    if key in _GD_LOGGED:
        return
    if len(_GD_LOGGED) > 500:
        _GD_LOGGED.clear()
    _GD_LOGGED.add(key)
    logger.warning("[scanner] DORE Greeks detail: %s could not be displayed for %s %s %s exp=%s (%s)",
                   field, ctx.get("symbol"), ctx.get("direction"), ctx.get("strike"), ctx.get("expiry"),
                   f"{type(exc).__name__}: {exc}" if exc is not None else detail,
                   exc_info=exc if exc is not None else None)


def _gd_warn_html(label: str) -> str:
    return (f'<div style="font-size:11px;color:#d29922;">⚠ {html.escape(label)} could not be displayed '
            f'(the value was not in a readable form; details are in the log).</div>')


def _gd_guard(ctx: dict, field: str, fn, *args, **kw) -> str:
    try:
        out = fn(*args, **kw)
        return out if isinstance(out, str) else str(out)
    except Exception as exc:                          # noqa: BLE001 - isolating a display fragment
        _gd_log(ctx, field, exc)
        return _gd_warn_html(field)


_GD_STATUS_STYLE = {
    "FRESH": ("#3fb950", "Fresh"), "AGING": ("#d29922", "Aging"), "STALE": ("#f85149", "Stale"),
    "INVALID": ("#f85149", "Invalid"), "UNAVAILABLE": ("#8b949e", "Unavailable"),
}


def _gd_fmt(v, key: str) -> str:
    """Greek value for display. Missing -> em dash (never 0)."""
    if v is None or (isinstance(v, float) and v != v):
        return '<span style="color:var(--muted)" title="not recorded">—</span>'
    try:
        f = float(v)
        if isinstance(v, bool) or not math.isfinite(f):
            raise ValueError("not a finite number")
    except (TypeError, ValueError):
        return _gd_invalid_cell()          # present but unusable: flagged, never a dash that looks like "missing"
    dec = {"delta": 3, "gamma": 4, "theta": 2, "vega": 2, "iv": 1}.get(key, 2)
    return f"{f:+.{dec}f}" if key in ("delta", "theta") else f"{f:.{dec}f}"


def _gd_money(v, dec: int = 2, signed: bool = True) -> str:
    if v is None or v != v:
        return '<span style="color:var(--muted)">—</span>'
    try:
        f = float(v)
        if isinstance(v, bool) or not math.isfinite(f):
            raise ValueError("not a finite number")
    except (TypeError, ValueError):
        return _gd_invalid_cell()
    col = "" if not signed else (" style=\"color:#3fb950\"" if f > 0 else " style=\"color:#f85149\"" if f < 0 else "")
    return f"<span{col}>{f:+,.{dec}f}</span>" if signed else f"{f:,.{dec}f}"


def _gd_change_cell(r: dict) -> str:
    if r.get("abs") is None:
        return '<span style="color:var(--muted)">—</span>'
    unit = " pts" if r["key"] == "iv" else ""
    dec = {"delta": 3, "gamma": 4, "theta": 2, "vega": 2, "iv": 1}[r["key"]]
    pct = f' <span style="color:var(--muted)">({r["pct"]:+.0f}%)</span>' if r.get("pct") is not None else ""
    ref = f' <span style="color:var(--muted);font-size:10px">vs {r["ref"]}</span>' if r.get("ref") == "mint" else ""
    return f'{r["abs"]:+.{dec}f}{unit}{pct}{ref}'


def _gd_invalid_cell() -> str:
    return ('<span style="color:#d29922" title="a value is stored but could not be interpreted; '
            'see the warning above the table">⚠ unreadable</span>')


def _gd_ts_text(v, parsed_ok: bool) -> str:
    """A stored timestamp for display. One that cannot be parsed is described, not echoed."""
    if not v:
        return ""
    return html.escape(str(v)) if parsed_ok else "unreadable timestamp"


def _gd_head_html(row: dict, view: dict) -> str:
    fr = view["freshness"]
    col, name = _GD_STATUS_STYLE.get(fr["status"], ("#8b949e", fr["status"]))
    try:
        strike = f"{float(row.get('strike') or 0):g}"
    except (TypeError, ValueError):
        strike = "?"
    return (f'<div style="margin:8px 0 4px;font-weight:700;">{html.escape(str(row.get("symbol")))} '
            f'{html.escape(str(row.get("direction")))} {strike} '
            f'<span style="color:var(--muted);font-weight:400;">exp {html.escape(str(row.get("expiry") or ""))}</span> '
            f'<span style="color:{col};font-weight:700;border:1px solid {col};border-radius:8px;padding:0 6px;'
            f'font-size:11px;margin-left:6px;" title="{html.escape(fr.get("reason") or "")}">{html.escape(str(name))}</span></div>')


def _gd_meta_html(row: dict, view: dict) -> str:
    from utils.greeks_monitor import parse_ts
    fr = view["freshness"]
    age = _gm_fmt_age(fr.get("age_s"))
    rf = view.get("refresh") or {}
    att = (f'{html.escape(str(rf.get("attempted_at") or "unknown"))} ({_gm_fmt_age(rf.get("attempt_age_s"))} ago)'
           if rf.get("attempted_at") else "unknown")
    ent, liv = view.get("entry_at"), view.get("live_at")
    return (f'<div style="font-size:11px;color:var(--muted);margin-bottom:4px;">'
            f'Entry snapshot: {_gd_ts_text(ent, parse_ts(ent) is not None) or "not captured"} · '
            f'last <b>successful</b> live read: {_gd_ts_text(liv, parse_ts(liv) is not None) or "none"} (age {age}) · '
            f'last <b>attempted</b> refresh: {att}</div>')


def _gd_table_row_html(r: dict, bad: set) -> str:
    key = r["key"]

    def cell(set_name):
        return _gd_invalid_cell() if (set_name, key) in bad else _gd_fmt(r[set_name], key)

    return ("<tr>" + f"<td>{html.escape(str(r['label']))}</td>"
            f'<td class="col-num">{cell("mint")}</td>'
            f'<td class="col-num">{cell("entry")}</td>'
            f'<td class="col-num">{cell("live")}</td>'
            f'<td class="col-num">{_gd_change_cell(r)}</td></tr>')


def _gd_greeks_table_html(ctx: dict, view: dict) -> str:
    fr = view["freshness"]
    col = _GD_STATUS_STYLE.get(fr["status"], ("#8b949e", fr["status"]))[0]
    bad = {(i.get("set"), i.get("key")) for i in (view.get("issues") or []) if isinstance(i, dict)}
    trs = []
    for r in view["rows"]:
        try:
            trs.append(_gd_table_row_html(r, bad))
        except Exception as exc:                       # noqa: BLE001 - one Greek's row, not the table
            lab = r.get("label") if isinstance(r, dict) else None
            _gd_log(ctx, f"{lab or 'Greek'} row", exc)
            trs.append(f"<tr><td>{html.escape(str(lab or '?'))}</td>"
                       + "".join(f'<td class="col-num">{_gd_invalid_cell()}</td>' for _ in range(4)) + "</tr>")
    stale = fr["status"] in ("STALE", "INVALID", "UNAVAILABLE")
    return ('<table class="ap-table"' + (' style="opacity:.85"' if stale else "") + '><thead><tr><th>Metric</th><th>At Mint</th><th>At Entry</th>'
            f'<th style="color:{col}">{html.escape(str(view["live_label"]))}</th><th>Change vs entry</th></tr></thead><tbody>'
            + "".join(trs) + "</tbody></table>")


def _gd_interp_html(view: dict) -> str:
    if not view.get("interpretation"):
        return ""
    return ("<ul style='margin:4px 0 0 16px;font-size:12px;'>" + "".join(f"<li>{html.escape(str(t))}</li>" for t in view["interpretation"])
            + "</ul><div style='font-size:10px;color:var(--muted);'>Diagnostics only: not a buy or sell signal.</div>")


def _gd_attribution_html(sens: dict, fr: dict, view: dict) -> str:
    age = _gm_fmt_age(fr.get("age_s"))
    out = []
    if view.get("has_live") and fr["status"] in ("STALE", "INVALID"):
        out.append(f'<div style="font-size:11px;color:#f85149;margin-top:6px;">Scenarios below use Greeks from the last good read '
                   f'({age} ago) with the current premium and stock price: treat them as approximate.</div>')
    sc = sens["scenarios"]
    names = (("favourable", "Stock +1σ, IV flat"), ("stall", "Stock flat, IV flat"), ("adverse", "Stock −1σ, IV down"))

    def _c(f):
        return "".join(f"<td class='col-num'>{f(sc[k])}</td>" for k, _ in names)

    rowsx = [
        ("Delta", lambda a: _gd_money(a["contributions"]["delta"])),
        ("Gamma", lambda a: _gd_money(a["contributions"]["gamma"])),
        ("Theta", lambda a: _gd_money(a["contributions"]["theta"])),
        ("Vega", lambda a: _gd_money(a["contributions"]["vega"])),
        ("<b>Total change (pre-floor)</b>", lambda a: _gd_money(a["pre_floor_change"])),
        ("Projected premium (pre-floor)", lambda a: _gd_money(a["pre_floor_premium"], signed=False)),
        ("Intrinsic floor adjustment", lambda a: _gd_money(a["floor_adjustment"]) if a["floor_applied"] else "—"),
        ("<b>Final projected premium</b>", lambda a: _gd_money(a["final_premium"], signed=False)),
        ("Method · reliability", lambda a: f'{"Black-Scholes" if a["method"] == "bs" else "Taylor"} · '
                                          f'{"valid" if a["reliable"] else "warning: gamma-heavy"}'),
        ("Black-Scholes reprice (reference)", lambda a: _gd_money(a["bs_reprice"]["premium"], signed=False) if a.get("bs_reprice") else "—"),
    ]
    body = "".join(f"<tr><td>{lab}</td>{_c(fn)}</tr>" for lab, fn in rowsx)
    out.append('<div style="margin-top:8px;font-weight:600;font-size:12px;">Premium attribution — '
               f'₹ per option unit, over {float(sens["hold_days"]):.1f} day(s) (σ move ₹{float(sens["move"]):,.2f})</div>'
               '<table class="ap-table"><thead><tr><th></th>' + "".join(f"<th>{lab}</th>" for _, lab in names)
               + "</tr></thead><tbody>" + body + "</tbody></table>"
               '<div style="font-size:10px;color:var(--muted);">Delta+Gamma+Theta+Vega = total change, exactly. '
               'Taylor estimate; Black-Scholes shown separately, never blended. Theta days follow the configured basis; '
               'vega is per 1 IV point.</div>')
    return "".join(out)


def _gd_iv_row_html(r: dict) -> str:
    lab = "IV flat" if r["iv_flat"] else f'IV {r["shift_pts"]:+g} pts'
    sg = lambda v: "—" if v is None else f"{v:.2f}σ"
    rel = r.get("vega_reliability", "ok")
    relc = {"ok": "#3fb950", "warning": "#d29922", "unreliable": "#f85149"}.get(rel, "#8b949e")
    reltxt = {"ok": "ok", "warning": "approx.", "unreliable": "unreliable"}.get(rel, rel)
    # `ok` is a statement about a zero-rate, no-dividend Black-Scholes check, not about the market: it carries
    # a marker tied to the visible caveat under the table. approx. / unreliable are unchanged.
    mark = '<span style="color:var(--muted)" title="see the note under the table">*</span>' if rel == "ok" else ""
    div = r.get("reach_div_sigma")
    bst = r.get("reach_bs_status")
    divtxt = ("n/a" if bst == "unevaluable" else "below price floor" if bst == "domain_limited"
              else "—" if div is None else ("&gt;8σ" if div == float("inf") else f"{div:.2f}σ"))
    return (f"<tr><td>{lab}</td><td class='col-num'>{_gd_money(r['premium_fav'], signed=False)}"
            f" <span style='color:var(--muted)'>({r['pct_fav']:+.0f}%)</span></td>"
            f"<td class='col-num'>{_gd_money(r['premium_stall'], signed=False)}</td>"
            f"<td class='col-num'>{_gd_money(r['diff_vs_flat_fav']) if not r['iv_flat'] else '—'}</td>"
            f"<td class='col-num'>{sg(r.get('be_sigma'))}</td><td class='col-num'>{sg(r.get('t1_sigma_req'))}</td>"
            f"<td class='col-num'>{sg(r.get('t2_sigma_req'))}</td>"
            f"<td class='col-num'>{_gd_money(r['theta_cost'], signed=False)}</td>"
            f"<td class='col-num' title=\"{html.escape(str(r.get('vega_reason') or ''))}\" style=\"color:{relc}\">{html.escape(str(reltxt))}{mark}</td>"
            f"<td class='col-num'>{divtxt}</td></tr>")


def _gd_iv_table_html(ctx: dict, sens: dict) -> str:
    ivr = []
    for r in sens["iv_table"]:
        try:
            ivr.append(_gd_iv_row_html(r))
        except Exception as exc:                       # noqa: BLE001 - one malformed reachability row
            _gd_log(ctx, "reachability row", exc)
            ivr.append('<tr><td colspan="10">' + _gd_warn_html("A reachability row") + "</td></tr>")
    return ('<div style="margin-top:8px;font-weight:600;font-size:12px;">IV sensitivity — hypothetical shifts, not forecasts</div>'
            '<table class="ap-table"><thead><tr><th>Scenario</th><th>Premium, stock +1σ</th><th>Premium, stock flat</th>'
            '<th>Shift effect</th><th>Break-even</th><th>To T1</th><th>To T2</th><th>Theta cost</th>'
            '<th>Constant-vega</th><th>vs full BS</th></tr></thead><tbody>'
            + "".join(ivr) + "</tbody></table>"
            '<div style="font-size:10px;color:var(--muted);">Required stock move in hold-window standard deviations '
            '(σ). A distance, not a probability, and not a statement that a target is reachable. '
            '"vs full BS" is how far the linear required move is from a full Black-Scholes repricing; '
            'constant-vega is flagged when vega itself would move materially.</div>'
            f'<div style="font-size:10px;color:#d29922;">* {html.escape(GD_MODEL_CAVEAT)} '
            'An <b>ok</b> is not a prediction and not a validated trade outcome.</div>')


def _dore_greeks_detail_html(row: dict, view: dict, sens: dict | None, sens_note: str) -> str:
    """[2026-12-14] One plan's Greeks detail: mint / entry / live side by side with change and data age,
    premium attribution by Greek, and the hypothetical IV table. Pure HTML from values already in hand:
    no API call. Missing values show as a dash, never 0; the entry snapshot is never replaced by live.

    [2026-12-21] Every fragment is built behind _gd_guard(): a value that cannot be interpreted costs only
    its own cell / row / section (with a field-level warning), never the rest of the plan's detail."""
    ctx = _gd_ctx(row)
    view = view if isinstance(view, dict) else {}
    fr = view.get("freshness") if isinstance(view.get("freshness"), dict) else {"status": "UNAVAILABLE", "age_s": None, "reason": ""}
    view = {**view, "freshness": fr}
    head = _gd_guard(ctx, "Header", _gd_head_html, row, view)
    meta = _gd_guard(ctx, "Timestamps", _gd_meta_html, row, view)
    warn = _gd_guard(ctx, "Warnings", lambda: "".join(
        f'<div style="font-size:11px;color:#d29922;">⚠ {html.escape(str(w))}</div>' for w in view.get("warnings") or []))
    greeks_tbl = _gd_guard(ctx, "Greeks table", _gd_greeks_table_html, ctx, view) if view.get("rows") is not None else _gd_warn_html("Greeks table")
    interp = _gd_guard(ctx, "Interpretation", _gd_interp_html, view)
    out = [head, meta, warn, greeks_tbl, interp]

    try:
        sens_ok = bool(sens and sens.get("ok"))
    except Exception as exc:                           # noqa: BLE001 - sens is not a mapping at all
        _gd_log(ctx, "Reachability result", exc)
        out.append(_gd_warn_html("The scenario / reachability result"))
        sens_ok = False
        sens = None
    if sens_ok:
        out.append(_gd_guard(ctx, "Premium attribution", _gd_attribution_html, sens, fr, view))
        out.append(_gd_guard(ctx, "IV sensitivity table", _gd_iv_table_html, ctx, sens))
    elif sens_note:
        out.append(f'<div style="font-size:11px;color:var(--muted);margin-top:6px;">Scenarios unavailable: {html.escape(str(sens_note))}</div>')
    return '<div style="border-top:1px solid var(--border,#30363d);padding-bottom:6px;">' + "".join(out) + "</div>"


def _gm_fmt_age(sec) -> str:
    from utils.greeks_monitor import fmt_age
    return fmt_age(sec)


def _default_greeks_snapshot_loader():
    from utils.scan_state import load_snapshot_payload_cached
    return load_snapshot_payload_cached("dore_live_state")


def _load_greeks_detail_context(active_rows: list, *, snapshot_loader=None, quotes_loader=None) -> dict:
    """The data the OPEN Greeks detail needs: the underlying quotes (30 s-cached, the same ones the Active
    Plans table fetches) and ONE read of the live-state snapshot. Called only when the section is open, and
    once per rerun: the per-plan loop below reuses the result."""
    ctx = {"quotes": {}, "index": None, "snap_at": None, "notes": []}
    try:
        ctx["quotes"] = (quotes_loader or _dore_underlying_quotes)(
            tuple(sorted({str(r.get("symbol")).upper() for r in active_rows}))) or {}
    except Exception:
        logger.warning("[scanner] DORE Greeks detail: stock quotes unavailable", exc_info=True)
        ctx["quotes"] = {}
        ctx["notes"].append("Stock quotes unavailable: scenarios use each plan's saved entry price.")
    try:
        from utils.greeks_monitor import index_live_records
        payload = (snapshot_loader or _default_greeks_snapshot_loader)() or {}
        ctx["index"] = index_live_records(payload.get("live_state") or [])
        ctx["snap_at"] = (payload.get("diagnostics") or {}).get("last_refresh_timestamp")
    except Exception:
        logger.warning("[scanner] DORE Greeks detail: live-state snapshot unavailable", exc_info=True)
        ctx["index"], ctx["snap_at"] = None, None
    return ctx


def _dore_greeks_detail_row_html(r: dict, ctx: dict) -> str:
    """One plan's detail: refresh status, view, scenarios. Each step falls back on its own."""
    from utils.greeks_monitor import position_view, refresh_status
    from utils.dore_options_engine import GreeksQuote, position_greeks_sensitivity, validate_raw_greeks
    ectx = _gd_ctx(r)
    refresh = None
    try:
        refresh = refresh_status(r, ctx.get("index"), ctx.get("snap_at"), validator=validate_raw_greeks)
    except Exception as exc:                           # noqa: BLE001 - refresh status is advisory
        _gd_log(ectx, "Latest refresh status", exc)
    view = position_view(r, refresh=refresh)
    if refresh is None:
        view["warnings"].append("Latest refresh status could not be interpreted.")
    g_src = view["live"] if view["has_live"] else (view["entry"] if view["has_entry"] else None)
    sens, note = None, ""
    if g_src is None:
        note = "no live or entry Greeks stored yet"
    else:
        try:
            q = (ctx.get("quotes") or {}).get(str(r.get("symbol")).upper()) or {}
            spot = q.get("cmp") or r.get("saved_entry_underlying")
            gq = GreeksQuote(**{k: g_src.get(k) for k in ("delta", "gamma", "theta", "vega", "iv")})
            sens = position_greeks_sensitivity(
                direction=r.get("direction"), strike=float(r.get("strike") or 0), expiry=r.get("expiry"),
                premium=float(r.get("last_premium") or 0), spot=float(spot or 0), g=gq,
                t1=r.get("saved_target1"), t2=r.get("saved_target2"),
                theta_verified=r.get("greeks_theta_verified_at_mint"))
            if not sens.get("ok"):
                note = {"theta_basis_mismatch": "the feed's theta basis could not be verified",
                        "no_iv": "IV missing", "no_premium_or_spot": "no current premium or stock price",
                        }.get(sens.get("why"), str(sens.get("why")))
                sens = None
            elif not view["has_live"]:
                note = ""
                view["warnings"].append("Scenarios use the ENTRY Greeks (no live read stored).")
        except Exception as exc:                       # noqa: BLE001 - scenario inputs unreadable
            _gd_log(ectx, "Scenario inputs", exc)
            sens, note = None, "an input (premium, stock price, strike or a Greek) could not be interpreted"
    return _dore_greeks_detail_html(r, view, sens, note)


def _greeks_section_is_lazy() -> bool:
    """True when this Streamlit can tell us whether an expander is open (expander(on_change=...).open)."""
    import inspect
    try:
        return "on_change" in inspect.signature(st.expander).parameters
    except (TypeError, ValueError):
        return False


def _greeks_detail_section(label: str):
    """(container, is_open). The body of an st.expander runs on every rerun even while it is collapsed, so
    gating the loads needs the open state itself: a lazy expander where Streamlit supports it, otherwise a
    toggle. Collapsed / off means nothing below runs."""
    if _greeks_section_is_lazy():
        exp = st.expander(label, expanded=False, key="dore_greeks_detail_open", on_change="rerun")
        state = getattr(exp, "open", None)
        if state is not None:
            return exp, bool(state)
    on = st.toggle(label, value=False, key="dore_greeks_detail_toggle")
    return st.container(), bool(on)


def _render_dore_greeks_detail(active_rows: list, *, snapshot_loader=None, quotes_loader=None) -> None:
    """[2026-12-14, SG request] Expandable Greeks detail under the Active Plans tables (the tables
    themselves are unchanged). Uses only data already loaded: the plan rows, the 30 s-cached stock
    quotes the table already fetched, and the cached live-state snapshot -- no extra API call.

    [2026-12-21 F5] The snapshot and quotes are read only while the section is open, once per rerun.
    [2026-12-21] Plans are rendered independently: one unreadable plan shows a warning in its place."""
    if not active_rows:
        return
    try:
        container, is_open = _greeks_detail_section(f"📐 Greeks detail — mint / entry / live ({len(active_rows)})")
        if not is_open:
            return
        ctx = _load_greeks_detail_context(active_rows, snapshot_loader=snapshot_loader, quotes_loader=quotes_loader)
        with container:
            st.caption("Per-option-unit figures. Live values are the last successful read from the 60 s option-chain refresh; "
                       "a failed read never replaces them. Entry values are frozen at the first clean read after entry.")
            for note in ctx["notes"]:
                st.caption(note)
            for r in active_rows:
                try:
                    page = _dore_greeks_detail_row_html(r, ctx)
                except Exception as exc:               # noqa: BLE001 - one plan must not blank the others
                    _gd_log(_gd_ctx(r), "Plan detail", exc)
                    page = (f'<div style="margin:8px 0 4px;font-weight:700;">{html.escape(str(r.get("symbol")))}</div>'
                            + _gd_warn_html("The Greeks detail for this plan"))
                st.markdown(page, unsafe_allow_html=True)
    except Exception:
        logger.exception("[scanner] DORE Greeks detail failed to render (non-fatal)")


def _dore_spread_ideas_html(rows: list) -> str:
    """[2026-12-11] Latest scan's high-IV setups priced as debit spreads (per-unit numbers from LTPs)."""
    if not rows:
        return ('<div style="color:var(--muted);padding:8px;">No high-IV setups this cycle. A setup whose IV '
                'percentile is at the crush-gate level becomes a spread here instead of being dropped.</div>')

    def _n(v, d=2):
        try:
            return f"{float(v):,.{d}f}"
        except (TypeError, ValueError):
            return "—"

    headers = ["Symbol", "Spread", "Expiry", "Confidence", "IV pct", "Net debit (max loss)", "Max profit",
               "R:R", "Breakeven", "POP"]
    out = []
    for r in sorted(rows, key=lambda x: -(x.get("confidence_score") or 0)):
        sp = r.get("debit_spread") or {}
        kind = "Bull call" if r.get("direction") == "CE" else "Bear put"
        pop = sp.get("probability_of_profit")
        out.append("<tr class=\"ap-row\">" + "".join(f"<td>{c}</td>" for c in (
            f'<b>{r.get("symbol", "—")}</b>',
            f'{kind} {_n(sp.get("long_strike"), 0)} / {_n(sp.get("short_strike"), 0)}',
            r.get("expiry") or "—",
            _n(r.get("confidence_score"), 0),
            _n(r.get("iv_percentile") if r.get("iv_percentile") is not None else r.get("iv_rank"), 0),
            f'₹{_n(sp.get("net_debit"))}', f'₹{_n(sp.get("max_profit"))}', _n(sp.get("risk_reward_ratio")),
            _n(sp.get("breakeven")), f"{_n(pop, 0)}%" if pop is not None else "—",
        )) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in headers)
    return ('<div style="overflow-x:auto;"><table class="ap-table"><thead><tr>' + head + '</tr></thead><tbody>'
            + "".join(out) + '</tbody></table></div>'
            '<div style="color:var(--muted);font-size:12px;padding:6px 2px;">Per unit, from last traded prices; '
            'fills will differ. Buy the first strike and sell the second, same expiry. These plans are not '
            'tracked: set your own exit.</div>')


def _dore_options_closed_plans_table_html(df: pd.DataFrame, empty_msg: str = "No entered plans have closed yet.") -> str:
    """[Sprint 1 — Portfolio Admission UI, 2026-08-05] "Recently Retired /
    Closed" panel under the Active Plans tab. Surfaces closed_reason for
    each of the most recently CLOSED plans so the new Duplicate
    Suppression / Portfolio Manager admission logic in
    utils.dore_options_persistence is visible rather than silent —
    "Superseded by stronger same-symbol/direction setup" and "Retired —
    portfolio full, replaced by stronger candidate" are the two new
    reasons from that logic; "Expired" and "Max holding period" are the
    pre-existing auto-close reasons, shown here too for one consistent
    audit trail rather than splitting it across two tables."""
    from utils.dore_options_persistence import closed_plan_display_status

    def _fmt_text(v):
        return v if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_money(v):
        return f"₹{v:,.2f}" if v not in (None, "") and pd.notna(v) else "—"

    def _fmt_closed_at(v):
        if v in (None, "") or pd.isna(v):
            return "—"
        try:
            return pd.to_datetime(v).tz_convert(_IST).strftime("%d %b, %H:%M")
        except Exception:
            return _fmt_text(v)

    def _reason_badge(reason: str) -> str:
        r = reason or ""
        if r.startswith("Superseded"):
            color, bg, border = "#58a6ff", "rgba(88,166,255,0.10)", "rgba(88,166,255,0.28)"
        elif r.startswith("Retired"):
            color, bg, border = "#d29922", "rgba(210,153,34,0.12)", "rgba(210,153,34,0.3)"
        elif r.startswith("Target"):
            color, bg, border = "#3fb950", "rgba(63,185,80,0.10)", "rgba(63,185,80,0.28)"
        elif r.startswith("Stop-loss"):
            color, bg, border = "#f85149", "rgba(248,81,73,0.10)", "rgba(248,81,73,0.28)"
        elif r.startswith("Expired") or r.startswith("Max holding"):
            color, bg, border = "#8b949e", "rgba(139,148,158,0.10)", "rgba(139,148,158,0.28)"
        else:
            color, bg, border = "#8b949e", "transparent", "transparent"
        return (f'<span style="color:{color};font-size:12px;background:{bg};'
                f'border:1px solid {border};border-radius:4px;padding:2px 8px;">{_fmt_text(r)}</span>')

    def _status_badge(status: str) -> str:
        # Closed = met T1 / T2 / SL; Inactive = invalidated, max holding,
        # expired, superseded/retired (see closed_plan_display_status()).
        if status.endswith("SL"):
            color, bg, border = "#f85149", "rgba(248,81,73,0.10)", "rgba(248,81,73,0.28)"
        elif status.endswith("Timeout"):
            # a timeout is neither a win nor a stop-out: amber, not the green of Closed · T1 / T2
            color, bg, border = "#d29922", "rgba(210,153,34,0.12)", "rgba(210,153,34,0.30)"
        elif status.startswith("Closed"):
            color, bg, border = "#3fb950", "rgba(63,185,80,0.10)", "rgba(63,185,80,0.28)"
        else:
            color, bg, border = "#8b949e", "rgba(139,148,158,0.10)", "rgba(139,148,158,0.28)"
        return (f'<span style="color:{color};font-size:12px;font-weight:700;background:{bg};'
                f'border:1px solid {border};border-radius:4px;padding:2px 8px;">{status}</span>')

    if df.empty:
        return f'<div style="color:var(--muted);padding:8px;">{empty_msg}</div>'

    headers = ["Symbol", "Direction", "Strike", "Expiry", "Confidence at Entry", "Blast at Entry", "T1", "P&L",
               "P&L after costs", "Closed", "Status", "Reason"]
    from utils.option_costs import net_pnl_pct as _net_pnl_pct
    from utils.pct_change import to_finite
    rows_html = []
    for _, r in df.iterrows():
        # [2026-12-11] Exit = last_premium DORE saw before closing (not a broker fill). "After costs"
        # takes off brokerage, STT, exchange/SEBI/GST, stamp duty and assumed slippage (utils/option_costs).
        _e, _x = to_finite(r.get("entry_locked")), to_finite(r.get("last_premium"))
        _gross = (_x - _e) / _e * 100 if _e and _x is not None and _e > 0 else None
        _net = _net_pnl_pct(_e, _x) if _gross is not None else None
        direction = r.get("direction", "")
        dir_color = "#3fb950" if direction == "CE" else "#f85149" if direction == "PE" else "#8b949e"
        conf = r.get("confidence_at_entry")
        conf_str = f"{conf:.0f}" if conf not in (None, "") and pd.notna(conf) else "—"
        cells = [
            f'<td style="font-weight:700;">{_fmt_text(r.get("symbol"))}</td>',
            f'<td style="color:{dir_color};font-weight:700;">{_fmt_text(direction)}</td>',
            f'<td>{_fmt_money(r.get("strike"))}</td>',
            f'<td>{_fmt_text(r.get("expiry"))}</td>',
            f'<td>{conf_str}</td>',
            f'<td>{_fmt_blast_at_mint_html(r)}</td>',
            # [2026-10-08] T1 does NOT close a plan (sticky milestone, SL moves
            # to breakeven) — surface it here so a later SL / timeout close
            # is visibly "after T1" rather than looking like a plain loss.
            f'<td style="color:#3fb950;font-weight:700;">{"✓" if (r.get("t1_hit_at") not in (None, "") and pd.notna(r.get("t1_hit_at"))) else "—"}</td>',
            _ap_pnl_cell(_gross),
            _ap_pnl_cell(_net),
            f'<td>{_fmt_closed_at(r.get("closed_at"))}</td>',
            f'<td>{_status_badge(closed_plan_display_status(r.get("closed_reason_code"), r.get("closed_reason"), r.get("t1_hit_at")))}</td>',
            f'<td>{_reason_badge(r.get("closed_reason", ""))}</td>',
        ]
        rows_html.append(f'<tr class="ap-row">{"".join(cells)}</tr>')

    header_html = "".join(f'<th>{h}</th>' for h in headers)
    return (
        '<div style="overflow-x:auto;">'
        f'<table class="ap-table"><thead><tr>{header_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )


def _fetch_live_premiums_for_table(df: pd.DataFrame) -> "tuple[pd.DataFrame, int]":
    """[2026-08-11, SG request] Overlay a quote fetched RIGHT NOW (this
    page render) onto df's current_premium/premium_change_pct, instead
    of relying solely on dore_live_state's last cached snapshot — which
    can be many minutes stale (see the staleness banner in
    _dore_options_panel below; this is the actual fix for "I want
    Current Premium to be live", not just a warning about it).

    Uses the same utils.upstox_client.fetch_open_plan_option_quotes()
    batched-LTP call utils.dore_live_state.py's own 60s refresh uses —
    small batch (one call per row currently shown, typically <20), so
    cheap enough to run on every fragment rerun (_FO_SCAN_REFRESH_SECS,
    60s) without adding real load.

    Fail-soft throughout: any row that doesn't resolve or quote (token
    expired, contract not found, network hiccup) keeps its existing
    snapshot value instead of being blanked or crashing the page.

    Returns (df, n_updated) — n_updated lets the caller state honestly
    whether the live fetch actually worked this render, rather than
    assuming success just because the column exists.
    """
    if df.empty or "symbol" not in df.columns:
        return df, 0

    from utils.upstox_client import fetch_open_plan_option_quotes

    def _strike_of(row):
        primary = row.get("primary")
        if isinstance(primary, dict):
            try:
                return float(primary.get("strike") or 0.0) or None
            except (TypeError, ValueError):
                return None
        return None

    plan_keys = []
    for _, row in df.iterrows():
        symbol = row.get("symbol")
        direction = row.get("direction")
        expiry = row.get("expiry")
        strike = _strike_of(row)
        if symbol and direction and expiry and strike:
            plan_keys.append((symbol, direction, strike, expiry))

    if not plan_keys:
        return df, 0

    try:
        quotes = fetch_open_plan_option_quotes(tuple(plan_keys))
    except Exception:
        logger.exception("[scanner] live premium fetch failed for Live Scan table (non-fatal, "
                          "falling back to the last cached snapshot's values)")
        return df, 0

    if not quotes:
        return df, 0

    df = df.copy()
    n_updated = 0
    from utils.dore_live_state import _entry_trigger_status
    for idx, row in df.iterrows():
        strike = _strike_of(row)
        key = (row.get("symbol"), row.get("direction"), strike, row.get("expiry"))
        q = quotes.get(key)
        if not q:
            continue
        ltp = q.get("ltp")
        if ltp is None:
            continue
        df.at[idx, "current_premium"] = ltp
        prev_close = q.get("prev_close")
        if prev_close:
            df.at[idx, "premium_change_pct"] = round((ltp - prev_close) / prev_close * 100, 2)
        # [2026-09-17, SG request] entry_trigger_status was left exactly
        # as Stage 2 (dore_live_state, 60s cycle) last computed it,
        # while current_premium above just got overwritten with a much
        # fresher on-page-load quote -- the two can now describe
        # different moments. Confirmed live: a row genuinely Triggered
        # (premium inside entry_zone) at the last 60s tick can show a
        # collapsed premium here moments later -- already through its
        # own stop_loss -- while still displaying the stale "Triggered"
        # badge from before the move, looking like a valid fresh
        # recommendation. Recomputing here, with the SAME function
        # Stage 2 itself uses (utils.dore_live_state._entry_trigger_
        # status), keeps the two consistent again -- and since the
        # Live Scan table's own Trigger filter (elsewhere in this file)
        # already drops anything not "Triggered", a premium that's
        # moved off the entry zone since the last cycle now correctly
        # disappears from this table on the very next render, instead
        # of lingering under a stale badge until Stage 2's next tick.
        df.at[idx, "entry_trigger_status"] = _entry_trigger_status(ltp, row.get("entry_zone"))
        n_updated += 1
    return df, n_updated


def _remove_inactive_dore_plans(contract_keys: list) -> None:
    """[2026-10-08, SG request] on_click handler for the Active Plans
    "Remove" buttons. Reloads open plans UNCACHED, lets
    close_inactive_plans() re-verify each one is still past max holding /
    expiry, persists the ones it closed, then drops the open-plans cache so
    the rows vanish on the rerun this click triggers. Runs as a callback
    (before the rerun) so the very next render already reflects it."""
    try:
        from utils.supabase_client import (
            _load_open_dore_options_plans_uncached, upsert_dore_options_plans_batch,
            invalidate_open_dore_plans_cache,
        )
        from utils.dore_options_persistence import close_inactive_plans
        closed = close_inactive_plans(_load_open_dore_options_plans_uncached(), contract_keys)
        ok = bool(closed) and upsert_dore_options_plans_batch([p.to_db_dict() for p in closed])
        invalidate_open_dore_plans_cache()
        if ok:
            st.toast(f"Removed {len(closed)} inactive plan(s) — see Recently Retired / Closed.", icon="🗑️")
        elif closed:
            st.toast("Couldn't save the removal — try again.", icon="⚠️")
        else:
            st.toast("Nothing to remove — plan is no longer inactive.", icon="ℹ️")
    except Exception:
        logger.exception("[scanner] remove inactive DORE plans failed (non-fatal)")
        st.toast("Couldn't remove — see logs.", icon="⚠️")


def _clear_waiting_dore_plans() -> None:
    """[2026-11-17, SG request] on_click handler for "Clear all WAITING" in the Pre-entry
    panel. Reloads open plans UNCACHED, lets close_waiting_plans() re-verify each is still
    WAITING and never entered, persists the ones it closed, then drops the open-plans cache so
    the rows vanish on the rerun this click triggers."""
    try:
        from utils.supabase_client import (
            _load_open_dore_options_plans_uncached, upsert_dore_options_plans_batch,
            invalidate_open_dore_plans_cache,
        )
        from utils.dore_options_persistence import close_waiting_plans
        closed = close_waiting_plans(_load_open_dore_options_plans_uncached())
        ok = bool(closed) and upsert_dore_options_plans_batch([p.to_db_dict() for p in closed])
        invalidate_open_dore_plans_cache()
        if ok:
            st.toast(f"Cleared {len(closed)} waiting plan(s) — see Recently Retired / Closed, Never entered.",
                     icon="🧹")
        elif closed:
            st.toast("Couldn't save the clear — try again.", icon="⚠️")
        else:
            st.toast("Nothing to clear — no plan is waiting any more.", icon="ℹ️")
    except Exception:
        logger.exception("[scanner] clear waiting DORE plans failed (non-fatal)")
        st.toast("Couldn't clear — see logs.", icon="⚠️")


def _render_dore_inactive_remove_controls(rows_df: pd.DataFrame) -> None:
    """Click-to-remove controls for Inactive rows (past max holding / expired)
    of the Active Plans table. The table itself is static HTML (no click
    handlers), so the buttons sit directly above it."""
    if rows_df.empty or "is_inactive" not in rows_df.columns:
        return
    inactive = rows_df[rows_df["is_inactive"] == True]   # noqa: E712
    if inactive.empty:
        return
    st.caption(f"⚪ {len(inactive)} inactive plan(s) — past max holding / expired. "
               "Remove moves them to Recently Retired / Closed (nothing is deleted).")
    keys_all = list(inactive["contract_key"])
    st.button(f"🗑️ Remove all inactive ({len(keys_all)})", key="dore_rm_inactive_all",
              on_click=_remove_inactive_dore_plans, args=(keys_all,))
    for _, r in inactive.iterrows():
        label = (f"✕ {r.get('symbol')} {r.get('direction')} {float(r.get('strike') or 0):g}"
                 f" · {r.get('inactive_reason')}")
        st.button(label, key=f"dore_rm_inactive_{r.get('plan_id')}",
                  on_click=_remove_inactive_dore_plans, args=([r.get("contract_key")],))


def _render_filled_positions(options: dict, key: str) -> None:
    """Record and show actual fills. `options` = {position key: (label, current bid or None)}."""
    try:
        from utils import position_accounting as pa
        from utils.time_utils import now_ist
        with st.expander("🧾 Filled positions (your actual trades)", expanded=False):
            fills = pa.by_position(pa.load_fills())
            labels = {k: v[0] for k, v in options.items()}
            labels.update({k: f[0]["label"] for k, f in fills.items() if k not in labels})
            if labels:
                pos = st.selectbox("Position", list(labels), format_func=labels.get, key=f"fill_pos_{key}")
                a, b, c = st.columns(3)
                side = a.selectbox("Side", ["BUY", "SELL"], key=f"fill_side_{key}")
                qty = b.number_input("Quantity (units)", min_value=1, step=1, key=f"fill_qty_{key}")
                price = c.number_input("Fill price", min_value=0.05, step=0.05, key=f"fill_px_{key}")
                if st.button("Record fill", key=f"fill_save_{key}"):
                    try:
                        pa.record_fill(pos, labels[pos], side, int(qty), float(price), now_ist().replace(tzinfo=None))
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
            rows = []
            for k, f in fills.items():
                acc = pa.account(f, options.get(k, (None, None))[1])
                rows.append({"Position": f[0]["label"], "Open qty": acc["open_qty"], "Avg": acc["avg_price"],
                             "Realised net ₹": acc["realised_net"], "Unrealised net ₹": acc["unrealised_net"],
                             "Charges ₹": acc["charges"]})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    except Exception:
        logger.warning("[scanner] filled positions unavailable", exc_info=True)
        st.caption("Filled positions unavailable. Create the option_fills table first if this is the first run.")


def _render_option_analytics(dore_rows: list) -> None:
    """IV, probabilities, execution, skew, term structure, spread alternative and book Greeks. On demand only."""
    try:
        with st.expander("📊 Option analytics & portfolio Greeks", expanded=False):
            if not st.button("Load from live chains", key="load_option_analytics"):
                st.caption("Uses up to 3 Upstox calls per underlying, only when you press the button.")
                return
            from utils import option_analytics_live as live
            from utils.index_scalp_persistence import default_store
            from utils.time_utils import now_ist
            try:
                store = default_store()
                scalps = store.load_open() if store else []
            except Exception:
                logger.warning("[scanner] scalp plans unavailable for portfolio Greeks", exc_info=True)
                scalps = []
                st.caption("Index Scalp positions could not be read and are NOT in the totals.")
            try:
                from utils import position_accounting as pa
                filled = {k: pa.account(f)["open_qty"] for k, f in pa.by_position(pa.load_fills()).items()}
            except Exception:
                filled = {}
                st.caption("Recorded fills could not be read: sizes below assume one lot per plan.")
            rows, book = live.load(dore_rows, scalps, now_ist().replace(tzinfo=None), filled)
            a, b, c, d = st.columns(4)
            a.metric("₹ delta per 1% move", f"{book['delta_rs_per_1pct_nifty']:,.0f}")
            b.metric("₹ theta per day", f"{book['theta_rs_per_day']:,.0f}")
            c.metric("₹ vega per IV point", f"{book['vega_rs_per_iv_pt']:,.0f}")
            d.metric("Positions counted", f"{book['n_in_delta']}/{book['n_plans']}")
            st.caption("Filled size where recorded, else one lot per entered plan; beta taken as 1."
                       + (f" Lot size unknown (per unit): {', '.join(book['lot_defaulted'])}." if book["lot_defaulted"] else ""))
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.caption("Model estimates, not calibrated; IV is on a trading-day clock. The spread shown is a comparison only.")
    except Exception:
        logger.exception("[scanner] option analytics failed (non-fatal)")
        st.caption("Option analytics unavailable.")


def _render_dore_options_active_plans_tab() -> None:
    """[2026-08-01] DORE Options Engine — Active Plans tab. Reads every
    currently-OPEN DoreOptionsPlan straight from Supabase
    (utils.supabase_client.load_open_dore_options_plans()), independent
    of whatever pages/scanner.py's own dore_options_scan poll did or
    didn't reproduce this cycle — the same separation-of-concerns as
    _render_active_plans_tab (equity SetupPlan) vs the main scanner
    table. See utils/dore_options_persistence.py's module docstring for
    the full rationale.

    [2026-11-17, SG request] Shows ACTIVE (entry locked) plans only, ordered by entry
    time, newest first. ENTRY (ENTRY_READY/IN_ENTRY_ZONE), WAITING_FOR_ENTRY and TRACKED
    plans are excluded here and listed in the Pre-entry panel. (Before this, ENTRY plans
    with an active Blast were listed too.) (Previously ACTIVE-only, matching
    "Active Setups" on the equity side excluding WAITING.) This mirrors the SAME filter pages/dashboard.py's "ACTIVE
    OPTIONS PLANS" card already applies (see its comment there) — this
    tab previously showed all open_plans unfiltered, inconsistent with
    that card's own definition of "active." Only changes what this tab
    displays: load_open_dore_options_plans() itself (used by
    utils/dore_live_state.py and dore_options_scan.py for duplicate-plan
    prevention and entry monitoring) is untouched and still returns
    every non-CLOSED plan — TRACKED/MONITORING plans are still being
    watched, just not surfaced in this tab.
    """
    try:
        from utils.supabase_client import load_open_dore_options_plans, _is_available
        from utils.dore_options_persistence import active_plan_rows
    except Exception:
        st.warning("DORE Options plan persistence isn't available right now.")
        return

    if not _is_available():
        st.info("Supabase isn't configured, so Active Plans can't be loaded. "
                 "DORE Options trade-plan persistence requires Supabase.")
        return

    open_plans = load_open_dore_options_plans()
    all_rows = active_plan_rows(open_plans) if open_plans else []
    # [2026-11-10, SG report: NIFTY recommendation vanished] The Pre-entry and
    # Retired panels below are rendered on EVERY path, including when nothing is
    # listed above -- they used to sit after the early returns, so an empty main
    # table also hid the Retired panel.
    # [2026-12-01, SG request: "pre-entry - not required"] ACTIVE plans only; pre-entry plans are
    # still tracked (they must be, to enter) but are not shown.
    rows, _pre_entry_rows = _dore_split_rows(all_rows)

    if not open_plans:
        st.info("No open DORE Options plans right now. A plan enters only when a high-conviction "
                 "stock option's premium reaches its entry zone and the underlying confirms.")
    elif not rows:
        st.info("No ACTIVE plans right now.")
    else:
        # [2026-11-17, SG request] ACTIVE plans: latest ENTRY TIME first (entry_triggered_at, to
        # the second). [2026-12-01, SG request] High-conviction ENTRY recommendations sit above
        # them, highest conviction first. [2026-11-26] The 10-row cap applies to ACTIVE plans only
        # (_dore_primary_rows); the rest are in the "More active plans" panel below. The remove
        # controls still see every plan.
        entry_rows, shown_active, overflow_rows = _dore_primary_rows(rows)
        active_all = shown_active + overflow_rows
        shown_rows = entry_rows + shown_active

        all_df = pd.DataFrame(entry_rows + active_all)
        rows_df = pd.DataFrame(shown_rows)
        _more = (f" — showing the {len(shown_active)} latest, {len(overflow_rows)} more in the panel below"
                 if overflow_rows else "")
        from utils.dore_options_persistence import MAX_ACTIVE_DORE_OPTIONS_PLANS as _CAP
        _of = f" of {_CAP}" if _CAP else ""
        _rec = f"{len(entry_rows)} high-conviction recommendation(s) awaiting entry · " if entry_rows else ""
        st.caption(f"{_rec}{len(active_all)}{_of} active (entry locked), latest entry first{_more} — high-conviction "
                   "stocks only. An entered plan leaves only at its stop-loss, Target 2, the 2-session "
                   "limit or the contract's expiry — independent of whether this cycle's live scan "
                   "reproduced the contract.")

        # [Options-buying UI request] Today's vs Previous Days' Setups tabs —
        # same split/rationale as _render_active_plans_tab's equity table:
        # plan_age_days == 0 means entry_triggered_at (or TRACKED mint, via
        # _lifecycle_age_start()) is today, everything else has been open
        # since an earlier session. Purely a display split of the SAME rows_df.
        _render_dore_inactive_remove_controls(all_df)
        today_tab, prev_tab = st.tabs(["🆕 Today's Setups", "📅 Previous Days' Setups"])
        with today_tab:
            today_df = rows_df[rows_df["plan_age_days"] == 0]
            if today_df.empty:
                st.caption("No DORE plans have triggered entry yet today.")
            else:
                st.markdown(_dore_options_active_plans_table_html(today_df), unsafe_allow_html=True)
        with prev_tab:
            prev_df = rows_df[rows_df["plan_age_days"] >= 1]
            if prev_df.empty:
                st.caption("No DORE setups carried over from a previous day are currently open.")
            else:
                st.markdown(_dore_options_active_plans_table_html(prev_df), unsafe_allow_html=True)
        _render_dore_greeks_detail([r for r in active_all if r.get("status") == "ACTIVE"])
        _render_option_analytics(all_rows)
        _render_filled_positions({r["contract_key"]: (f"{r['symbol']} {r['strike']:g} {r['direction']}", r.get("current_premium"))
                                  for r in all_rows if r.get("contract_key")}, "dore")
        if overflow_rows:
            try:
                with st.expander(f"➕ More active plans ({len(overflow_rows)})", expanded=False):
                    st.caption(f"Entered positions beyond the {DORE_ACTIVE_TABLE_MAX_ROWS} most recent entries "
                               "shown above. Same stops, targets and 2-session limit apply.")
                    st.markdown(_dore_options_active_plans_table_html(pd.DataFrame(overflow_rows)),
                                unsafe_allow_html=True)
            except Exception:
                logger.exception("[scanner] DORE more-active-plans panel failed to render (non-fatal)")

    # [2026-12-11, SG request] High-IV setups the engine turned into debit spreads. They are never
    # minted or entered (lifecycle tracking is single-leg), so they would not appear anywhere else.
    try:
        from utils.scan_state import load_snapshot_payload_cached
        _snap = load_snapshot_payload_cached("dore_technical_plans") or {}
        _spreads = [r for r in (_snap.get("technical_plans") or [])
                    if isinstance(r, dict) and r.get("structure") == "DEBIT_SPREAD"
                    and not r.get("_carried_forward_technical")]
        with st.expander(f"🪜 High-IV Spread Ideas — manual entry ({len(_spreads)})", expanded=False):
            st.markdown(_dore_spread_ideas_html(_spreads), unsafe_allow_html=True)
    except Exception:
        logger.exception("[scanner] DORE high-IV spread panel failed to render (non-fatal)")

    # [Sprint 1 — Portfolio Admission UI, 2026-08-05] Recently Retired / Closed
    # panel, so Duplicate Suppression / Portfolio Manager retirements (and the
    # pre-existing Expired / Max-holding-period auto-closes) are visible instead
    # of a plan just quietly vanishing. Own try/except + _is_available guard: a
    # failure here shouldn't take down the Active Plans table itself.
    try:
        from utils.supabase_client import load_recently_closed_dore_options_plans
        # [2026-12-01, SG request] Recently closed = entered plans that closed at T1, T2, SL or the
        # 2-session timeout (or contract expiry, the same time exit). Never-entered closes are not
        # listed any more (pre-entry is not shown).
        with st.expander("🗂️ Recently Closed Plans — T1 · T2 · SL · Timeout", expanded=False):
            closed_df = load_recently_closed_dore_options_plans(limit=30, exits_only=True)
            st.markdown(_dore_options_closed_plans_table_html(
                closed_df, empty_msg="No plans have closed at T1, T2, SL or timeout yet."),
                unsafe_allow_html=True)
    except Exception:
        logger.exception("[scanner] recently-closed DORE Options panel failed to render (non-fatal)")


_FO_SCAN_REFRESH_SECS = 60  # [2026-07-25 ops fix] was 30 — matches the producer's
                            # own 60s cadence (scheduler/scan_worker.py); polling
                            # faster than that just re-checked unchanged metadata,
                            # once per open browser session, every tick


def _index_scalp_table_html(results: dict, as_of=None) -> str:
    """[2026-12-22, SG request; 2026-12-23 review; 2026-12-28 layout] Index Scalp table, laid out like the DORE
    Active Plans table: index price with its day change, strike + direction, distance to strike (OTM / ITM),
    vote agreement, then premium entry / stop / targets as the headline numbers. Honesty rules from the
    review still hold: the premium stop and targets are model ESTIMATES (marked in the header and tooltip),
    the exact rule-based INDEX levels sit under each one, entry is the observed ask, R:R is net of costs with the
    gross figure beneath. Pure: takes compute_index_scalps() output."""
    from datetime import datetime as _dt, timedelta

    from utils.index_scalp import agreement

    def _px(v):
        return f"{float(v):,.0f}" if v is not None else "—"

    def _money(v, nd=2):
        return f"₹{float(v):,.{nd}f}" if v is not None else "—"

    def _chg(pct):
        if pct is None:
            return ""
        col = "#3fb950" if pct > 0 else "#f85149" if pct < 0 else "#8b949e"
        return (f'<div style="font-size:11px;font-weight:400;color:{col};">'
                f'{"+" if pct > 0 else ""}{pct:.2f}%</div>')

    def _sub(txt):
        return f'<div style="font-size:11px;font-weight:400;color:var(--muted);">{txt}</div>'

    def _exp(e):
        try:
            return _dt.strptime(str(e), "%Y-%m-%d").strftime("%d %b")
        except ValueError:
            return html.escape(str(e or ""))

    arrow = {1: '<span style="color:#3fb950;">▲</span>', -1: '<span style="color:#f85149;">▼</span>',
             0: '<span style="color:var(--muted);">•</span>'}
    vote_names = {"EMA9/21": "EMA", "VWAP": "VWAP", "ORB": "ORB", "Open": "OPEN"}

    def _votes(votes):
        return " ".join(f"{vote_names.get(k, html.escape(k))}{arrow.get(v, '')}" for k, v in (votes or {}).items())

    est = html.escape("Greek-adjusted indicative estimate (IV held flat); not an executable premium target")
    dash = '<td style="color:var(--muted);">—</td>'

    def _cmp(dr):
        # one source for every row: the last completed bar
        if dr.get("close") is None:
            return dash
        bar = dr.get("last_bar")
        tip = f' title="Bar closed {bar + timedelta(minutes=5):%H:%M} IST"' if bar is not None else ""
        return f'<td{tip}>{_px(dr["close"])}{_chg(dr.get("day_chg_pct"))}</td>'

    def _agree(votes, direction):
        if not votes:
            return dash
        n, side = agreement(votes, direction)
        dot = "#3fb950" if n >= 4 else "#d29922" if n == 3 else "#8b949e"
        lean = "" if direction else f' <span style="color:var(--muted);">{side or "split"}</span>'
        return (f'<td style="white-space:nowrap;"><span style="color:{dot};">●</span> '
                f'<span style="font-weight:700;">{n}/4</span>{lean}' + _sub(_votes(votes)) + "</td>")
    headers = [
        ("Index", ""),
        ("CMP / Day %", "Last completed 5-minute close, and its change on the previous session's last 5-minute close"),
        ("Signal / Strike", "Strike and direction of the contract to buy (nearest expiry, delta near 0.55)"),
        ("To Strike", "Index points between the index and the strike, in the trade's direction (OTM), or how far "
                      "the strike is already in the money (ITM)"),
        ("Agreement", "Votes agreeing with the direction shown: EMA9/21, price vs futures VWAP, opening-range break, "
                      "price vs today's open. A signal needs 3 agreeing and none against. Not a probability."),
        ("Current Premium, Entry Ask", "Current: latest bid of the strike. Entry: the ask when this app first saw "
                                       "this entry window (not your fill)"),
        ("≈ SL", est), ("≈ T1", est), ("≈ T2", est),
        ("P&L, Net R:R", "Current bid minus entry ask, per unit, before charges. Net R:R is as at entry, after "
                         "slippage, half the spread on the exit and percentage charges"),
        ("Exit By", "60 minutes from the mint time (30 when minted at/after 14:30): a refresh never moves it"),
    ]
    head = "".join((f'<th title="{html.escape(t)}" style="cursor:help;">{h}</th>' if t else f"<th>{h}</th>")
                   for h, t in headers)
    ncol = len(headers)
    rows = []
    for index in ("NIFTY", "BANKNIFTY", "SENSEX"):
        r = (results or {}).get(index)
        name = f'<td style="font-weight:700;">{index}</td>'
        if not r:
            rows.append(f'<tr class="ap-row">{name}<td colspan="{ncol - 1}" style="color:var(--muted);">'
                        f'No read this refresh</td></tr>')
            continue
        dr = r.get("direction_read") or {}
        notes = list(dr.get("feed_notes") or [])
        cmp_cell = _cmp(dr)
        if r.get("status") != "SIGNAL":
            ntxt = _sub(html.escape(" · ".join(notes))) if notes else ""
            rows.append(
                f'<tr class="ap-row">{name}{cmp_cell}'
                f'<td style="min-width:200px;"><span style="color:var(--muted);font-weight:700;">No signal</span>'
                f'{_sub(html.escape(str(r.get("reason") or "")))}{ntxt}</td>'
                f'{dash}{_agree(dr.get("votes"), r.get("direction"))}{dash * 6}</tr>')
            continue
        c, lv, d = r["contract"], r["levels"], r["direction"]
        il, pr = lv["index"], lv["premium"]
        col = "#3fb950" if d == "CE" else "#f85149"
        spot = float(dr["close"])
        dist = (c["strike"] - spot) if d == "CE" else (spot - c["strike"])
        if dist > 0:
            to_strike = (f'<span style="color:#d29922;white-space:nowrap;">{dist:,.0f} pts ({dist / spot * 100:.1f}%)</span>'
                         + _sub("OTM"))
        else:
            to_strike = (f'<span style="color:#3fb950;white-space:nowrap;">{-dist:,.0f} pts ({-dist / spot * 100:.1f}%)</span>'
                         + _sub("ITM"))
        row_notes = list(notes)
        if r.get("expiry_day"):
            row_notes.insert(0, "⚠ expiry day: extreme gamma/theta")
        if pr.get("loss_capped"):
            row_notes.append("stop capped at 35% of premium")
        gap = il.get("fvg")
        adjusted = [n for n, k in (("T1", "t1_fvg_adjusted"), ("T2", "t2_fvg_adjusted")) if il.get(k)]
        if gap and (adjusted or il.get("t2") is None):
            what = f"FVG-adjusted underlying {'/'.join(adjusted)}" if adjusted else "opposing FVG"
            row_notes.append(f"{what}: {gap['low']:,.0f}–{gap['high']:,.0f}")
        dte = r.get("dte")
        dte_txt = f" ({dte}d)" if dte is not None else ""
        sig = ('<span style="font-weight:700;">' + f"{c['strike']:g}" + '</span> '
               + f'<span style="color:{col};font-weight:700;">{d}</span>'
               + _sub("BUY · exp " + _exp(r.get("expiry")) + dte_txt)
               + (_sub('<span style="color:#d29922;">' + html.escape(" · ".join(row_notes)) + "</span>") if row_notes else ""))
        spread = c.get("spread_pct")
        trend = r.get("trend_since")
        rearmed = trend is not None and r["since"] > trend
        exit_by = ('<span style="font-weight:700;">' + f"{r['time_stop']:%H:%M}" + '</span>'
                   + _sub(f"from {r.get('entry_seen_at') or r['since']:%H:%M} · signal {int(r.get('age_bars') or 0)} bars"
                          + (f" · trend {trend:%H:%M}" if rearmed else "")))
        spread_txt = f"{spread:.1f}%" if spread is not None else "—"
        seen = r.get("entry_seen_at")
        entry_sub = (_sub(f"Ask {_money(pr['entry'])}" + (f" · seen {seen:%H:%M}" if seen else ""))
                     + _sub("Δ " + f"{pr['delta_used']:.2f}" + " · sprd " + spread_txt))

        def _est(key, level):
            if il[level] is None:
                return _sub(html.escape(il.get("t2_status") or "T2 unavailable"))
            tag = " · FVG-adjusted" if il.get(f"{level}_fvg_adjusted") else ""
            return "≈ " + _money(pr[key], 1) + _sub("INDEX " + _px(il[level]) + tag)
        stop_c, t1_c, t2_c = _est("stop_est", "stop"), _est("t1_est", "t1"), _est("t2_est", "t2")
        pnl = r.get("pnl")
        if pnl is None:
            pnl_c = "—"
        else:
            pc = "#3fb950" if pnl > 0 else "#f85149" if pnl < 0 else "#8b949e"
            sg = "+" if pnl > 0 else "-" if pnl < 0 else ""
            pnl_c = f'<span style="color:{pc};">{sg}₹{abs(pnl):,.2f} ({sg}{abs(r["pnl_pct"]):.2f}%)</span>'
        rr_c = pnl_c + _sub(f"Net R:R {lv['rr_net']:.2f} · gross {lv['rr_gross']:.2f}")
        an = lv.get("analytics") or {}
        if an:
            from utils.index_scalp import DEFAULT_SETTINGS
            if DEFAULT_SETTINGS.show_model_probabilities and an.get("p_t1") is not None:
                rr_c += _sub(f"Model, {DEFAULT_SETTINGS.probability_label}: P(T1 first) {an['p_t1']:.0%} · P(SL first) {an['p_sl']:.0%}")
            rich = f" · {an['rich_pct']:+.0f}% vs ATM IV" if an.get("rich_pct") is not None else ""
            entry_sub += _sub(f"IV {an['iv']:.1f}{rich} · Exec {an['exec_grade']}")
        rows.append(
            f'<tr class="ap-row">{name}{cmp_cell}'
            f'<td style="white-space:nowrap;">{sig}</td>'
            f'<td>{to_strike}</td>'
            f'{_agree(r.get("votes"), d)}'
            f'<td style="font-weight:700;white-space:nowrap;">{_money(r.get("current_premium"))}{entry_sub}</td>'
            f'<td style="color:#f85149;font-weight:700;white-space:nowrap;" title="{est}">{stop_c}</td>'
            f'<td style="color:#3fb950;font-weight:700;white-space:nowrap;" title="{est}">{t1_c}</td>'
            f'<td style="color:#3fb950;font-weight:700;white-space:nowrap;" title="{est}">{t2_c}</td>'
            f'<td style="font-weight:700;">{rr_c}</td>'
            f'<td style="white-space:nowrap;">{exit_by}</td>'
            "</tr>")
    foot = ""
    if as_of is not None:
        any_sig = any((x or {}).get("status") == "SIGNAL" for x in (results or {}).values())
        lot_note = (" Net R:R excludes flat brokerage until a lot size is set in ScalpSettings." if any_sig else "")
        foot = (f'<div style="font-size:11px;color:var(--muted);margin-top:4px;line-height:1.5;">'
                f'<b>≈</b> premium stop / targets are Black-Scholes estimates (delta, gamma, theta; IV flat); the <b>INDEX</b> line '
                f'under each is the exact rule: stop 1.0× / T1 1.5× / T2 3.0× of 5-minute ATR, targets adjusted short of an unfilled opposing FVG. Entry and levels are '
                f'locked when first seen. Exit at the time stop if neither is hit.'
                f'{lot_note}<br>'
                f'Updated {as_of:%H:%M:%S} IST · refreshes every {_FO_SCAN_REFRESH_SECS}s · CMP and signals: '
                f'completed 5-minute bars only · not backtested — see scripts/replay_index_scalp.py.</div>')
    return ('<div style="overflow-x:auto;">'
            f'<table class="ap-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>{foot}')


def _index_scalp_plans_html(plans: list, closed: bool) -> str:
    """Open (closed=False) or recently closed Index Scalp plans. A hit target box is filled green, a hit SL red."""
    hit_style = ' style="background:rgba(63,185,80,0.28);box-shadow:inset 0 0 0 1px #3fb950;"'
    sl_style = ' style="background:rgba(248,81,73,0.30);box-shadow:inset 0 0 0 1px #f85149;"'
    def m(v):
        return f"₹{float(v):,.2f}" if v is not None else "—"

    heads = (["Index", "Signal / Strike", "Seen", "Entry Ask", "Exit Bid", "P&L", "Closed", "Reason", "Index R"]
             if closed else
             ["Index", "Signal / Strike", "Seen", "Entry Ask", "Current Bid", "P&L", "≈ SL", "≈ T1", "≈ T2", "Exit By"])
    rows = []
    for p in plans:
        pr, il = p["levels"]["premium"], p["levels"]["index"]
        entry = pr["entry"]
        px = p.get("exit_premium") if closed else p.get("last_premium")
        note = ""
        if closed:
            if px is not None and p["contract"].get("exit_source") == "candle":
                note = "traded price"
            elif px is None and p.get("last_premium") is not None:
                px, note = p["last_premium"], "last seen bid"
        note = f'<div style="font-size:11px;color:var(--muted);">{note}</div>' if note else ""
        pnl = "—"
        if px is not None:
            d = px - entry
            col = "#3fb950" if d > 0 else "#f85149" if d < 0 else "#8b949e"
            pnl = f'<span style="color:{col};">{d:+,.2f} ({d / entry * 100:+.2f}%)</span>'
        marked, stopped = set(), set()
        cells = [html.escape(p["index_name"]), f"{p['contract']['strike']:g} {p['direction']}",
                 f"{p['seen_at']:%d %b %H:%M}", m(entry),
                 m(px) + (note if closed else ""), pnl]
        if closed:
            r = p.get("result_r")
            reason = p["closed_reason"] + (" (T1 hit)" if p.get("t1_hit_at")
                                           and p["closed_reason"] not in ("T1", "T2") else "")
            if p["closed_reason"] in ("SL", "T1", "T2") or p.get("t1_hit_at"):
                (stopped if p["closed_reason"] == "SL" else marked).add(len(cells) + 1)   # the Reason box
            cells += [f"{p['closed_at']:%H:%M}", html.escape(reason), f"{r:+.2f}R" if r is not None else "—"]
        else:
            for key, level in (("stop_est", "stop"), ("t1_est", "t1"), ("t2_est", "t2")):
                hit = " ✓" if level == "t1" and p.get("t1_hit_at") else ""
                if il[level] is None:
                    cells.append(html.escape(il.get("t2_status") or "T2 unavailable"))
                    continue
                if hit:
                    marked.add(len(cells))
                tag = " · FVG-adjusted" if il.get(f"{level}_fvg_adjusted") else ""
                cells.append(f'≈ {m(pr[key])}<div style="font-size:11px;color:var(--muted);">'
                             f'INDEX {il[level]:,.0f}{tag}{hit}</div>')
            cells.append(f"{p['time_stop']:%H:%M}")
        rows.append('<tr class="ap-row">' + "".join(
            f"<td{sl_style if i in stopped else hit_style if i in marked else ''}>{c}</td>" for i, c in enumerate(cells)) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in heads)
    body = "".join(rows) or f'<tr class="ap-row"><td colspan="{len(heads)}">None</td></tr>'
    return (f'<div style="overflow-x:auto;"><table class="ap-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def _index_scalp_history():
    """Persisted plans. Database reads only, so it also shows when the market is closed."""
    try:
        from utils.index_scalp_persistence import default_store
        store = default_store()
        if store is None:
            st.caption("Scalp trade persistence is off (no database configured).")
            return
        open_plans = store.load_open()
        if open_plans:
            st.markdown("**Open Scalp Trades**")
            st.markdown(_index_scalp_plans_html(open_plans, closed=False), unsafe_allow_html=True)
        with st.expander("🗂️ Recently Closed Scalp Trades — SL · T1 · T2 · Time", expanded=False):
            st.markdown(_index_scalp_plans_html(store.load_closed(30), closed=True), unsafe_allow_html=True)
    except Exception:
        logger.exception("[scanner] Index Scalp history failed (non-fatal)")
        st.caption("Scalp trade persistence is unavailable. If this is the first run, create the "
                   "index_scalp_plans table (INDEX_SCALP_SCHEMA_SQL in utils/index_scalp_persistence.py).")


def _index_scalp_panel():
    """Index Scalp lane (NIFTY / BANKNIFTY / SENSEX), rendered above the swing DORE section. Independent of the
    swing engine and fully fail-soft: any error here is logged and the rest of the page is unaffected."""
    try:
        from utils.nse_calendar import ist_today, is_trading_day
        from utils.time_utils import is_market_hours_ist, now_ist
        st.markdown("#### ⚡ Index Scalp — NIFTY · BANKNIFTY · SENSEX")
        if not (is_trading_day(ist_today()) and is_market_hours_ist()):
            st.caption("Market closed — intraday scalp signals run 09:30–15:00 IST on trading days.")
            _index_scalp_history()
            return
        from utils.index_scalp import cached_index_scalps
        results = cached_index_scalps()
        st.markdown(_index_scalp_table_html(results, now_ist()), unsafe_allow_html=True)
        _index_scalp_history()
    except Exception:
        logger.exception("[scanner] Index Scalp panel failed to render (non-fatal)")
        st.caption("Index Scalp is unavailable this refresh (details are in the log).")


@st.fragment(run_every=_FO_SCAN_REFRESH_SECS)
def _index_scalp_fragment():
    _index_scalp_panel()


def _stock_scalp_plans_html(plans: list, closed: bool) -> str:
    """Stored Stock Scalp PAPER plans, laid out like the Index Scalp tables. A hit target box is filled green,
    a hit SL red. Pure."""
    hit_style = ' style="background:rgba(63,185,80,0.28);box-shadow:inset 0 0 0 1px #3fb950;"'
    sl_style = ' style="background:rgba(248,81,73,0.30);box-shadow:inset 0 0 0 1px #f85149;"'

    def m(v):
        return f"₹{float(v):,.2f}" if v is not None else "—"

    def sub(text):
        return f'<div style="font-size:11px;color:var(--muted);">{html.escape(text)}</div>' if text else ""

    heads = (["Stock", "Signal / Strike", "Seen", "Entry Ask", "Exit Bid", "P&L", "Net ₹", "Closed", "Reason"]
             if closed else
             ["Stock", "Signal / Strike", "Seen", "Entry Ask", "Current Bid", "P&L", "≈ SL", "≈ T1", "≈ T2",
              "Exit By"])
    rows = []
    for p in plans:
        u, meta = p.get("underlying") or {}, p.get("meta") or {}
        entry = p["entry_premium"]
        px = p.get("exit_premium") if closed else p.get("last_premium")
        pnl = "—"
        if px is not None:
            d = px - entry
            col = "#3fb950" if d > 0 else "#f85149" if d < 0 else "#8b949e"
            pnl = f'<span style="color:{col};">{d:+,.2f} ({d / entry * 100:+.2f}%)</span>'
        warn = meta.get("warning")
        if meta.get("unmonitored_since"):
            warn = (f"⚠ NOT fully monitored since {meta['unmonitored_since']} "
                    f"(no {', '.join(meta.get('unmonitored_missing') or [])} quote)")
        quoted = f"at {p['last_quote_at']:%H:%M}" if not closed and p.get("last_quote_at") else ""
        cells = [html.escape(p["symbol"]) + ("" if closed else sub(warn)),
                 f"{p['strike']:g} {p['direction']}" + sub(f"{p['expiry']} · qty {p['qty']}"),
                 f"{p['seen_at']:%d %b %H:%M}", m(entry), m(px) + sub(quoted), pnl]
        marked, stopped = set(), set()
        if closed:
            net, reason = p.get("net_pnl"), p.get("closed_reason") or "—"
            if reason in ("SL", "UNDERLYING_STOP"):
                stopped.add(len(cells) + 2)                              # the Reason box
            elif reason in ("T1", "T2") or p.get("t1_hit_at"):
                marked.add(len(cells) + 2)
            if p.get("t1_hit_at") and reason not in ("T1", "T2"):
                reason += " (T1 hit)"
            cells += [f"₹{net:+,.0f}" if net is not None else "—", f"{p['closed_at']:%d %b %H:%M}",
                      html.escape(reason)]
        else:
            done = p.get("t1_hit_at") is not None
            for prem, level in (("stop_premium", "stop"), ("t1_premium", "t1"), ("t2_premium", "t2")):
                if p.get(prem) is None:
                    cells.append("—")
                    continue
                if level == "t1" and done:
                    marked.add(len(cells))
                at = f"STOCK {u[level]:,.0f}" if u.get(level) is not None else ""
                if level == "t1" and done:
                    at += " ✓"
                if level == "stop" and done:
                    at += f" · stop now at entry {m(entry)}"
                cells.append(f"≈ {m(p[prem])}" + sub(at))
            cells.append(f"{p['time_stop']:%H:%M}")
        rows.append('<tr class="ap-row">' + "".join(
            f"<td{sl_style if i in stopped else hit_style if i in marked else ''}>{c}</td>"
            for i, c in enumerate(cells)) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in heads)
    body = "".join(rows) or f'<tr class="ap-row"><td colspan="{len(heads)}">None</td></tr>'
    return (f'<div style="overflow-x:auto;"><table class="ap-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


@st.fragment(run_every=_FO_SCAN_REFRESH_SECS)
def _stock_scalp_fragment():
    """Stock Scalp (paper) lane. Reads stored plans only -- the page itself makes no Upstox calls for it."""
    try:
        from utils.stock_scalp import stock_scalp_enabled
        from utils.stock_scalp_persistence import default_store, performance
        st.markdown("#### 🧪 Stock Scalp — stock options (paper)")
        if not stock_scalp_enabled():
            st.caption("New Stock Scalp scanning is off (STOCK_SCALP_ENABLED). Open trades are still monitored.")
        store = default_store()
        if store is None:
            st.caption("Stock Scalp needs the database.")
            return
        open_plans, closed = store.load_open(), store.load_closed(200)
        if open_plans:
            st.markdown(_stock_scalp_plans_html(open_plans, closed=False), unsafe_allow_html=True)
        else:
            st.caption("No open Stock Scalp trades.")
        with st.expander("Stock Scalp performance (paper, last 200 closed)", expanded=False):
            if not closed:
                st.caption("No closed trades yet.")
                return
            r = performance(closed)
            cols = st.columns(5)
            cols[0].metric("Closed", r["closed"])
            cols[1].metric("Win rate", "—" if r["win_rate"] is None else f"{r['win_rate']}%")
            cols[2].metric("Gross P&L", f"₹{r['gross_pnl']:,.0f}")
            cols[3].metric("Net P&L", f"₹{r['net_pnl']:,.0f}")
            cols[4].metric("Profit factor", "—" if r["profit_factor"] is None else r["profit_factor"])
            if r["unpriced"]:
                st.caption(f"{r['unpriced']} exit(s) had no usable quote and are left out of P&L.")
            st.markdown(_stock_scalp_plans_html(closed, closed=True), unsafe_allow_html=True)
    except Exception:
        logger.exception("[scanner] Stock Scalp panel failed to render (non-fatal)")
        st.caption("Stock Scalp is unavailable (is the stock_scalp_plans table created? details are in the log).")


@st.fragment(run_every=_FO_SCAN_REFRESH_SECS)
def _dore_options_panel():
    """
    2026-07-23: rewritten to be event-aware. scheduler/scan_worker.py runs
    the option-scan pipeline on its own 60s timer — this function no
    longer computes anything itself, only polls the snapshot metadata
    and re-renders the table only when it changes.

    2026-07-31 — DORE Options Engine Integration: source is
    utils.dore_options_scan's "dore_options_scan" snapshot
    (utils/dore_options_engine.py's independent trade-plan pipeline).

    [DORE Integration, 2026-08-05] Restructured into two stages per
    MasterScanner_DORE_Integration_Spec.docx — source is now
    "dore_live_state" (utils/dore_live_state.py's Stage 2 output: every
    Technical Plan field from Stage 1 PLUS the live-refreshed premium/
    OI/IV/POP/Drift %/Entry Trigger/Current RR fields), falling back to
    "dore_technical_plans" (Stage 1 alone — no live/drift fields yet)
    for the brief window after a restart before Stage 2 has run once.
    "dore_options_scan" (the pre-integration single-stage snapshot) is
    no longer read here.

    2026-07-31 — removed the legacy "fo_scan"-backed options table and
    its "DORE Options Engine (primary) / Legacy DORE 2.0" radio toggle;
    this panel always renders the DORE Options Engine output.

    2026-07-31 — removed the Futures tab and all "fo_scan" snapshot
    reading from this page (fo_scan/dore_engine's futures output was
    this panel's only remaining fo_scan consumer once the legacy
    options table above was removed). utils/fo_scan.py and
    utils/dore_engine.py are untouched and keep running on their own
    scheduler loop — this only removes what pages/scanner.py reads and
    renders from them.
    """
    from utils.dore_settings import dore_auto_enabled
    auto_on = dore_auto_enabled()
    # [2026-12-30] everything DORE sits in one section, folded by default
    with st.expander("🎯 DORE Options Engine" + ("" if auto_on else " — auto-scan off"), expanded=False):
        _dore_options_body(auto_on)


def _dore_options_body(auto_on: bool) -> None:
    from utils.scan_state import load_snapshot_meta
    from utils.snapshot_cache import get_snapshot

    if not auto_on:
        st.warning("DORE AUTO-SCAN OFF — Existing plans are retained but not automatically monitored or updated.")
        st.caption("Any scan rows, premiums or triggers below are from the last run and are not live. "
                   "Do not trade from them. Manual run: scripts/run_dore.py")

    # [2026-08-21] Market-hours short-circuit — same fix as
    # pages/dashboard.py's _market_intelligence_fragment() /
    # _dash_scan_autorefresh(), applied here too since this panel's
    # own st.fragment(run_every=60) was missed in that first pass and
    # kept polling load_snapshot_meta()/get_snapshot() every 60s with
    # this page open regardless of market hours — on its own enough to
    # keep the Neon compute endpoint from ever autosuspending. Skips
    # only the poll; still renders whatever's already cached in
    # session_state from the last in-hours tick.
    # [2026-09-09, SG request] Settings-aware — was is_market_hours_ist().
    from utils.system_state import market_hours_pause_active
    if market_hours_pause_active():
        # [2026-09-28] The "nothing scanned yet" caption was Live Scan
        # copy; that tab is gone, and Active Plans (Supabase-backed)
        # renders regardless — skip only the meta-poll, which is the
        # whole point of this gate.
        _skip_poll = True
    else:
        _skip_poll = False

    # ── DORE Live State (Stage 2) — same cheap meta-then-payload poll
    # pattern as the rest of this page's snapshot panels, now backed by
    # the shared version-keyed cache (utils/snapshot_cache.py) instead of
    # a raw load_snapshot_payload call. Falls back to the Stage 1
    # (Technical) snapshot when Stage 2 hasn't produced anything yet
    # (e.g. right after a deploy, before its first 60s tick) so the page
    # shows the technical read instead of nothing.
    #
    # [Fixed 2026-09-07] dore_opt_meta must exist before the `if not
    # _skip_poll` gate below, not just inside it: when outside market
    # hours (_skip_poll=True) but a prior in-hours tick already cached a
    # non-empty dore_live_state_payload, the line 4109 early-return is
    # skipped, execution falls through past this block entirely (it was
    # never entered), and `dore_opt_meta = dore_opt_meta or dore_tech_meta`
    # further down raised UnboundLocalError — the Aug 21 market-hours
    # short-circuit added the _skip_poll=True path without this.
    #
    # [2026-09-08 note] Re-applied by hand after 91e9328 accidentally
    # reverted the Momentum tab (see commit history — 91e9328 uploaded a
    # whole-file copy predating 757114e's "Add Momentum (MOM)" commit,
    # netting -202/+12 lines despite its message describing only this
    # one-line fix). This file restores 757114e's Momentum tab and
    # reapplies just this fix on top, instead of losing the tab again.
    dore_opt_meta = None
    if not _skip_poll:
        dore_opt_meta = load_snapshot_meta("dore_live_state")
        if dore_opt_meta is not None and dore_opt_meta.get("version") != st.session_state.get("dore_live_state_version"):
            dore_opt_full = get_snapshot("dore_live_state")
            if dore_opt_full is not None:
                st.session_state["dore_live_state_version"] = dore_opt_full.get("version")
                st.session_state["dore_live_state_payload"] = dore_opt_full.get("payload") or {}

    dore_opt_payload = st.session_state.get("dore_live_state_payload") or {}
    dore_opt_df = pd.DataFrame(dore_opt_payload.get("live_state") or [])

    # [2026-09-28, SG request] Outer "📡 Live Scan" / "📋 Active Plans" tabs
    # removed — the DORE section now shows only the Today's Setups /
    # Previous Days' Setups tabs (see _render_dore_options_active_plans_tab).
    # The Live Scan table (_dore_options_plan_table_html) and its
    # staleness/rejection captions are no longer rendered here; scanning
    # and plan minting are unaffected (they run in the scheduler, not on
    # render). Active plans come straight from Supabase, so this no
    # longer early-returns when nothing is cached outside market hours.
    _render_dore_options_active_plans_tab()


def render(settings: dict | None = None):
    st.markdown(_CSS, unsafe_allow_html=True)
    settings = settings or {}
    supabase_ok = _is_available()

    # ── Load last completed scan from Supabase, and keep it current ──
    # [2026-07-28 fix] Originally: scan_df only ever got set inside the
    # `if run_btn:` block below, so a fresh browser session / page
    # reload / Streamlit rerun always started at "No scan data" even
    # though live_scanner already had a completed scan from this session
    # or an earlier one.
    #
    # [2026-09-08 fix — SG report: "Active Setups" Current Price/
    # Recommendation stale] The 2026-07-28 fix over-corrected: it only
    # ever loaded from Supabase ONCE per browser session
    # (`"scan_df" not in st.session_state`), then never again for that
    # tab's lifetime — a session left open just froze at whatever
    # live_scanner looked like the moment the tab first loaded, even
    # though the backing live_scanner_state table keeps upserting new
    # data every ~5 min (confirmed live via direct Neon query). Every
    # OTHER reader of this same table — pages/dashboard.py's
    # _dash_scan_autorefresh() fragment — already solved this correctly
    # with a cheap version check (load_snapshot_meta) instead of a
    # once-ever gate. Mirrored here, WITHOUT adopting dashboard's
    # st.fragment(run_every=...) timer + unscoped st.rerun() — that's a
    # bigger behavior change (forces periodic full-page reruns / extra
    # Neon reads even when idle) that this fix doesn't need: Streamlit
    # already reruns render() on every user interaction, so checking the
    # version on each of those reruns is enough to stop a tab from
    # silently going stale, without adding a new background poll loop.
    # A manual Run Scan below still always overwrites scan_df/scan_time
    # regardless of what this loaded.
    if supabase_ok:
        from utils.scan_state import load_snapshot_meta
        _meta = load_snapshot_meta("live_scanner")
        _meta_version = _meta.get("version") if _meta else None
        _stale_or_missing = (
            "scan_df" not in st.session_state
            or (_meta_version is not None
                and _meta_version != st.session_state.get("scan_df_version"))
        )
        if _meta and _stale_or_missing:
            from utils.snapshot_cache import get_snapshot, get_snapshot_df
            _snap = get_snapshot("live_scanner")
            if _snap:
                _df = get_snapshot_df("live_scanner")
                if not _df.empty:
                    # [2026-08-24] Already downcast at the source — see
                    # utils.snapshot_cache._live_scanner_slim_payload_and_df_ttl()
                    # — no need to repeat prepare_output_payload() here.
                    st.session_state["scan_df"]      = _df
                    st.session_state["last_scan_df"] = st.session_state["scan_df"]
                    st.session_state["scan_df_version"] = _snap.get("version")
                    _created_at = _snap.get("created_at", "")
                    st.session_state["scan_time"] = (
                        pd.to_datetime(_created_at).tz_convert(_IST).strftime("%Y-%m-%d %H:%M:%S")
                        if _created_at else ""
                    )
                    # summary/regime_ctx aren't part of this payload (only
                    # `data` is — see save_snapshot("live_scanner", ...) in
                    # the run_btn block below) — render_scan_results only
                    # reads summary.get(...) with safe defaults, so leaving
                    # it unset (empty dict) just skips the regime-gate info
                    # banner rather than erroring.
                    st.session_state["scan_loaded_from_db"] = True

    # ── Controls row ────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1, 4, 1])
    with ctrl1:
        run_btn = st.button("▶  Run Scan", width='stretch', key="btn_run_scan")
    with ctrl2:
        save_db = st.checkbox("💾 Save to DB", value=True, key="chk_save_db")
    with ctrl3:
        # [Dashboard/Scanner split] Scanner always runs on Yahoo Finance —
        # independently of Dashboard (which is Upstox-sourced) and of any
        # "data_source" setting from the Settings page. No toggle: Scanner
        # refetches everything itself, from Yahoo, every run.
        _last_scan_stamp = st.session_state.get("scan_time", "")
        if _last_scan_stamp:
            _stamp_label = ("Last scan (from DB)" if st.session_state.get("scan_loaded_from_db")
                             else "Last scan")
            _stamp_html = (
                f" &nbsp;·&nbsp; {_stamp_label}: "
                f"<b style='color:var(--text)'>{_last_scan_stamp} IST</b>"
            )
        else:
            _stamp_html = ""
        st.markdown(
            f"<div style='padding:0.55rem 0;color:#8b949e;font-size:0.78rem;'>"
            f"Universe: <b style='color:var(--text)'>{len(settings.get('symbols', NIFTY500_SYMBOLS))}</b> symbols"
            f" &nbsp;·&nbsp; Execute threshold: <b style='color:var(--text)'>{settings.get('execute_threshold', 70)}</b>"
            f" &nbsp;·&nbsp; Workers: <b style='color:var(--text)'>{settings.get('workers', 10)}</b>"
            f" &nbsp;·&nbsp; Source: <b style='color:var(--text)'>📈 Yahoo Finance</b>"
            f"{_stamp_html}</div>",
            unsafe_allow_html=True)
    with ctrl4:
        if st.button("🗑️", key="sb_clear_cache", help="Clear data cache"):
            st.cache_data.clear()
            st.session_state.pop("scan_df", None)
            st.session_state.pop("scan_time", None)
            st.session_state.pop("scan_loaded_from_db", None)
            st.toast("Cache cleared.")

    # ── Run scan ────────────────────────────────────────────────
    if run_btn:
        effective = dict(settings)
        symbols   = effective.get("symbols", NIFTY500_SYMBOLS)
        prog      = st.progress(0, text="Fetching data…")

        def _cb(pct, text=None):
            prog.progress(min(pct, 1.0), text=text or f"Scanning… {int(pct*100)}%")

        _source_warnings = []
        with st.spinner("Running scanner…"):
            from utils.json_sanitize import prepare_output_payload
            df_raw = run_scanner(
                symbols,
                settings       = effective,
                cci_len        = effective.get("cci_len",  DEFAULTS["cci_len"]),
                cci_ob         = effective.get("cci_ob",  DEFAULTS["cci_ob"]),
                cci_os         = effective.get("cci_os", DEFAULTS["cci_os"]),
                max_workers    = effective.get("workers",  DEFAULTS["workers"]),
                progress_cb    = _cb,
                # [Dashboard/Scanner split] hardcoded — Scanner is Yahoo
                # Finance only, always, regardless of any "data_source"
                # setting (that setting only still matters to legacy pages
                # that pass it straight through; Scanner no longer reads it).
                source         = "yfinance",
                source_warn_cb = _source_warnings.append,
            )
        prog.empty()
        for _msg in _source_warnings:
            st.warning(_msg)

        if df_raw.empty:
            st.warning("No results returned. Check data connection or try fewer symbols.")
            return

        with st.spinner("Classifying regime & computing composite scores…"):
            # 2026-07-17 FIX: regime benchmark is deliberately NOT threaded
            # through the Scanner Data Source setting. Nifty regime
            # (TREND/RANGE/VOLATILE) is a strict AND-gate on ADX>25 +
            # above-EMA50 + above-EMA200 + VIX<=22 (see regime_engine.
            # classify_regime()), so it's boundary-sensitive: swapping the
            # Nifty benchmark's provider between Yahoo and Upstox can flip
            # a borderline TREND into RANGE (or vice versa) on its own,
            # independent of how any individual stock actually scores —
            # and once regime != TREND, apply_regime_layer() zeroes out
            # execute_flag for every row (Actionable goes to 0) regardless
            # of what the per-stock CV1/scoring says. Pinning the regime
            # benchmark to Yahoo Finance, always, keeps regime
            # classification stable across a Scanner Data Source switch.
            # Per-stock OHLCV / RS / scoring still correctly follows
            # effective["data_source"] via run_scanner() above — this only
            # affects the Nifty benchmark series used for the regime call.
            nifty_series = fetch_nifty("1y")
            regime_ctx   = build_regime_context(
                nifty             = nifty_series,
                execute_threshold = effective.get("execute_threshold", DEFAULTS["execute_threshold"]),
                auto_fetch_vix    = True,
            )
            df_aug = apply_regime_layer(df_raw, regime_ctx)

        try:
            from utils.supabase_client import load_scan_history
            from utils.scanner_engine  import add_streak_column
            if supabase_ok:
                _hist = load_scan_history(limit=50)
                if not _hist.empty:
                    df_aug = add_streak_column(df_aug, _hist.to_dict("records"), n_scans=10)
        except Exception:
            pass

        st.session_state["scan_df"]       = prepare_output_payload(df_aug)
        st.session_state["last_scan_df"]  = st.session_state["scan_df"]   # Sprint 2: lifecycle page reads this
        st.session_state["regime_ctx"]    = regime_ctx
        st.session_state["scan_summary"]  = regime_summary(df_aug, regime_ctx)
        st.session_state["scan_time"]     = _now_ist().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["scan_settings"] = effective
        st.session_state["scan_loaded_from_db"] = False

        # 2026-07-16: Nifty/Sensex live quotes, EMA levels, and OI
        # resistance used to be fetched here on every scan click — moved
        # to _market_intelligence_fragment() (see above _market_overview_panel),
        # which now refreshes continuously on its own timer via
        # st.fragment(run_every=...), independent of Run Scan entirely.
        # scan_summary/scan_df above are all this button needs to update;
        # the fragment picks them up on its next tick (or immediately,
        # since this button click triggers a full-script rerun anyway).

        if supabase_ok and save_db:
            save_scan_snapshot(df_aug)
            # [Dashboard/Scanner split, updated 2026-07-25] scan_daily_archive
            # (formerly scan_full_snapshots — renamed+repurposed the same day
            # as this comment). This is now a long-term ARCHIVE, not an
            # operational table: the Dashboard's PRIMARY (and, since the
            # same day's fallback-removal fix, ONLY) source for Market
            # Health / Sector Rotation / Signal Class counts is
            # live_scanner_snapshots (utils/scan_state.py — see
            # _dash_scan_autorefresh() in pages/dashboard.py). This call
            # writes at most once per TRADING DAY — archive_daily_scan()
            # itself gates that, so calling it on every manual Run Scan is
            # intentional and cheap (a fast no-op after the first
            # successful call each day). save_scan_snapshot() above still
            # keeps its own narrow top-50 subset for history.py/
            # validation.py, unrelated to this.
            if not archive_daily_scan(df_aug, metadata=regime_summary(df_aug, regime_ctx)):
                logger.warning("archive_daily_scan failed (non-fatal — daily archive just won't have today's row).")
            # Event-aware snapshot (2026-07-23) — same data, new
            # scan_id/version/status table so a manual Run Scan is picked
            # up by the Dashboard's 30s metadata poll immediately instead
            # of waiting for scheduler/scan_worker.py's next 5-min cycle.
            try:
                from utils.scan_state import save_snapshot
                from utils.system_state import set_manual_override
                # 2026-07-29: was `df_aug.astype(object).where(df_aug.notnull(), None)`
                # — that only ever catches NaN, since notnull() treats +/-inf
                # as a valid, non-null value. sanitize_dataframe() (see
                # utils/json_sanitize.py) replaces inf/-inf too, and logs any
                # column that needed it — same fix applied to fo_scan and the
                # background live_scanner loop after the F&O snapshot
                # serialization bug (utils/fo_scan.py's compute_fo_scan()).
                from utils.json_sanitize import sanitize_dataframe
                _safe = sanitize_dataframe(df_aug, "scanner.manual_run_scan")
                save_snapshot("live_scanner", payload={"data": _safe.to_dict("records")},
                              row_count=len(df_aug), status="completed")
                # Tell the live_scanner sub-scheduler this snapshot is
                # fresher than its own in-memory cache, so its next
                # progressive batch-save reseeds from it instead of
                # silently overwriting these rows with stale cached
                # values for whatever it hasn't re-batched yet this
                # cycle. See utils/system_state.py ("snapshot integrity").
                set_manual_override("live_scanner", ttl_secs=90)
            except Exception:
                logger.exception("live_scanner_snapshots write failed (non-fatal)")
            # ── Sprint 2 / 3: persist lifecycle snapshot + transitions ──
            try:
                from utils.lifecycle_engine import (
                    lifecycle_from_scanner_row, detect_transitions,
                )
                from utils.supabase_client import (
                    save_lifecycle_snapshot, save_lifecycle_transitions,
                    load_lifecycle_latest,
                )
                import datetime as _dt
                _today   = _dt.date.today()
                _lc_rows = []
                for _, _srow in df_aug.iterrows():
                    _sym = str(_srow.get("Stock", ""))
                    _lr  = lifecycle_from_scanner_row(
                        _srow.to_dict(), symbol=_sym, scan_date=_today
                    )
                    if _lr:
                        _lc_rows.append(vars(_lr))

                if _lc_rows:
                    # Load previous snapshot BEFORE saving new one
                    _prev_df = load_lifecycle_latest()
                    save_lifecycle_snapshot(_lc_rows)

                    # Detect and persist stage transitions
                    import pandas as _pd
                    _curr_df = _pd.DataFrame(_lc_rows)
                    _transitions = detect_transitions(
                        _prev_df, _curr_df, scan_date=_today
                    )
                    if _transitions:
                        save_lifecycle_transitions(_transitions)
            except Exception:
                pass  # non-critical
            # [Restructure 2026-07] Was a persistent full-width st.success()
            # banner that stayed on screen (and pushed everything below it
            # down) until the next scan. A toast confirms the same thing
            # without permanently occupying a row.
            st.toast("Saved to Supabase.", icon="✅")

    _scan_df_for_page = st.session_state.get("scan_df", pd.DataFrame())

    render_scan_results(
        df_aug=_scan_df_for_page,
        summary=st.session_state.get("scan_summary", {}),
        scan_time=st.session_state.get("scan_time", ""),
        supabase_ok=supabase_ok,
        settings=settings,
    )

    # ── Signal Class counts ("Scanner Summary") ─────────────────────────
    if not _scan_df_for_page.empty and "Recommendation" in _scan_df_for_page.columns:
        st.markdown(_sc_counts_html(_scan_df_for_page), unsafe_allow_html=True)

    # [2026-07-27 page split] Scanner page layout: Scanner output above,
    # Options below. DORE is independent of the equity scanner
    # (Principle 2.1) — it runs its own pipeline over the shared F&O
    # universe rather than reading df_aug's OppScore/Recommendation/T1
    # columns, so it renders unconditionally here (not gated on
    # _scan_df_for_page being non-empty). See utils.dore_fo_screener
    # docstring.
    _index_scalp_fragment()      # [2026-12-22] intraday index scalp lane, above the swing DORE section
    _stock_scalp_fragment()      # [2026-12-30] single-stock option scalp (paper)
    _dore_options_panel()


def render_scan_results(df_aug: "pd.DataFrame", summary: dict | None = None,
                         scan_time: str = "", supabase_ok: bool | None = None,
                         settings: dict | None = None) -> None:
    """
    Renders the Elite/Execute/Actionable/Developing/Fib-Pullback/Active-
    Setups tabbed results table for an already-scanned df_aug — no Run
    Scan button, no controls row, just the display. Factored out of
    render() (2026-07-23) so pages/dashboard.py can show this directly,
    unfolded, straight from whatever `live_scanner` already has in
    Supabase — the Dashboard should never need its own "Run Scan" click
    to see the same tables the standalone Scanner page shows.

    render() (above) still calls this itself at the end of a manual Run
    Scan, using its own session_state-held df_aug/summary/scan_time.
    Nothing in here reads or writes session_state keys that render()'s
    own controls-row logic (run_btn, save_db, etc.) depends on.
    """
    summary = summary or {}
    df_aug = _freshen_scan_df(df_aug)   # single source of day %Chg: stale/NaN -> blank everywhere below
    if supabase_ok is None:
        from utils.supabase_client import _is_available
        supabase_ok = _is_available()

    # ── Display ────────────────────────────────────────────────
    # [Dashboard/Scanner split] Market Overview, News Impact, Signal Class
    # counts, Top Gainers, Sector Rotation, and Leadership Rotation all
    # moved to pages/dashboard.py — Scanner shows only what's specific to
    # stock discovery: the Run Scan controls and the Elite/Execute/
    # Actionable/... tables/tabs below. Scanner does not read or write any
    # of Dashboard's session_state keys (those are namespaced "dash_*");
    # the two pages run fully independently of each other in the same
    # browser session.

    if df_aug.empty:
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem;color:#8b949e;">
            <div style="font-size:3rem">📡</div>
            <div style="font-size:1.1rem;margin-top:0.5rem;color:var(--text);">No scan data</div>
            <div style="font-size:0.8rem;margin-top:0.3rem;">Configure settings and click <b>Run Scan</b></div>
        </div>""", unsafe_allow_html=True)
        return

    active_df = (
        df_aug[df_aug["Recommendation"] != "Avoid"]
        if "Recommendation" in df_aug.columns else df_aug
    )

    # ── Active Setups only ───────────────────────────────────────────
    # [2026-09-08, SG request] The ✅ Actionable tab (a raw CV4-tier
    # read off this cycle's scan — Elite/Execute/Actionable rows,
    # independent of whether a plan was ever minted; effectively "Live
    # Scanner" output) and the 🏛️ Five Pillars tab (embedded copy of
    # pages/five_pillars.py's own ranking) are both removed from this
    # page. Active Setups (persisted LS/PB/MOM/FP setup_plans — see
    # _render_active_plans_tab()'s docstring) is now the only thing
    # this page shows; the Skip-tab toggle goes with it, since there's
    # nothing left here for it to be a tab of.
    #
    # Five Pillars is NOT gone from the app — pages/five_pillars.py is
    # still its own standalone page with its own nav entry; only the
    # embedded read-only copy of it that used to live here is removed.
    # elite_df/execute_df/actionable_df/_sc_df()/val_mode/show_skip and
    # the whole Elite/Execute/Actionable/Skip/Five-Pillars rendering
    # branch that used to follow this comment (validation strip,
    # per-stock breakdown, promotion signals, watchlist, CSV download —
    # all of it scoped to those now-removed tabs) are gone with them.
    try:
        from utils.supabase_client import load_open_setup_plans as _load_open_plans_for_count
        # Includes WAITING too — Active Setups is the single merged
        # view of LS/PB/MOM/FP, Status is a visible column rather than
        # an implicit "entered only" filter.
        _open_plans_preview = _load_open_plans_for_count()
    except Exception:
        _open_plans_preview = {}

    # [2026-10-23, SG request] Leadership / Conviction / Entry Quality / Extension
    # summary cards removed from the Dashboard (see git history for _summary_cards).

    st.markdown(
        f'<div class="section-label" style="border-left-color:#58a6ff;color:#58a6ff;">'
        f'📋 ACTIVE SETUPS ({len(_open_plans_preview)})</div>',
        unsafe_allow_html=True,
    )
    _render_active_plans_tab(df_aug, preloaded_plans=_open_plans_preview, settings=settings)
