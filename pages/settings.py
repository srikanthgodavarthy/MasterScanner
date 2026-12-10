"""
pages/settings.py — Settings Page (v8 — full custom chip UI, no Streamlit radio/select)

All categorical choices use custom HTML chip rows rendered via st.components.v1.html()
with JS postMessage back to Streamlit via query params trick. Since direct JS→Python
communication is limited, we use st.session_state + st.button pattern: chips write
their value into a hidden st.session_state key via URL query param on click, and
Streamlit re-renders. We use a simpler approach: render chips as links that set
query params, then read them. Actually simplest: use st.radio with CSS override to
hide Streamlit's native radio styling and inject our own chip appearance.
"""

import os

import streamlit as st
import pandas as pd

from utils.supabase_client import (
    get_client, load_watchlist, save_watchlist,
    add_to_watchlist, remove_from_watchlist,
    load_scan_history, _is_available, SCHEMA_SQL,
)
from utils.scanner_engine import NIFTY500_SYMBOLS
from utils.settings_state import (
    get_persisted_settings, save_setting,
    SCHEMA_SQL as SETTINGS_SCHEMA_SQL,
)

# ══════════════════════════════════════════════════════════════════
#  DEFAULTS — moved to utils/settings_defaults.py (2026-09-29) so
#  app.py can read the same dict instead of duplicating it; see that
#  module's docstring for why.
# ══════════════════════════════════════════════════════════════════
from utils.settings_defaults import DEFAULTS



_TRADING_STYLE_DEFAULTS = {
    "trading_style":       "Balanced",
    "entry_preference":    "Pullback",
    "extension_tolerance": "Normal",
    "min_risk_reward":     "2R",
    "conviction_level":    "Actionable",
}

# ══════════════════════════════════════════════════════════════════
#  CSS  — chips via radio override + custom components
# ══════════════════════════════════════════════════════════════════

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
  --bg0: #0d1117; --bg1: #161b22; --bg2: #1c2333; --bg3: #21262d;
  --border: rgba(255,255,255,0.08);
  --gold: #f5c542; --green: #3fb950; --amber: #d29922;
  --red: #f85149; --blue: #58a6ff; --purple: #a371f7;
  --muted: #8b949e; --text: #e6edf3;
  --mono: 'JetBrains Mono', monospace;
}

/* ── Hide Streamlit radio chrome, replace with chips ── */
div[data-testid="stRadio"] > label { display: none !important; }
div[data-testid="stRadio"] > div[role="radiogroup"] {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: wrap !important;
  gap: 6px !important;
  padding: 0 !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] > label {
  display: inline-flex !important;
  align-items: center !important;
  gap: 0 !important;
  background: var(--bg2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
  padding: 5px 14px !important;
  font-family: var(--mono) !important;
  font-size: 11px !important;
  font-weight: 600 !important;
  color: var(--muted) !important;
  cursor: pointer !important;
  transition: all 0.14s !important;
  white-space: nowrap !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
  border-color: rgba(88,166,255,0.35) !important;
  color: var(--text) !important;
}
/* Hide the native radio dot */
div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
  display: none !important;
}
/* Selected chip */
div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked),
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
  background: rgba(88,166,255,0.12) !important;
  border-color: rgba(88,166,255,0.5) !important;
  color: var(--blue) !important;
}
/* The inner span text */
div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:last-child p {
  font-family: var(--mono) !important;
  font-size: 11px !important;
  font-weight: 600 !important;
  margin: 0 !important;
  line-height: 1 !important;
}

/* ── Section card ── */
.set-card {
  background: var(--bg1);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px 14px;
  margin-bottom: 12px;
}
.set-card-title {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 14px;
  display: flex;
  align-items: center;
  gap: 7px;
}
.set-card-title .dot {
  width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0;
}

/* ── Field label ── */
.f-label {
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 4px;
  margin-top: 10px;
  display: block;
}

/* ── Gate preview ── */
.gate-pre {
  background: #0d1117;
  border: 1px solid #1a3a1a;
  border-radius: 7px;
  padding: 9px 12px;
  font-size: 11px;
  line-height: 1.8;
  color: var(--muted);
  font-family: var(--mono);
  margin-top: 8px;
}
.gate-pre b   { color: var(--blue); }
.gate-pre .ok { color: var(--green); }
.gate-pre .e  { color: var(--red); }

/* ── Slider accent ── */
div[data-testid="stSlider"] div[role="slider"] {
  background: var(--blue) !important;
}

/* ── Divider ── */
.set-divider {
  height: 1px;
  background: var(--border);
  margin: 12px 0;
}

/* ── Status pill ── */
.status-pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 10px; border-radius: 5px;
  font-size: 10px; font-weight: 700;
  font-family: var(--mono);
}
</style>
"""

# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def _g(key, default=None):
    return st.session_state.get(key, DEFAULTS.get(key, default))

def _hydrate_persisted_settings() -> None:
    """
    Seeds THIS session's st.session_state from Neon's persisted
    Settings overrides (utils.settings_state) the first time the
    Settings page renders in it — so a brand-new browser tab/session
    (or a redeploy that wipes in-memory state) shows the last values
    actually saved, not a reset back to DEFAULTS. Runs once per
    session (guarded by "_settings_hydrated"); subsequent reruns of
    this page in the same session leave session_state alone so a
    user's in-progress, not-yet-committed widget edits are never
    silently overwritten by a background refetch.

    Also seeds "_persisted_settings_cache", the snapshot _s() diffs
    against below to decide whether a given render actually changed a
    key (and therefore needs to write to Neon) or is just re-applying
    the same value Streamlit always re-passes into every widget on
    every rerun.
    """
    if st.session_state.get("_settings_hydrated"):
        return
    persisted = get_persisted_settings()
    for k, v in persisted.items():
        if k not in st.session_state:
            st.session_state[k] = v
    st.session_state["_persisted_settings_cache"] = dict(persisted)
    st.session_state["_settings_hydrated"] = True

def _s(key, val):
    st.session_state[key] = val
    # Persist to Neon too, but only on an ACTUAL change — pages/
    # settings.py's tab functions re-run (and re-call _s() for every
    # key) on every Streamlit rerun of this page, not just when the
    # user touches that particular widget, so writing unconditionally
    # here would fire one Neon UPDATE per settings key on every single
    # rerun. Diffing against "_persisted_settings_cache" (the last
    # known-persisted value, falling back to DEFAULTS for a key that's
    # never been saved before) means Neon only gets touched when a
    # value genuinely differs from what's already there.
    cache = st.session_state.setdefault("_persisted_settings_cache", {})
    if cache.get(key, DEFAULTS.get(key)) != val:
        save_setting(key, val)
        cache[key] = val

def _label(text: str) -> None:
    st.markdown(f'<span class="f-label">{text}</span>', unsafe_allow_html=True)

def _card_open(title: str, dot_color: str = "#58a6ff") -> None:
    st.markdown(
        f'<div class="set-card">'
        f'<div class="set-card-title">'
        f'<span class="dot" style="background:{dot_color}"></span>{title}'
        f'</div>',
        unsafe_allow_html=True,
    )

def _card_close() -> None:
    st.markdown('</div>', unsafe_allow_html=True)

def _divider() -> None:
    st.markdown('<div class="set-divider"></div>', unsafe_allow_html=True)

def _gate_pre(html: str) -> None:
    st.markdown(f'<div class="gate-pre">{html}</div>', unsafe_allow_html=True)

def _chip_radio(label_key: str, options: list, session_key: str, default: str) -> str:
    """Chip-styled radio — Streamlit radio with CSS override."""
    current = st.session_state.get(session_key, default)
    idx = options.index(current) if current in options else 0
    val = st.radio(
        label_key,
        options,
        index=idx,
        horizontal=True,
        key=f"_radio_{session_key}",
        label_visibility="collapsed",
    )
    _s(session_key, val)
    return val


# ══════════════════════════════════════════════════════════════════
#  TAB 1 — SCAN  (daily-use controls)
# ══════════════════════════════════════════════════════════════════

def _tab_scan() -> None:

    # ── Trading Style ────────────────────────────────────────────
    _card_open("Trading style", "#58a6ff")

    c1, c2 = st.columns(2)
    with c1:
        _label("Style")
        _chip_radio("Style", ["Aggressive", "Balanced", "Conservative"],
                    "trading_style", "Balanced")

        _label("Entry type")
        _chip_radio("Entry", ["Early", "Pullback", "Breakout"],
                    "entry_preference", "Pullback")

    with c2:
        _label("Min R:R")
        _chip_radio("Min R:R", ["1.5R", "2R", "3R"],
                    "min_risk_reward", "2R")

        _label("Extension tolerance")
        _chip_radio("Extension", ["Very Strict", "Strict", "Normal", "Loose"],
                    "extension_tolerance", "Normal")

    _label("Min conviction")
    _chip_radio("Conviction", ["Watchlist", "Actionable", "High Conviction", "Elite"],
                "conviction_level", "Actionable")

    _card_close()

    # ── Universe ─────────────────────────────────────────────────
    _card_open("Universe", "#a371f7")

    _label("Stock universe")
    universe_mode = _chip_radio(
        "Universe", ["Nifty 500 (default)", "Custom"],
        "universe_mode", "Nifty 500 (default)",
    )

    if universe_mode == "Custom":
        raw = st.text_area(
            "Symbols (one per line, no .NS)",
            value="\n".join(_g("custom_symbols", [])),
            height=80, placeholder="RELIANCE\nTCS\nINFY", key="custom_sym_area",
        )
        symbols = [s.strip().upper() for s in raw.splitlines() if s.strip()]
        _s("custom_symbols", symbols)
        st.caption(f"**{len(symbols)}** custom symbols")
    else:
        symbols = NIFTY500_SYMBOLS
    _s("symbols", symbols)

    c1, c2 = st.columns(2)
    with c1:
        _label("Parallel workers")
        workers = st.slider("Workers", 1, 20, _g("workers"), step=1,
            key="sl_workers", label_visibility="collapsed",
            help="15 saturates yfinance without 429 errors.")
        _s("workers", int(workers))

    with c2:
        _label("Execute threshold")
        exec_thr = st.slider("Execute threshold", 50, 85, _g("execute_threshold"), step=5,
            key="sl_execute_threshold", label_visibility="collapsed",
            help="Composite ≥ this → EXECUTE in Trend regime.")
        _s("execute_threshold", int(exec_thr))

    _card_close()

    # ── Regime gate ──────────────────────────────────────────────
    _card_open("Market regime gate", "#3fb950")

    c1, c2 = st.columns(2)
    with c1:
        nrg = st.toggle("Bull Nifty regime required", value=_g("nifty_regime_filter"),
            key="tog_nifty_regime",
            help="Hard block: Elite/Execute won't fire when Nifty is bearish.")
        _s("nifty_regime_filter", bool(nrg))

    with c2:
        auto_refresh = st.toggle("Auto-refresh", value=_g("auto_refresh"), key="tog_ar")
        _s("auto_refresh", bool(auto_refresh))
        if auto_refresh:
            refresh_mins = st.number_input("Interval (min)", 1, 60, _g("refresh_mins"),
                step=1, key="ni_refresh", label_visibility="collapsed")
            _s("refresh_mins", int(refresh_mins))

    if st.button("🗑️ Clear data cache", key="btn_clear_cache"):
        st.cache_data.clear()
        st.session_state.pop("scan_df", None)
        st.toast("Cache cleared.")

    _card_close()


# ══════════════════════════════════════════════════════════════════
#  TAB 2 — ADVANCED  (gate parameters, rarely changed)
# ══════════════════════════════════════════════════════════════════

def _tab_advanced() -> None:

    st.caption("These parameters control gate logic. Defaults are calibrated for Nifty 500 daily swing trading. Change only if backtesting shows a specific issue.")

    # ── Tier 1 ───────────────────────────────────────────────────
    with st.expander("Tier 1 — Prime gate", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            _label("3-month momentum min %")
            mom3 = st.slider("mom3", 0, 25, _g("t1_mom3"), step=1, key="sl_mom3",
                label_visibility="collapsed")
            _s("t1_mom3", int(mom3))

            _label("Fib upper bound")
            fib_hi = st.select_slider("fib_hi", options=[23.6, 38.2, 50.0],
                value=_g("t1_fib_hi"), key="sl_fib_hi",
                format_func=lambda x: f"{x:.1f}%", label_visibility="collapsed")
            _s("t1_fib_hi", float(fib_hi))

            _label("CCI recovery lookback (bars)")
            cci_w = st.slider("cci_w", 1, 10, _g("t1_cci_window"), step=1,
                key="sl_cci_window", label_visibility="collapsed")
            _s("t1_cci_window", int(cci_w))

            _label("ADX minimum")
            adx_min = st.number_input("ADX min", 10, 40, int(_g("t1_adx_min")),
                step=1, key="ni_adx_min", label_visibility="collapsed")
            _s("t1_adx_min", int(adx_min))

        with c2:
            _label("6-month momentum min %")
            mom6 = st.slider("mom6", 0, 40, _g("t1_mom6"), step=1, key="sl_mom6",
                label_visibility="collapsed")
            _s("t1_mom6", int(mom6))

            _label("Fib lower bound")
            fib_lo = st.select_slider("fib_lo", options=[50.0, 61.8, 78.6],
                value=_g("t1_fib_lo"), key="sl_fib_lo",
                format_func=lambda x: f"{x:.1f}%", label_visibility="collapsed")
            _s("t1_fib_lo", float(fib_lo))

            _label("RS minimum")
            rs_min = st.number_input("RS min", 0.0, 0.1,
                float(_g("t1_rs_min")), step=0.001, format="%.3f",
                key="ni_rs_min", label_visibility="collapsed")
            _s("t1_rs_min", float(rs_min))

        if fib_hi >= fib_lo:
            st.error("Upper bound must be < lower bound (e.g. 38.2 upper, 61.8 lower)")

        _divider()

        c3, c4 = st.columns(2)
        with c3:
            cloud = st.toggle("Require above/inside cloud", value=_g("t1_cloud"), key="tog_cloud")
            _s("t1_cloud", bool(cloud))
            use_adx = st.toggle("Use ADX gate", value=_g("t1_use_adx"), key="tog_use_adx",
                help="Off = use EMA20 slope gate instead.")
            _s("t1_use_adx", bool(use_adx))
        with c4:
            sqz_en = st.toggle("Squeeze boost", value=_g("t1_squeeze_boost"), key="tog_squeeze")
            _s("t1_squeeze_boost", bool(sqz_en))

        if sqz_en:
            sc1, sc2 = st.columns(2)
            with sc1:
                _label("Points on squeeze release")
                sqz_r = st.slider("sqz_r", 0, 30, _g("t1_squeeze_pts"), step=5, key="sl_sqz_r",
                    label_visibility="collapsed")
                _s("t1_squeeze_pts", int(sqz_r))
            with sc2:
                _label("Points when NOT in squeeze")
                sqz_n = st.slider("sqz_n", 0, 15, _g("t1_no_squeeze_pts"), step=5, key="sl_sqz_n",
                    label_visibility="collapsed")
                _s("t1_no_squeeze_pts", int(sqz_n))

        _divider()
        gp_en = st.toggle(
            "🧪 Golden-zone pullback pattern (experimental)",
            value=_g("ENABLE_GOLDEN_PULLBACK_PATTERN"), key="tog_golden_pullback",
            help=(
                "Adds a dedicated Conviction pattern-slot rung for clean Fib golden-zone "
                "pullbacks (in_golden / in_golden_relaxed + controlled volume), independent "
                "of CCI recovery state. Targets Watch-stuck setups currently scoring "
                "pattern=8 only because no other pattern condition fires. "
                "Off by default — run 2-4 weeks of backtests before enabling for live scans."
            ),
        )
        _s("ENABLE_GOLDEN_PULLBACK_PATTERN", bool(gp_en))

        sg_en = st.toggle(
            "🧪 Structural gate — Decision Engine checkpoint (experimental)",
            value=_g("ENABLE_STRUCTURAL_GATE"), key="tog_structural_gate",
            help=(
                "Before Promotion Engine evaluates timing on an Actionable setup, "
                "checks Decision Engine's structural read: forces Skip on a hard "
                "stop (t4_hard_stop/hard_stop), and downgrades to Watch when "
                "Lifecycle == EXTENDED or AVOID — catching chase-risk and "
                "structural-failure cases CV1's own EQ cap doesn't fully cover. "
                "Only ever downgrades, never upgrades, a tier. "
                "Off by default — run the 1,732-trade backtest with this on vs "
                "off before enabling for live scans, since it changes which "
                "setups reach Execute/Elite."
            ),
        )
        _s("ENABLE_STRUCTURAL_GATE", bool(sg_en))

        ps1, ps2 = st.columns(2)
        with ps1:
            _label("Persistent strength bonus")
            ps_w = st.slider("ps_w", 5, 30, _g("t1_ps_weight"), step=5, key="sl_ps_weight",
                label_visibility="collapsed")
            _s("t1_ps_weight", int(ps_w))
        with ps2:
            _label("Persistent strength penalty")
            ps_p = st.slider("ps_p", -20, 0, _g("t1_ps_penalty"), step=5, key="sl_ps_penalty",
                label_visibility="collapsed")
            _s("t1_ps_penalty", int(ps_p))

        # Gate preview
        strength_str = f"ADX > {_g('t1_adx_min')}" if _g("t1_use_adx") else "EMA20 slope positive"
        cloud_str    = " AND above/inside cloud" if _g("t1_cloud") else " (cloud OFF)"
        nifty_str    = " AND nifty_regime=bull" if _g("nifty_regime_filter") else ""
        _gate_pre(
            f'<b>Path A — Pullback to structure</b><br>'
            f'trend_up <span class="ok">AND</span> in_golden [{_g("t1_fib_lo"):.1f}%..{_g("t1_fib_hi"):.1f}%]{cloud_str}<br>'
            f'<span class="ok">AND</span> cci_recovery (crossed &gt; {_g("cci_os")} in last <b>{_g("t1_cci_window")}</b> bars)<br>'
            f'<span class="ok">AND</span> mom3 &gt; <b>{_g("t1_mom3")}%</b> '
            f'<span class="ok">AND</span> mom6 &gt; <b>{_g("t1_mom6")}%</b><br>'
            f'<span class="ok">AND</span> {strength_str} '
            f'<span class="ok">AND</span> rs_5bar &gt; <b>{_g("t1_rs_min"):.3f}</b>{nifty_str}'
        )

    # ── EMA Periods — Leadership ────────────────────────────────
    with st.expander("EMA Periods — Leadership", expanded=False):
        st.caption(
            "Feeds build_indicators()'s fast/mid/slow EMA series — trend "
            "structure, EMA alignment, EMA20-slope gate, trend age, and "
            "the EMA distance columns all derive from these three. "
            "Defaults (20/50/200) match every backtest this scanner has "
            "been tuned against — change with care."
        )
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            _label("Fast EMA period")
            ema_fast = st.number_input("Fast EMA", 5, 100, int(_g("ema_fast_period")),
                step=1, key="ni_ema_fast", label_visibility="collapsed")
            _s("ema_fast_period", int(ema_fast))
        with ec2:
            _label("Mid EMA period")
            ema_mid = st.number_input("Mid EMA", 10, 150, int(_g("ema_mid_period")),
                step=1, key="ni_ema_mid", label_visibility="collapsed")
            _s("ema_mid_period", int(ema_mid))
        with ec3:
            _label("Slow EMA period")
            ema_slow = st.number_input("Slow EMA", 50, 300, int(_g("ema_slow_period")),
                step=5, key="ni_ema_slow", label_visibility="collapsed")
            _s("ema_slow_period", int(ema_slow))

        if not (ema_fast < ema_mid < ema_slow):
            st.error("Periods must be strictly increasing: fast < mid < slow.")

    # ── RS vs Sector ─────────────────────────────────────────────
    with st.expander("RS vs Sector (Leadership)", expanded=False):
        st.caption(
            "OFF by default. When on, the scan builds a leave-one-out "
            "peer-basket benchmark per sector (utils/sector_map.py) and "
            "scores each stock's RS vs Sector against it. Fixed as of "
            "2026-08-06 to trim each peer to a bounded recent window "
            "before rebasing (was: full multi-year history for up to "
            "~300 symbols every scan — caused a production RAM spike / "
            "skipped scans). Test on a small universe before enabling "
            "on a full production scan."
        )
        sector_rs_on = st.toggle("Enable RS vs Sector", value=bool(_g("enable_sector_rs")),
            key="tg_enable_sector_rs")
        _s("enable_sector_rs", bool(sector_rs_on))

    # ── EMA Periods — DORE Engine ───────────────────────────────
    with st.expander("EMA Periods — DORE Engine", expanded=False):
        st.caption(
            "Shared by DORE's Stage 1 daily Trend Engine and Stage 2 "
            "intraday Execution Engine (EMA alignment, slope, fresh "
            "crossover/crossunder, pullback/rejection reads). Defaults "
            "are 9/21 — change with care, since Stage 1's "
            "trend_ema_slope_flat_pct threshold above was calibrated "
            "against the default fast period."
        )
        dc1, dc2 = st.columns(2)
        with dc1:
            _label("Fast EMA period")
            dore_ema_fast = st.number_input("DORE Fast EMA", 3, 50, int(_g("dore_ema_fast_period")),
                step=1, key="ni_dore_ema_fast", label_visibility="collapsed")
            _s("dore_ema_fast_period", int(dore_ema_fast))
        with dc2:
            _label("Slow EMA period")
            dore_ema_slow = st.number_input("DORE Slow EMA", 5, 100, int(_g("dore_ema_slow_period")),
                step=1, key="ni_dore_ema_slow", label_visibility="collapsed")
            _s("dore_ema_slow_period", int(dore_ema_slow))

        if not (dore_ema_fast < dore_ema_slow):
            st.error("Periods must be strictly increasing: fast < slow.")

        # DORE reads its config from st.session_state["dore_settings"]
        # (utils.dore_fo_screener._load_settings() / utils.fo_scan.
        # _load_settings()) rather than the flat per-key session_state
        # pattern the rest of this page uses — merge these two in
        # immediately so a scan started right after this edit picks
        # them up without needing a page reload.
        _dore_settings = dict(st.session_state.get("dore_settings", {}))
        _dore_settings["ema_fast_period"] = int(dore_ema_fast)
        _dore_settings["ema_slow_period"] = int(dore_ema_slow)
        st.session_state["dore_settings"] = _dore_settings

    # ── EMA Periods — DORE Leadership ───────────────────────────
    with st.expander("EMA Periods — DORE Leadership", expanded=False):
        st.caption(
            "Independent fast/mid/slow EMA triad for DORE, kept separate "
            "from both the Live Scanner's Leadership EMA block above and "
            "DORE's own Stage 1/2 trend-engine EMAs in the expander above "
            "this one. Changing one of these three never affects the "
            "other two EMA blocks. Defaults: 9 / 21 / 50."
        )
        lc1, lc2, lc3 = st.columns(3)
        with lc1:
            _label("Fast EMA period")
            dore_ls_fast = st.number_input("DORE Leadership Fast EMA", 3, 100,
                int(_g("dore_leadership_fast_ema")), step=1,
                key="ni_dore_ls_fast", label_visibility="collapsed")
            _s("dore_leadership_fast_ema", int(dore_ls_fast))
        with lc2:
            _label("Mid EMA period")
            dore_ls_mid = st.number_input("DORE Leadership Mid EMA", 5, 150,
                int(_g("dore_leadership_mid_ema")), step=1,
                key="ni_dore_ls_mid", label_visibility="collapsed")
            _s("dore_leadership_mid_ema", int(dore_ls_mid))
        with lc3:
            _label("Slow EMA period")
            dore_ls_slow = st.number_input("DORE Leadership Slow EMA", 10, 300,
                int(_g("dore_leadership_slow_ema")), step=1,
                key="ni_dore_ls_slow", label_visibility="collapsed")
            _s("dore_leadership_slow_ema", int(dore_ls_slow))

        if not (dore_ls_fast < dore_ls_mid < dore_ls_slow):
            st.error("Periods must be strictly increasing: fast < mid < slow.")

        _dore_settings = dict(st.session_state.get("dore_settings", {}))
        _dore_settings["dore_leadership_fast_ema"] = int(dore_ls_fast)
        _dore_settings["dore_leadership_mid_ema"]  = int(dore_ls_mid)
        _dore_settings["dore_leadership_slow_ema"] = int(dore_ls_slow)
        st.session_state["dore_settings"] = _dore_settings

    # ── Tier 2 ───────────────────────────────────────────────────
    with st.expander("Tier 2 — Compression breakout", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            _label("Compression window (bars)")
            comp_bars = st.slider("comp", 5, 20, _g("t2_comp_bars"), step=1,
                key="sl_comp_bars", label_visibility="collapsed")
            _s("t2_comp_bars", int(comp_bars))

            _label("CCI breakout threshold")
            cci_ob_t2 = st.slider("cci_ob_t2", 50, 200, _g("cci_ob"), step=10,
                key="sl_t2_cci_ob", label_visibility="collapsed")
            _s("cci_ob", int(cci_ob_t2))

        with c2:
            _label("ATR compression ratio")
            atr_ratio = st.slider("atr", 60, 95, int(_g("t2_atr_ratio") * 100), step=5,
                key="sl_atr_ratio", label_visibility="collapsed", format="%d%%")
            _s("t2_atr_ratio", atr_ratio / 100.0)

            _label("Volume expansion (× avg)")
            vol_mult = st.slider("vol", 10, 30, int(_g("t2_vol_mult") * 10), step=1,
                key="sl_vol_mult", label_visibility="collapsed")
            _s("t2_vol_mult", vol_mult / 10.0)

        _gate_pre(
            f'<b>Tier 2 — Compression breakout</b><br>'
            f'prev ATR &lt; SMA({_g("t2_comp_bars")}) × {_g("t2_atr_ratio"):.2f} AND price breaks base high<br>'
            f'<span class="ok">AND</span> CCI &gt; {_g("cci_ob")} AND rising<br>'
            f'<span class="ok">AND</span> volume &gt; avg × <b>{_g("t2_vol_mult"):.1f}</b><br>'
            f'<span class="e">HARD BLOCK</span> trend_phase == EXTENDED'
        )

    # ── CCI ──────────────────────────────────────────────────────
    with st.expander("CCI parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            _label("Period")
            cci_len = st.number_input("Period", 5, 50, _g("cci_len"), step=1,
                key="ni_cci_len", label_visibility="collapsed")
            _s("cci_len", int(cci_len))
        with c2:
            _label("Overbought level")
            cci_ob = st.number_input("OB", 50, 300, _g("cci_ob"), step=10,
                key="ni_cci_ob", label_visibility="collapsed")
            _s("cci_ob", int(cci_ob))
        with c3:
            _label("Oversold level")
            cci_os = st.number_input("OS", -300, -50, _g("cci_os"), step=10,
                key="ni_cci_os", label_visibility="collapsed")
            _s("cci_os", int(cci_os))

    # ── Backtest ─────────────────────────────────────────────────
    with st.expander("Backtest parameters", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            _label("Hold days")
            hold_days = st.slider("Hold days", 5, 60, _g("hold_days"), step=5,
                key="sl_hold", label_visibility="collapsed")
            _s("hold_days", int(hold_days))
        with c2:
            _label("Min score (display filter)")
            min_score = st.slider("Min score", 50, 85, _g("min_score"), step=5,
                key="sl_min_score", label_visibility="collapsed")
            _s("min_score", int(min_score))

        _label("Backtest R:R admission floor")
        bt_min_rr = st.slider("Backtest min R:R", 1.0, 4.0, float(_g("backtest_min_rr")),
            step=0.1, key="sl_backtest_min_rr", label_visibility="collapsed",
            help="Independent of Promotion Engine's R:R gates below — this is the "
                 "backtest's own population filter (utils/backtest_engine.py Gate 3).")
        _s("backtest_min_rr", float(bt_min_rr))

    # ── CV4 tier thresholds, promotion engine & audit switches ───
    # CV4 (utils/conviction_score_v1.py V4_THRESHOLD_DEFAULTS) is the LIVE
    # gate: classify_tier_v4() only ever reads "v4_*" keys. The v3 grid
    # that used to sit here wrote "v3_*" keys that the live scanner never
    # reads, so editing it silently did nothing.
    with st.expander("CV4 — Tier & Promotion thresholds (LIVE)", expanded=False):
        st.markdown(
            "<small style='color:#8b949e'>These are the floors the Live Scanner "
            "and Run Scan actually use (<code>classify_tier_v4</code>). Defaults are "
            "NOT backtest-fit. Changes apply on next Run Scan or Backtest.</small>",
            unsafe_allow_html=True,
        )
        st.markdown("**Tier floors** (Leadership / Conviction / Entry Quality / Composite — AND-gated per row)")

        _V4_TIER_ROWS = ["Elite", "Execute", "Actionable"]
        _V4_TIER_KEY  = {"Elite": "elite", "Execute": "execute", "Actionable": "actionable"}
        _v4_tier_df = pd.DataFrame(
            {
                "Leadership":    [int(_g(f"v4_{_V4_TIER_KEY[r]}_leadership_min"))    for r in _V4_TIER_ROWS],
                "Conviction":    [int(_g(f"v4_{_V4_TIER_KEY[r]}_conviction_min"))    for r in _V4_TIER_ROWS],
                "Entry Quality": [int(_g(f"v4_{_V4_TIER_KEY[r]}_entry_quality_min")) for r in _V4_TIER_ROWS],
                "Composite":     [int(_g(f"v4_{_V4_TIER_KEY[r]}_composite_min"))     for r in _V4_TIER_ROWS],
            },
            index=_V4_TIER_ROWS,
        )
        _v4_edited = st.data_editor(
            _v4_tier_df,
            key="de_v4_tier_floors",
            width='stretch',
            column_config={
                col: st.column_config.NumberColumn(col, min_value=0, max_value=100, step=1)
                for col in _v4_tier_df.columns
            },
        )
        for _r in _V4_TIER_ROWS:
            _tk = _V4_TIER_KEY[_r]
            _s(f"v4_{_tk}_leadership_min",    int(_v4_edited.loc[_r, "Leadership"]))
            _s(f"v4_{_tk}_conviction_min",    int(_v4_edited.loc[_r, "Conviction"]))
            _s(f"v4_{_tk}_entry_quality_min", int(_v4_edited.loc[_r, "Entry Quality"]))
            _s(f"v4_{_tk}_composite_min",     int(_v4_edited.loc[_r, "Composite"]))
        _ar = _v4_edited.loc["Actionable"]
        _implied = (_ar["Leadership"] + _ar["Conviction"] + _ar["Entry Quality"]) / 3
        st.caption(
            f"Composite is the equal-weight mean of the three pillars. Actionable's "
            f"per-pillar floors already imply a composite of {_implied:.1f}; a "
            f"Composite floor above that is the binding one."
        )

        _divider()
        st.markdown("**Watch floor** (base funnel — strict AND across all three)")
        c1, c2, c3 = st.columns(3)
        with c1:
            _label("Watch: Leadership ≥")
            v = st.number_input("Watch Leadership", 0, 100, int(_g("v4_watch_leadership_min")),
                step=5, key="ni_v4_watch_ls", label_visibility="collapsed")
            _s("v4_watch_leadership_min", int(v))
        with c2:
            _label("Watch: Conviction ≥")
            v = st.number_input("Watch Conviction", 0, 100, int(_g("v4_watch_conviction_min")),
                step=5, key="ni_v4_watch_cv", label_visibility="collapsed")
            _s("v4_watch_conviction_min", int(v))
        with c3:
            _label("Watch: Entry Quality ≥")
            v = st.number_input("Watch Entry Quality", 0, 100, int(_g("v4_watch_entry_quality_min")),
                step=5, key="ni_v4_watch_eq", label_visibility="collapsed")
            _s("v4_watch_entry_quality_min", int(v))

        _divider()
        st.markdown(
            "**Promotion Engine** (utils/promotion_engine.py) — Promo Score "
            "and R:R thresholds are all plain overrides, freely adjustable "
            "in either direction."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            _label("Execute Promo Score ≥")
            v = st.slider("Promo Execute", 0, 100, int(_g("promo_execute_score_min")),
                step=5, key="sl_promo_exec", label_visibility="collapsed")
            _s("promo_execute_score_min", int(v))
        with c2:
            _label("Elite Promo Score ≥")
            v = st.slider("Promo Elite", 0, 100, int(_g("promo_elite_score_min")),
                step=5, key="sl_promo_elite", label_visibility="collapsed")
            _s("promo_elite_score_min", int(v))
        with c3:
            _label("Elite R:R ≥")
            v = st.slider("Promo Elite RR", 1.0, 5.0, float(_g("promo_min_rr_elite")),
                step=0.1, key="sl_promo_elite_rr", label_visibility="collapsed")
            _s("promo_min_rr_elite", float(v))

        _divider()
        st.markdown("**Universe-wide promo bypass** (2026-10-05 audit)")
        st.caption(
            "The bypass lets timing signals (stoch / LL spring / VWAP / volume) lift a "
            "stock to Execute/Elite without the quality floors. Since the audit it "
            "requires Leadership ≥ the value below; 0 restores the old no-floor behaviour."
        )
        c1, c2 = st.columns(2)
        with c1:
            _label("Enable promo bypass")
            v = st.toggle("Promo bypass", value=bool(_g("promo_bypass_enabled", True)),
                key="w_promo_bypass_enabled")
            _s("promo_bypass_enabled", bool(v))
        with c2:
            _label("Bypass min Leadership")
            v = st.number_input("Bypass min Leadership", 0, 100,
                int(_g("promo_bypass_min_leadership", 50)), step=5,
                key="ni_promo_bypass_min_ls", label_visibility="collapsed")
            _s("promo_bypass_min_leadership", int(v))

    with st.expander("CV4 — audit A/B switches (restore pre-2026-10-05 scoring)", expanded=False):
        st.caption(
            "Each switch ON restores the old behaviour exactly. All CV4 de-dup "
            "switches ON + extension legacy weights ON = byte-identical to the "
            "pre-audit scorer. Use to test whether the audit changes are why "
            "recommendations dried up."
        )
        _CV4_SWITCHES = [
            ("cv4_legacy_ls_rs_momentum",        "Leadership also scores rs_momentum (+3)"),
            ("cv4_legacy_ls_regime",             "Leadership also scores Nifty regime (+7)"),
            ("cv4_legacy_ls_sector_direction",   "Leadership Market/Sector ignores the 3-point daily direction (weekly sector strength only)"),
            ("cv4_legacy_ls_market_sector",      "Leadership Market/Sector uses stock-vs-sector RS (old) instead of weekly sector strength"),
            ("cv4_legacy_ls_trend_overlap",      "Leadership double-counts EMA20>EMA50"),
            ("cv4_legacy_cv_volume",             "Conviction also scores today's volume (+10)"),
            ("cv4_legacy_cv_cci",                "Conviction also scores CCI recovery (+3)"),
            ("cv4_legacy_ls_trend_age",          "Old stepped trend-age ladder"),
            ("cv4_legacy_sector_missing_credit", "Missing sector data earns 9 pts (not 5)"),
            ("ext_legacy_weights",               "Extension weights 25/20/15/15/15 (not 28/22/17/17/16)"),
        ]
        for _k, _lbl in _CV4_SWITCHES:
            v = st.toggle(_lbl, value=bool(_g(_k, False)), key=f"w_{_k}")
            _s(_k, bool(v))

    with st.expander("Legacy CV1 v3 thresholds — backtest comparison only (NOT live)", expanded=False):
        st.markdown(
            "<small style='color:#f0883e'>These <code>v3_*</code> keys only feed the "
            "backtest engine's legacy v3 comparison path. They do NOT affect the "
            "Live Scanner or Run Scan.</small>",
            unsafe_allow_html=True,
        )
        _V3_TIER_ROWS = ["Elite", "Execute", "Actionable", "Developing"]
        _V3_TIER_KEY  = {"Elite": "elite", "Execute": "execute",
                         "Actionable": "actionable", "Developing": "developing"}
        _v3_tier_df = pd.DataFrame(
            {
                "Leadership":    [int(_g(f"v3_{_V3_TIER_KEY[r]}_leadership_min"))    for r in _V3_TIER_ROWS],
                "Conviction":    [int(_g(f"v3_{_V3_TIER_KEY[r]}_conviction_min"))    for r in _V3_TIER_ROWS],
                "Entry Quality": [int(_g(f"v3_{_V3_TIER_KEY[r]}_entry_quality_min")) for r in _V3_TIER_ROWS],
                "Composite":     [int(_g(f"v3_{_V3_TIER_KEY[r]}_composite_min"))     for r in _V3_TIER_ROWS],
            },
            index=_V3_TIER_ROWS,
        )
        _v3_edited = st.data_editor(
            _v3_tier_df,
            key="de_v3_tier_floors",
            width='stretch',
            column_config={
                col: st.column_config.NumberColumn(col, min_value=0, max_value=100, step=1)
                for col in _v3_tier_df.columns
            },
        )
        for _r in _V3_TIER_ROWS:
            _tk = _V3_TIER_KEY[_r]
            _s(f"v3_{_tk}_leadership_min",    int(_v3_edited.loc[_r, "Leadership"]))
            _s(f"v3_{_tk}_conviction_min",    int(_v3_edited.loc[_r, "Conviction"]))
            _s(f"v3_{_tk}_entry_quality_min", int(_v3_edited.loc[_r, "Entry Quality"]))
            _s(f"v3_{_tk}_composite_min",     int(_v3_edited.loc[_r, "Composite"]))
        c1, c2, c3 = st.columns(3)
        for _col, _lab, _k, _nk in (
            (c1, "Watch: Leadership ≥", "v3_watch_leadership_min", "ni_v3_watch_ls"),
            (c2, "Watch: Conviction ≥", "v3_watch_conviction_min", "ni_v3_watch_cv"),
            (c3, "Watch: Entry Quality ≥", "v3_watch_entry_quality_min", "ni_v3_watch_eq"),
        ):
            with _col:
                _label(_lab)
                v = st.number_input(_lab, 0, 100, int(_g(_k)), step=5, key=_nk,
                                    label_visibility="collapsed")
                _s(_k, int(v))

    # ── Institutional Continuation (VWAP Reclaim) ────────────────
    with st.expander("Institutional Continuation", expanded=False):
        st.markdown(
            "<small style='color:#8b949e'>Controls the VWAP Reclaim + Stochastic "
            "Confluence pattern in the Momentum Pillar. All parameters apply to "
            "the Five Pillars scanner and backtest engine.</small>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            _label("Enable VWAP Reclaim scoring")
            ic_enable = st.toggle("Enable VWAP Reclaim", value=_g("ic_enable_vwap_reclaim"),
                key="w_ic_enable_vwap_reclaim")
            _s("ic_enable_vwap_reclaim", bool(ic_enable))

            _label("Enable VWAP / Stoch Confluence bonus")
            ic_conf = st.toggle("Enable Confluence", value=_g("ic_enable_vwap_stoch_conf"),
                key="w_ic_enable_vwap_stoch_conf")
            _s("ic_enable_vwap_stoch_conf", bool(ic_conf))

            _label("VWAP Touch ATR Multiple")
            ic_atr_mult = st.slider("ATR Mult", 0.05, 1.0,
                float(_g("ic_vwap_touch_atr_mult")), step=0.05,
                key="w_ic_vwap_touch_atr_mult", label_visibility="collapsed")
            _s("ic_vwap_touch_atr_mult", float(ic_atr_mult))

            _label("VWAP Touch Lookback (bars)")
            ic_lookback = st.slider("Lookback", 1, 10,
                int(_g("ic_vwap_touch_lookback")), step=1,
                key="w_ic_vwap_touch_lookback", label_visibility="collapsed")
            _s("ic_vwap_touch_lookback", int(ic_lookback))

            _label("Reaction Max ATR (100 = this many ATRs)")
            ic_rxn_cap = st.slider("Reaction Max ATR", 0.5, 4.0,
                float(_g("ic_reaction_max_atr")), step=0.25,
                key="w_ic_reaction_max_atr", label_visibility="collapsed")
            _s("ic_reaction_max_atr", float(ic_rxn_cap))

            _label("Confluence Window (bars)")
            ic_conf_bars = st.slider("Confluence Window", 1, 5,
                int(_g("ic_confluence_window")), step=1,
                key="w_ic_confluence_window", label_visibility="collapsed")
            _s("ic_confluence_window", int(ic_conf_bars))

        with c2:
            _label("Require EMA20 > EMA50 (trend filter)")
            ic_ema_trend = st.toggle("Require EMA Trend", value=_g("ic_require_ema_trend"),
                key="w_ic_require_ema_trend")
            _s("ic_require_ema_trend", bool(ic_ema_trend))

            _label("Require Rising VWAP")
            ic_rvwap = st.toggle("Require Rising VWAP", value=_g("ic_require_rising_vwap"),
                key="w_ic_require_rising_vwap")
            _s("ic_require_rising_vwap", bool(ic_rvwap))

            _label("Require Bullish Return Candle")
            ic_bull = st.toggle("Require Bullish Return", value=_g("ic_require_bullish_return"),
                key="w_ic_require_bullish_return")
            _s("ic_require_bullish_return", bool(ic_bull))

            _label("Minimum Reaction Score (0–100)")
            ic_min_rs = st.slider("Min Reaction Score", 0, 80,
                int(_g("ic_min_reaction_score")), step=5,
                key="w_ic_min_reaction_score", label_visibility="collapsed")
            _s("ic_min_reaction_score", int(ic_min_rs))

            _label("Momentum Weight (pts for VWAP Reclaim Quality)")
            ic_mom_w = st.slider("Momentum Weight", 5, 25,
                int(_g("ic_momentum_weight")), step=1,
                key="w_ic_momentum_weight", label_visibility="collapsed")
            _s("ic_momentum_weight", int(ic_mom_w))

            _label("Confluence Weight (pts for VWAP/Stoch confluence)")
            ic_conf_w = st.slider("Confluence Weight", 0, 20,
                int(_g("ic_confluence_weight")), step=1,
                key="w_ic_confluence_weight", label_visibility="collapsed")
            _s("ic_confluence_weight", int(ic_conf_w))


# ══════════════════════════════════════════════════════════════════
#  TAB 3 — SYSTEM
# ══════════════════════════════════════════════════════════════════

def _tab_system() -> None:
    supabase_ok = _is_available()

    # ── Scanner Data Source ─────────────────────────────────────────
    # Which OHLCV provider the Scanner/Backtest history fetch (see
    # utils/history_store.get_history) uses. "upstox" requires
    # UPSTOX_ACCESS_TOKEN in secrets/.env — see utils/upstox_client.py.
    # Each source has its own on-disk + Supabase cache namespace, so
    # switching sources here does not invalidate anything already
    # cached under the other source.
    #
    # 2026-07-17: renamed from "Data Source" to "Scanner Data Source" and
    # scoped explicitly to the Scanner Engine pipeline — this setting
    # affects OHLCV/EMA/RSI/ATR/ADX/CCI/Relative Strength/Leadership/
    # Conviction/Entry Quality/Overall Score/Trend Phase/Fib/Categories/
    # Backtesting/Alerts/Setup Lifecycle, and nothing else. Market
    # Intelligence (Nifty/Bank Nifty/Sensex live price, option chain, OI,
    # PCR, premiums, Market Bias, DORE inputs) always uses Upstox and does
    # not read this setting at all — see utils/scanner_engine.py's
    # fetch_nifty()/fetch_sensex_ohlcv()/fetch_banknifty_ohlcv() docstrings
    # for exactly which call sites use which source and why.
    _label("Scanner Data Source")
    _SOURCE_OPTIONS = {
        "yfinance": "📈 Yahoo Finance (Default / Recommended)",
        "upstox":   "🟠 Upstox (Experimental)",
    }
    _cur_source = _g("data_source", "yfinance")
    _source_choice = st.selectbox(
        "Scanner Data Source",
        options=list(_SOURCE_OPTIONS.keys()),
        format_func=lambda k: _SOURCE_OPTIONS[k],
        index=list(_SOURCE_OPTIONS.keys()).index(_cur_source) if _cur_source in _SOURCE_OPTIONS else 0,
        key="w_data_source",
        label_visibility="collapsed",
    )
    _s("data_source", _source_choice)
    if _source_choice == "upstox":
        from utils.upstox_client import get_upstox_token, is_token_expired
        if not get_upstox_token():
            st.error(
                "No UPSTOX_ACCESS_TOKEN found in secrets/.env. The Scanner "
                "will fall back to Yahoo Finance for this run."
            )
        elif is_token_expired():
            st.warning(
                "Upstox token looks expired (past its 3:30 AM IST cutoff). "
                "Re-auth on the Data Source Check page, or the Scanner will "
                "fall back to Yahoo Finance for this run."
            )
        else:
            st.caption("Upstox token OK.")
    st.caption(
        "Which provider the Scanner Engine (OHLCV, indicators, scoring, "
        "categories, backtesting) pulls daily candles from. Upstox gives "
        "unadjusted closes and needs a fresh token every day — see the "
        "Data Source Check page to verify before switching."
    )
    st.info(
        "🟠 Market Intelligence (Nifty, Bank Nifty, Sensex, OI and "
        "Premiums) always uses Upstox and is independent of this setting.",
        icon="ℹ️",
    )

    # ── Default Backtest Engine ───────────────────────────────────
    # Persists which signal source the Backtest page opens with. The
    # Backtest page's own selector still allows a per-run override —
    # this only sets the default so it doesn't reset to Scanner every
    # session.
    _label("Default Backtest Engine")
    _ENGINE_OPTIONS = {
        "scanner":      "📡 Scanner (Decision Engine)",
        "five_pillars": "🏛️ Five Pillars",
        "cci_master":   "📐 CCI Master",
        "pre_breakout": "🎯 Pre-Breakout",
    }
    _cur_engine = _g("bt_default_engine", "scanner")
    _engine_choice = st.selectbox(
        "Default Backtest Engine",
        options=list(_ENGINE_OPTIONS.keys()),
        format_func=lambda k: _ENGINE_OPTIONS[k],
        index=list(_ENGINE_OPTIONS.keys()).index(_cur_engine) if _cur_engine in _ENGINE_OPTIONS else 0,
        key="w_bt_default_engine",
        label_visibility="collapsed",
    )
    _s("bt_default_engine", _engine_choice)
    st.caption(
        "Which engine the Backtest page's Signal Source defaults to. "
        "Five Pillars and Scanner (Decision Engine) use different scoring "
        "logic — pick whichever you're actively iterating on."
    )

    # ── Scan Scheduling — market-hours gate ─────────────────────────
    # Controls utils.system_state.should_scheduler_run()'s market-hours
    # gate. DB-backed (system_state.market_hours_gate_enabled), not
    # session_state — this needs to reach scheduler/scan_worker.py (a
    # standalone process, when deployed that way) and
    # utils.inprocess_scheduler alike, neither of which shares this
    # page's Streamlit session. Every process re-checks it at its own
    # cycle boundary, so a change here takes effect within one cycle
    # (up to ~5 min for the live_scanner sub-scheduler), no redeploy.
    with st.expander("⏱️ Scan Scheduling", expanded=False):
        from utils.system_state import (
            get_market_hours_gate_enabled, set_market_hours_gate_enabled,
        )
        _env_override = os.environ.get("MARKET_HOURS_GATE_ENABLED")
        _gate_on = get_market_hours_gate_enabled()

        _label("Restrict background scanning to NSE market hours")
        restrict = st.checkbox(
            "Restrict background scanning to NSE market hours "
            "(09:15\u201315:30 IST, Mon\u2013Fri)",
            value=_gate_on,
            key="w_market_hours_gate",
            disabled=_env_override in ("0", "1"),
            label_visibility="collapsed",
        )
        st.caption(
            "On (default): the background scan worker — Market Intelligence, "
            "F&O/DORE, and the Live Scanner sub-scheduler — pauses outside "
            "market hours to avoid burning Neon compute for zero new data. "
            "Off: it keeps scanning post-market, pre-market, and on "
            "weekends too — useful for after-hours testing/debugging, but "
            "runs the scan worker (and Neon usage) 24/7."
        )

        if _env_override in ("0", "1"):
            st.warning(
                f"MARKET_HOURS_GATE_ENABLED={_env_override} is set in the "
                "deployment environment and overrides this checkbox until "
                "it's removed.",
                icon="⚠️",
            )
        else:
            if restrict != _gate_on:
                set_market_hours_gate_enabled(restrict)
                st.success(
                    "✅ Saved — the scan worker will pick this up at its "
                    "next cycle boundary."
                )
                st.rerun()
            if not _gate_on:
                st.info(
                    "Post-market scanning is currently **ON** — the scan "
                    "worker is running outside NSE market hours too.",
                    icon="ℹ️",
                )

    # Connection status
    if supabase_ok:
        st.markdown(
            '<span class="status-pill" style="background:rgba(63,185,80,0.12);'
            'border:1px solid rgba(63,185,80,0.4);color:#3fb950">'
            '● Supabase connected</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill" style="background:rgba(248,81,73,0.1);'
            'border:1px solid rgba(248,81,73,0.35);color:#f85149">'
            '● Supabase not configured</span>',
            unsafe_allow_html=True,
        )
        st.code(
            'SUPABASE_URL = "https://xxx.supabase.co"\n'
            'SUPABASE_KEY = "your-anon-key"',
            language="toml",
        )
        st.caption("Add the above to `.streamlit/secrets.toml`")

    from utils.openai_client import _is_available as _openai_ok
    if _openai_ok():
        st.markdown(
            '<span class="status-pill" style="background:rgba(63,185,80,0.12);'
            'border:1px solid rgba(63,185,80,0.4);color:#3fb950">'
            '● Agent (OpenAI) connected</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill" style="background:rgba(248,81,73,0.1);'
            'border:1px solid rgba(248,81,73,0.35);color:#f85149">'
            '● Agent (OpenAI) not configured</span>',
            unsafe_allow_html=True,
        )
        st.code(
            'OPENAI_API_KEY = "sk-..."\n'
            'OPENAI_MODEL = "gpt-4o-mini"   # optional',
            language="toml",
        )
        st.caption("Add the above to `.streamlit/secrets.toml` to enable the 🤖 Agent tab")

    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    with st.expander("📋 Watchlist", expanded=False):
        if "watchlist_loaded" not in st.session_state:
            st.session_state["watchlist"] = load_watchlist() if supabase_ok else []
            st.session_state["watchlist_loaded"] = True

        wl = st.session_state.get("watchlist", [])
        if wl:
            wl_df = pd.DataFrame(wl)[["symbol", "notes"]].rename(
                columns={"symbol": "Symbol", "notes": "Notes"})
            st.dataframe(wl_df, width='stretch', hide_index=True, height=140)

        bulk_raw = st.text_area("Symbols (one per line)",
            value="\n".join(w["symbol"] for w in wl),
            height=80, key="bulk_wl", label_visibility="collapsed")

        wl_c1, wl_c2 = st.columns([1, 1])
        with wl_c1:
            if st.button("💾 Save Watchlist", type="primary", key="btn_save_wl"):
                new_syms = [s.strip().upper() for s in bulk_raw.splitlines() if s.strip()]
                if supabase_ok:
                    ok = save_watchlist(new_syms)
                    if ok:
                        st.session_state["watchlist"] = load_watchlist()
                        st.success(f"✅ Saved {len(new_syms)} symbols.")
                    else:
                        st.error("❌ Supabase error.")
                else:
                    st.session_state["watchlist"] = [{"symbol": s, "notes": ""} for s in new_syms]
                    st.success(f"✅ {len(new_syms)} symbols (session only).")
        with wl_c2:
            if wl:
                rm = st.selectbox("Remove", ["—"] + [w["symbol"] for w in wl],
                    key="wl_rm_sel", label_visibility="collapsed")
                if st.button("✕ Remove", key="btn_rm_wl") and rm != "—":
                    st.session_state["watchlist"] = [
                        w for w in st.session_state.get("watchlist", []) if w["symbol"] != rm]
                    st.rerun()

    # ── Position Sizing (utils/position_sizing.py) ──────────────────
    # Feeds utils.position_sizing.PortfolioContext for both the F&O
    # screener table and the dashboard index cards. Deliberately NOT
    # part of DORESettings/dore_settings — RFC-001 §4 scopes portfolio
    # sizing out of DORE entirely; this is read straight from
    # st.session_state by whichever page calls size_position(), the
    # same way dore_settings is.
    with st.expander("💰 Position Sizing", expanded=False):
        st.caption(
            "Feeds Lots / Capital-at-Risk columns on the F&O screener and "
            "dashboard index cards. Lot sizes are NOT looked up automatically "
            "— NSE republishes them quarterly, so verify the current value "
            "before relying on this."
        )
        _label("Available Capital (₹)")
        avail_cap = st.number_input(
            "Available Capital", min_value=0.0,
            value=float(_g("available_capital")), step=10_000.0, format="%.2f",
            key="ni_available_capital", label_visibility="collapsed",
        )
        _s("available_capital", float(avail_cap))

        st.markdown("**Lot sizes** (current exchange-published values)")
        lc1, lc2 = st.columns(2)
        with lc1:
            _label("F&O Stocks (applied uniformly)")
            stock_lot = st.number_input(
                "Stock lot size", min_value=1, value=int(_g("stock_lot_size")), step=1,
                key="ni_stock_lot_size", label_visibility="collapsed",
                help="One value used for every stock in the screener table — "
                     "there's no per-stock lot-size table in the app. If your "
                     "stocks span multiple lot sizes, treat this column as "
                     "indicative, not exact.",
            )
            _s("stock_lot_size", int(stock_lot))

            _label("NIFTY")
            nifty_lot = st.number_input(
                "Nifty lot size", min_value=1, value=int(_g("nifty_lot_size")), step=1,
                key="ni_nifty_lot_size", label_visibility="collapsed",
            )
            _s("nifty_lot_size", int(nifty_lot))
        with lc2:
            _label("BANK NIFTY")
            bn_lot = st.number_input(
                "Bank Nifty lot size", min_value=1, value=int(_g("banknifty_lot_size")), step=1,
                key="ni_banknifty_lot_size", label_visibility="collapsed",
            )
            _s("banknifty_lot_size", int(bn_lot))

            _label("SENSEX")
            sensex_lot = st.number_input(
                "Sensex lot size", min_value=1, value=int(_g("sensex_lot_size")), step=1,
                key="ni_sensex_lot_size", label_visibility="collapsed",
            )
            _s("sensex_lot_size", int(sensex_lot))

        if avail_cap <= 0:
            st.warning(
                "Available Capital is 0 — Lots/Capital-at-Risk columns will show "
                "every candidate as blocked until this is set.",
                icon="⚠️",
            )

    with st.expander("🗄️ Database schema", expanded=False):
        st.code(SCHEMA_SQL, language="sql")
        st.caption(
            "Settings persistence (utils/settings_state.py) — run this once "
            "too, so Settings-page changes survive across sessions and reach "
            "scheduler/scan_worker.py:"
        )
        st.code(SETTINGS_SCHEMA_SQL, language="sql")

    with st.expander("🕐 Scan history", expanded=False):
        if st.button("Load last 10 runs", key="btn_hist"):
            history = load_scan_history(limit=10)
            if not history.empty:
                for ts, grp in history.groupby("run_at"):
                    with st.expander(f"{ts} — {len(grp)} stocks"):
                        st.dataframe(
                            grp[["symbol", "score", "action", "cci", "entry", "sl", "t1"]]
                            .rename(columns=str.title).reset_index(drop=True),
                            width='stretch',
                        )
            else:
                st.info("No scan history found.")

    with st.expander("🧠 Memory diagnostics (session_state)", expanded=False):
        st.caption(
            "utils.memory_profiler's background-thread profile (enabled via "
            "MASTERSCANNER_MEMORY_PROFILE=1) cannot see st.session_state at all — "
            "it only runs on the scheduler thread, which has no active browser "
            "session attached. This is the one place session_state is actually "
            "reachable, so it's the only way to get a real per-tab number instead "
            "of a guess."
        )
        if st.button("Profile this session's session_state", key="btn_session_profile"):
            from utils.memory_profiler import get_session_state_report
            report = get_session_state_report()
            st.metric("Total (this tab)", report["total"])
            st.dataframe(
                pd.DataFrame(report["by_key"])[["key", "size", "bytes"]],
                width='stretch',
            )
            st.caption(
                "DataFrame/ndarray values are sized with memory_usage(deep=True)/"
                "nbytes, not shallow sys.getsizeof — the old profiler helper "
                "undercounted DataFrames to just their object header. Multiply "
                "'Total' by concurrent open tabs/sessions if this app ever runs "
                "multi-user; each browser session gets its own independent copy "
                "of everything shown here."
            )


# ══════════════════════════════════════════════════════════════════
#  MAIN RENDER
# ══════════════════════════════════════════════════════════════════

def render() -> dict:
    _hydrate_persisted_settings()
    st.markdown(_CSS, unsafe_allow_html=True)

    st.markdown(
        '<h2 style="font-size:1.1rem;font-weight:700;margin-bottom:0.1rem;'
        'font-family:\'JetBrains Mono\',monospace">⚙️ Settings</h2>'
        '<p style="font-size:10px;color:#8b949e;margin-bottom:1rem;">'
        'Changes apply on next Run Scan or Backtest.</p>',
        unsafe_allow_html=True,
    )

    tab_scan, tab_adv, tab_sys = st.tabs(["📡 Scan", "🔧 Advanced", "🛠️ System"])

    with tab_scan:
        _tab_scan()

    with tab_adv:
        _tab_advanced()

    with tab_sys:
        _tab_system()

    # ── Return settings dict (unchanged keys) ────────────────────
    ss = st.session_state
    return {
        "trading_style":       ss.get("trading_style",       _TRADING_STYLE_DEFAULTS["trading_style"]),
        "entry_preference":    ss.get("entry_preference",    _TRADING_STYLE_DEFAULTS["entry_preference"]),
        "extension_tolerance": ss.get("extension_tolerance", _TRADING_STYLE_DEFAULTS["extension_tolerance"]),
        "min_risk_reward":     ss.get("min_risk_reward",     _TRADING_STYLE_DEFAULTS["min_risk_reward"]),
        "conviction_level":    ss.get("conviction_level",    _TRADING_STYLE_DEFAULTS["conviction_level"]),
        "symbols":             ss.get("symbols",             NIFTY500_SYMBOLS),
        "data_source":         ss.get("data_source",         DEFAULTS["data_source"]),
        "cci_len":             ss.get("cci_len",             DEFAULTS["cci_len"]),
        "cci_ob":              ss.get("cci_ob",              DEFAULTS["cci_ob"]),
        "cci_os":              ss.get("cci_os",              DEFAULTS["cci_os"]),
        "workers":             ss.get("workers",             DEFAULTS["workers"]),
        "hold_days":           ss.get("hold_days",           DEFAULTS["hold_days"]),
        "min_score":           ss.get("min_score",           DEFAULTS["min_score"]),
        "auto_refresh":        ss.get("auto_refresh",        DEFAULTS["auto_refresh"]),
        "refresh_mins":        ss.get("refresh_mins",        DEFAULTS["refresh_mins"]),
        "execute_threshold":   ss.get("execute_threshold",   DEFAULTS["execute_threshold"]),
        "t1_mom3":             ss.get("t1_mom3",             DEFAULTS["t1_mom3"]),
        "t1_mom6":             ss.get("t1_mom6",             DEFAULTS["t1_mom6"]),
        "t1_fib_hi":           ss.get("t1_fib_hi",           DEFAULTS["t1_fib_hi"]),
        "t1_fib_lo":           ss.get("t1_fib_lo",           DEFAULTS["t1_fib_lo"]),
        "t1_cci_window":       ss.get("t1_cci_window",       DEFAULTS["t1_cci_window"]),
        "t1_cloud":            ss.get("t1_cloud",            DEFAULTS["t1_cloud"]),
        "t1_squeeze_boost":    ss.get("t1_squeeze_boost",    DEFAULTS["t1_squeeze_boost"]),
        "t1_squeeze_pts":      ss.get("t1_squeeze_pts",      DEFAULTS["t1_squeeze_pts"]),
        "t1_no_squeeze_pts":   ss.get("t1_no_squeeze_pts",   DEFAULTS["t1_no_squeeze_pts"]),
        "t1_ps_weight":        ss.get("t1_ps_weight",        DEFAULTS["t1_ps_weight"]),
        "t1_ps_penalty":       ss.get("t1_ps_penalty",       DEFAULTS["t1_ps_penalty"]),
        "t2_comp_bars":        ss.get("t2_comp_bars",        DEFAULTS["t2_comp_bars"]),
        "t2_atr_ratio":        ss.get("t2_atr_ratio",        DEFAULTS["t2_atr_ratio"]),
        "t2_vol_mult":         ss.get("t2_vol_mult",         DEFAULTS["t2_vol_mult"]),
        "nifty_regime_filter": ss.get("nifty_regime_filter", DEFAULTS["nifty_regime_filter"]),
        "t1_rs_min":           ss.get("t1_rs_min",           DEFAULTS["t1_rs_min"]),
        "t1_adx_min":          ss.get("t1_adx_min",          DEFAULTS["t1_adx_min"]),
        "t1_use_adx":          ss.get("t1_use_adx",          DEFAULTS["t1_use_adx"]),
        "ema_fast_period":     ss.get("ema_fast_period",     DEFAULTS["ema_fast_period"]),
        "ema_mid_period":      ss.get("ema_mid_period",      DEFAULTS["ema_mid_period"]),
        "ema_slow_period":     ss.get("ema_slow_period",     DEFAULTS["ema_slow_period"]),
        "enable_sector_rs":    ss.get("enable_sector_rs",    DEFAULTS["enable_sector_rs"]),
        "ic_enable_vwap_reclaim":    ss.get("ic_enable_vwap_reclaim",    DEFAULTS["ic_enable_vwap_reclaim"]),
        "ic_enable_vwap_stoch_conf": ss.get("ic_enable_vwap_stoch_conf", DEFAULTS["ic_enable_vwap_stoch_conf"]),
        "ic_vwap_touch_atr_mult":    ss.get("ic_vwap_touch_atr_mult",    DEFAULTS["ic_vwap_touch_atr_mult"]),
        "ic_vwap_touch_lookback":    ss.get("ic_vwap_touch_lookback",    DEFAULTS["ic_vwap_touch_lookback"]),
        "ic_reaction_max_atr":       ss.get("ic_reaction_max_atr",       DEFAULTS["ic_reaction_max_atr"]),
        "ic_confluence_window":      ss.get("ic_confluence_window",      DEFAULTS["ic_confluence_window"]),
        "ic_require_ema_trend":      ss.get("ic_require_ema_trend",      DEFAULTS["ic_require_ema_trend"]),
        "ic_require_rising_vwap":    ss.get("ic_require_rising_vwap",    DEFAULTS["ic_require_rising_vwap"]),
        "ic_require_bullish_return": ss.get("ic_require_bullish_return", DEFAULTS["ic_require_bullish_return"]),
        "ic_min_reaction_score":     ss.get("ic_min_reaction_score",     DEFAULTS["ic_min_reaction_score"]),
        "ic_momentum_weight":        ss.get("ic_momentum_weight",        DEFAULTS["ic_momentum_weight"]),
        "ic_confluence_weight":      ss.get("ic_confluence_weight",      DEFAULTS["ic_confluence_weight"]),
        "bt_default_engine":         ss.get("bt_default_engine",         DEFAULTS["bt_default_engine"]),
        # ── CV4 tier thresholds / bypass / audit switches (LIVE) ─
        "v4_watch_leadership_min": ss.get("v4_watch_leadership_min", DEFAULTS["v4_watch_leadership_min"]),
        "v4_watch_conviction_min": ss.get("v4_watch_conviction_min", DEFAULTS["v4_watch_conviction_min"]),
        "v4_watch_entry_quality_min": ss.get("v4_watch_entry_quality_min", DEFAULTS["v4_watch_entry_quality_min"]),
        "v4_actionable_leadership_min": ss.get("v4_actionable_leadership_min", DEFAULTS["v4_actionable_leadership_min"]),
        "v4_actionable_conviction_min": ss.get("v4_actionable_conviction_min", DEFAULTS["v4_actionable_conviction_min"]),
        "v4_actionable_entry_quality_min": ss.get("v4_actionable_entry_quality_min", DEFAULTS["v4_actionable_entry_quality_min"]),
        "v4_execute_leadership_min": ss.get("v4_execute_leadership_min", DEFAULTS["v4_execute_leadership_min"]),
        "v4_execute_conviction_min": ss.get("v4_execute_conviction_min", DEFAULTS["v4_execute_conviction_min"]),
        "v4_execute_entry_quality_min": ss.get("v4_execute_entry_quality_min", DEFAULTS["v4_execute_entry_quality_min"]),
        "v4_elite_leadership_min": ss.get("v4_elite_leadership_min", DEFAULTS["v4_elite_leadership_min"]),
        "v4_elite_conviction_min": ss.get("v4_elite_conviction_min", DEFAULTS["v4_elite_conviction_min"]),
        "v4_elite_entry_quality_min": ss.get("v4_elite_entry_quality_min", DEFAULTS["v4_elite_entry_quality_min"]),
        "v4_actionable_composite_min": ss.get("v4_actionable_composite_min", DEFAULTS["v4_actionable_composite_min"]),
        "v4_execute_composite_min": ss.get("v4_execute_composite_min", DEFAULTS["v4_execute_composite_min"]),
        "v4_elite_composite_min": ss.get("v4_elite_composite_min", DEFAULTS["v4_elite_composite_min"]),
        "cv4_legacy_ls_rs_momentum": ss.get("cv4_legacy_ls_rs_momentum", DEFAULTS["cv4_legacy_ls_rs_momentum"]),
        "cv4_legacy_ls_regime": ss.get("cv4_legacy_ls_regime", DEFAULTS["cv4_legacy_ls_regime"]),
        "cv4_legacy_ls_sector_direction": ss.get("cv4_legacy_ls_sector_direction", DEFAULTS["cv4_legacy_ls_sector_direction"]),
        "cv4_legacy_ls_market_sector": ss.get("cv4_legacy_ls_market_sector", DEFAULTS["cv4_legacy_ls_market_sector"]),
        "cv4_legacy_ls_trend_overlap": ss.get("cv4_legacy_ls_trend_overlap", DEFAULTS["cv4_legacy_ls_trend_overlap"]),
        "cv4_legacy_cv_volume": ss.get("cv4_legacy_cv_volume", DEFAULTS["cv4_legacy_cv_volume"]),
        "cv4_legacy_cv_cci": ss.get("cv4_legacy_cv_cci", DEFAULTS["cv4_legacy_cv_cci"]),
        "cv4_legacy_ls_trend_age": ss.get("cv4_legacy_ls_trend_age", DEFAULTS["cv4_legacy_ls_trend_age"]),
        "cv4_legacy_sector_missing_credit": ss.get("cv4_legacy_sector_missing_credit", DEFAULTS["cv4_legacy_sector_missing_credit"]),
        **{k: ss[k] for k in ("promo_bypass_enabled", "promo_bypass_min_leadership", "ext_legacy_weights") if k in ss},
        # ── CV1 v3 tier / signal thresholds ──────────────────────
        "v3_watch_leadership_min":      ss.get("v3_watch_leadership_min",      DEFAULTS["v3_watch_leadership_min"]),
        "v3_watch_conviction_min":      ss.get("v3_watch_conviction_min",      DEFAULTS["v3_watch_conviction_min"]),
        "v3_watch_entry_quality_min":   ss.get("v3_watch_entry_quality_min",   DEFAULTS["v3_watch_entry_quality_min"]),
        "v3_watch_composite_min":       ss.get("v3_watch_composite_min",       DEFAULTS["v3_watch_composite_min"]),
        "v3_developing_leadership_min":    ss.get("v3_developing_leadership_min",    DEFAULTS["v3_developing_leadership_min"]),
        "v3_developing_conviction_min":    ss.get("v3_developing_conviction_min",    DEFAULTS["v3_developing_conviction_min"]),
        "v3_developing_entry_quality_min": ss.get("v3_developing_entry_quality_min", DEFAULTS["v3_developing_entry_quality_min"]),
        "v3_developing_composite_min":  ss.get("v3_developing_composite_min",  DEFAULTS["v3_developing_composite_min"]),
        "v3_actionable_leadership_min": ss.get("v3_actionable_leadership_min", DEFAULTS["v3_actionable_leadership_min"]),
        "v3_actionable_conviction_min": ss.get("v3_actionable_conviction_min", DEFAULTS["v3_actionable_conviction_min"]),
        "v3_actionable_entry_quality_min": ss.get("v3_actionable_entry_quality_min", DEFAULTS["v3_actionable_entry_quality_min"]),
        "v3_actionable_composite_min":  ss.get("v3_actionable_composite_min",  DEFAULTS["v3_actionable_composite_min"]),
        "v3_execute_leadership_min":    ss.get("v3_execute_leadership_min",    DEFAULTS["v3_execute_leadership_min"]),
        "v3_execute_conviction_min":    ss.get("v3_execute_conviction_min",    DEFAULTS["v3_execute_conviction_min"]),
        "v3_execute_entry_quality_min": ss.get("v3_execute_entry_quality_min", DEFAULTS["v3_execute_entry_quality_min"]),
        "v3_execute_composite_min":     ss.get("v3_execute_composite_min",     DEFAULTS["v3_execute_composite_min"]),
        "v3_elite_leadership_min":      ss.get("v3_elite_leadership_min",      DEFAULTS["v3_elite_leadership_min"]),
        "v3_elite_conviction_min":      ss.get("v3_elite_conviction_min",      DEFAULTS["v3_elite_conviction_min"]),
        "v3_elite_entry_quality_min":   ss.get("v3_elite_entry_quality_min",   DEFAULTS["v3_elite_entry_quality_min"]),
        "v3_elite_composite_min":       ss.get("v3_elite_composite_min",       DEFAULTS["v3_elite_composite_min"]),
        # ── Promotion Engine ──────────────────────────────────────
        "promo_execute_score_min": ss.get("promo_execute_score_min", DEFAULTS["promo_execute_score_min"]),
        "promo_elite_score_min":   ss.get("promo_elite_score_min",   DEFAULTS["promo_elite_score_min"]),
        "promo_min_rr_elite":      ss.get("promo_min_rr_elite",      DEFAULTS["promo_min_rr_elite"]),
        # ── Backtest admission (independent of Promotion Engine) ──
        "backtest_min_rr": ss.get("backtest_min_rr", DEFAULTS["backtest_min_rr"]),
    }
