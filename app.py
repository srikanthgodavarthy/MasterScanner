# ── glibc malloc tuning [2026-08-17, RAM investigation] ────────────────────
# M_ARENA_MAX + M_TRIM_THRESHOLD, applied via utils/malloc_tuning.py — see
# that module's docstring for the full root-cause writeup and why this is
# a deliberately narrow, two-lever experiment (no M_MMAP_THRESHOLD yet).
# Applied here, before streamlit/pandas import, for the earliest possible
# effect. ROOT has to go on sys.path first — this is the very first import
# in the file, so utils/ isn't importable without it yet.
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.malloc_tuning import apply_malloc_tuning, log_malloc_tuning_state
_malloc_tuning_result = apply_malloc_tuning()

import streamlit as st
import gzip
import io
import logging
import logging.handlers
import requests
import pandas as pd
from dotenv import load_dotenv

# 2026-07-20: nothing in this codebase ever called logging.basicConfig()
# (or any other handler/level setup) anywhere — the root logger's default
# level is WARNING, which silently drops every logger.info(...) call
# throughout the app (DORE's Stage1/Stage2/Stage3/Stage4 funnel-count
# diagnostics, Upstox rate-limit warnings, etc.) before it ever reaches a
# console or file. Configured here, once, at the actual entrypoint —
# NOT inside a page/util module, since Streamlit re-imports/reruns this
# script on every interaction and re-adding handlers each time would
# duplicate every log line. `if not logging.getLogger().handlers` guards
# against that duplication across reruns within the same process.
#
# Logs go to BOTH:
#   - a rotating file (logs/app.log, 5MB x 3 backups) — survives across
#     reruns and container restarts, the one to check after the fact
#   - stderr — visible directly in a local terminal / `docker logs` /
#     whatever your process manager captures, for watching a scan live
if not logging.getLogger().handlers:
    _log_dir = os.path.join(ROOT, "logs")
    os.makedirs(_log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.handlers.RotatingFileHandler(
                os.path.join(_log_dir, "app.log"), maxBytes=5 * 1024 * 1024, backupCount=3,
            ),
            logging.StreamHandler(sys.stderr),
        ],
    )
    # 2026-08-05: "httpx" logs a line for every single outbound HTTP
    # request (Supabase, Upstox, etc.), which drowns out everything else
    # during a live scan. It's third-party code, so its logger.* calls
    # can't be deleted the way utils/setup_persistence.py's own calls
    # were — instead the logger itself is fully disabled here so nothing
    # it emits, at any level, ever reaches a handler.
    logging.getLogger("httpx").disabled = True

# [2026-08-17] Explicit startup verification for the malloc tuning applied
# at the very top of this file, before any handler existed to log it —
# see utils/malloc_tuning.py's docstring on why mallopt()'s own return
# code (captured in _malloc_tuning_result above), not just the env vars,
# is the real signal this process's allocator is actually tuned.
log_malloc_tuning_state(logging.getLogger("app"), _malloc_tuning_result)

from utils.cpu_monitor import start_cpu_monitor
start_cpu_monitor()     # logging only: one "[cpu]" line a minute (MASTERSCANNER_CPU_MONITOR=0 to stop)

load_dotenv()  # picks up UPSTOX_ACCESS_TOKEN from a local .env if present

# 2026-07-23: the Market Intelligence (30s) / F&O Scan (60s) / Live
# Scanner (~5min, batched) background loops are started from
# pages/dashboard.py's render() instead of here — deliberately AFTER
# the Dashboard's own first synchronous Supabase read+display, so the
# sequence on a fresh session is always "show what's already in
# Supabase" first, "kick off the background scanners" second, never the
# other way round. st.cache_resource inside start_background_scans()
# still guarantees the loops only actually launch once per process no
# matter how many times/pages that call happens from. See
# utils/inprocess_scheduler.py's docstring for the full rationale.

# 2026-07-23: the Market Intelligence (30s) / F&O Scan (60s) / Live
# Scanner (~5min, batched) background loops used to be started from
# pages/dashboard.py's render() instead of here — deliberately AFTER
# the Dashboard's own first synchronous Supabase read+display, so the
# sequence on a fresh session is always "show what's already in
# Supabase" first, "kick off the background scanners" second, never the
# other way round.
#
# [2026-07-29 bugfix] That tied the loops' first start to the Dashboard
# specifically being the first page a given process ever rendered. A
# session that deep-links straight into e.g. the Scanner page (st.
# navigation supports direct URL routing to any page) never triggered
# it — fo_scan_snapshots/market_intelligence_snapshots stayed empty
# forever on that container, and the Scanner page's "DORE 2.0 F&O
# Opportunity Engine" panel just showed "hasn't completed successfully
# yet" indefinitely, since nothing was ever going to produce a row.
# Moved here, called once per process right after pg.run() below — so
# it fires after WHICHEVER page the user actually opened first has had
# its own synchronous read+render (same ordering guarantee as before,
# just page-agnostic), and st.cache_resource inside
# start_background_scans() still guarantees the loops launch at most
# once per process no matter how many pages/reruns call it.

st.set_page_config(
    page_title="Trinity — Nifty 500",
    page_icon="🔱",
    layout="wide",
    initial_sidebar_state="collapsed",  # sidebar hidden — all controls are inline
)

# ── Shared CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Syne:wght@400;600;800&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background-color: #0a0e1a !important;
    font-family: 'JetBrains Mono', monospace;
    color: #e2e8f0;
}
h1,h2,h3 { font-family: 'Syne', sans-serif !important; }
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #1d4ed8) !important;
    color: white !important; border: none !important;
    border-radius: 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important; padding: 0.5rem 1.5rem !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(59,130,246,0.4) !important;
}
.metric-card {
    background: #1a2235; border: 1px solid #1e293b;
    border-radius: 10px; padding: 1rem 1.5rem; text-align: center;
}
.metric-value { font-size:1.8rem; font-weight:700; font-family:'JetBrains Mono',monospace; }
.metric-label { font-size:0.7rem; color:#64748b; text-transform:uppercase; letter-spacing:0.1em; margin-top:0.2rem; }
.scanner-header {
    background: linear-gradient(135deg,#0f172a 0%,#1e293b 100%);
    border: 1px solid #1e3a5f; border-radius: 12px;
    padding: 1.5rem 2rem; margin-bottom: 1.5rem;
    position: relative; overflow: hidden;
}
.scanner-header::before {
    content:''; position:absolute; top:0; left:0; right:0; height:2px;
    background: linear-gradient(90deg,#3b82f6,#00ff88,#3b82f6);
}
.scanner-title {
    font-family:'Syne',sans-serif; font-size:1.8rem; font-weight:800;
    background:linear-gradient(135deg,#60a5fa,#00ff88);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0;
}
.scanner-subtitle { color:#64748b; font-size:0.75rem; letter-spacing:0.15em; text-transform:uppercase; margin-top:0.3rem; }
.status-dot {
    display:inline-block; width:8px; height:8px; border-radius:50%;
    background:#00ff88; box-shadow:0 0 8px #00ff88;
    animation:pulse 2s infinite; margin-right:6px;
}
.trinity-symbol {
    position:relative; display:inline-block;
    color:#f59e0b; -webkit-text-fill-color:#f59e0b;
}
.trinity-symbol::after {
    content:''; position:absolute; left:50%; bottom:-3px;
    transform:translateX(-50%);
    width:7px; height:7px; border-radius:50%;
    background:#00ff88; box-shadow:0 0 8px #00ff88;
    animation:pulse 2s infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
div[data-testid="stDataFrame"] { border:1px solid #1e293b !important; border-radius:8px !important; }
[data-testid="metric-container"] { background:#1a2235; border:1px solid #1e293b; border-radius:8px; padding:0.75rem; }
.stTabs [data-baseweb="tab"] { font-family:'JetBrains Mono',monospace !important; font-size:0.8rem !important; color:#64748b !important; }
.stTabs [aria-selected="true"] { color:#3b82f6 !important; border-bottom-color:#3b82f6 !important; }
footer { display:none !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="scanner-header">
    <p class="scanner-title"><span class="trinity-symbol">🔱</span> Trinity</p>
</div>
""", unsafe_allow_html=True)

# ── Upstox Pilot Check ────────────────────────────────────────────
# Small standalone sanity check: confirms the Upstox access token works
# and fetches a live LTP quote for a stock. Not wired into the scanner —
# just a manual "is my token good" button. Change STOCK NAME in the
# text box below to test a different stock; no other edits needed.

def _get_upstox_token() -> str | None:
    """Looks in st.secrets first (Streamlit Cloud), then falls back to
    an environment variable / local .env (UPSTOX_ACCESS_TOKEN)."""
    try:
        token = st.secrets.get("UPSTOX_ACCESS_TOKEN")
        if token:
            return token
    except Exception:
        pass
    return os.environ.get("UPSTOX_ACCESS_TOKEN")


def _load_nse_instrument_master() -> pd.DataFrame:
    """Resolves plain stock names like 'RELIANCE' to the instrument_key
    Upstox's API actually requires (e.g. NSE_EQ|INE002A01018).

    [Memory audit fix, 2026-07-31] This used to independently download
    and @st.cache_data-cache the exact same Upstox NSE instrument master
    as utils.upstox_client.load_nse_instrument_master() -- a third
    ~20-40MB copy of the same 88k-row file alive in this process
    alongside that module's own cached copy (and load_fo_instrument_
    master()'s, before that one was de-duplicated too). No local caching
    needed here any more: utils.upstox_client.load_nse_instrument_master()
    is already @st.cache_data(ttl=86400)-cached, so this is just a thin
    delegate, not a second download or a second cache entry."""
    from utils.upstox_client import load_nse_instrument_master
    return load_nse_instrument_master()


def _resolve_instrument_key(trading_symbol: str) -> str | None:
    df = _load_nse_instrument_master()
    symbol_col = next((c for c in ("tradingsymbol", "trading_symbol", "symbol") if c in df.columns), None)
    type_col   = next((c for c in ("instrument_type", "instrumenttype") if c in df.columns), None)
    if symbol_col is None:
        return None
    matches = df[df[symbol_col].astype(str).str.upper() == trading_symbol.strip().upper()]
    if type_col in df.columns:
        eq_matches = matches[matches[type_col].astype(str).str.upper() == "EQ"]
        if not eq_matches.empty:
            matches = eq_matches
    if matches.empty:
        return None
    return matches.iloc[0]["instrument_key"]


def _render_diagnostic_expanders():
    """Temporary tooling (Upstox token check, RAM snapshot). Defined here but
    called AFTER the page renders (see bottom of file) so it no longer sits
    above every page, including the Dashboard's first screen."""
    with st.expander("🔌 Upstox Pilot Check (token sanity test)", expanded=False):
        stock_name = st.text_input(
            "Stock name (NSE trading symbol)",
            value="RELIANCE",
            help="e.g. RELIANCE, TCS, INFY, HDFCBANK — change this to test a different stock.",
        )
        if st.button("Test Upstox Connection"):
            token = _get_upstox_token()
            if not token:
                st.error(
                    "No UPSTOX_ACCESS_TOKEN found. Add it to .streamlit/secrets.toml "
                    "as UPSTOX_ACCESS_TOKEN = \"...\" or to a local .env file, then rerun."
                )
            else:
                # Masked debug info — never prints the real token, just enough
                # to catch a truncated/corrupted paste. A genuine Upstox JWT
                # access token is typically 300+ chars.
                st.caption(f"Loaded token: {len(token)} chars, ends in ...{token[-6:]}")
                if len(token) < 200:
                    st.warning(
                        "This looks shorter than a normal Upstox access token — "
                        "it may have gotten truncated when pasted into secrets.toml/.env."
                    )
                headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}

                # Step 1 — confirm the token itself is valid
                profile_resp = requests.get("https://api.upstox.com/v2/user/profile", headers=headers, timeout=10)
                if profile_resp.status_code != 200:
                    st.error(f"Token check failed ({profile_resp.status_code}): {profile_resp.text}")
                else:
                    profile = profile_resp.json().get("data", {})
                    st.success(f"Token valid — logged in as {profile.get('user_name', 'unknown')} ({profile.get('broker', 'UPSTOX')})")

                    # Step 2 — resolve the stock name to an instrument_key, then fetch LTP
                    with st.spinner(f"Resolving {stock_name} and fetching LTP..."):
                        instrument_key = _resolve_instrument_key(stock_name)
                    if not instrument_key:
                        st.warning(f"Could not find '{stock_name}' in the NSE instrument master. Check the spelling.")
                    else:
                        ltp_resp = requests.get(
                            "https://api.upstox.com/v3/market-quote/ltp",
                            headers=headers,
                            params={"instrument_key": instrument_key},
                            timeout=10,
                        )
                        if ltp_resp.status_code != 200:
                            st.error(f"LTP fetch failed ({ltp_resp.status_code}): {ltp_resp.text}")
                        else:
                            data = ltp_resp.json().get("data", {})
                            if data:
                                quote = next(iter(data.values()))
                                st.metric(f"{stock_name} LTP", f"₹{quote.get('last_price')}")
                                st.caption(f"instrument_key: {instrument_key}")
                            else:
                                st.warning("Empty response — market may be closed or instrument_key is stale.")

    with st.expander("🔬 Memory Diagnostics (temporary — RAM investigation)", expanded=False):
        if st.button("🔬 Capture Memory Snapshot"):
            import gc
            import psutil
            from utils.memory_profiler import run_memory_profile
            from utils.native_memory_probe import full_report

            gc.collect()
            profile_report = run_memory_profile()
            native_report = full_report()
            rss_mb = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024

            st.success(f"Memory snapshot captured. Current RSS: {rss_mb:.1f} MB")
            st.caption("Full detail also written to the app logs (see `memory_profiler` / `native_memory_probe` loggers).")
            st.json({"process_profile": profile_report, "native_probe": native_report})

from pages.dashboard     import render as render_dashboard
from pages.sectors       import render as render_sectors
from pages.backtest      import render as render_backtest
from pages.settings      import render as render_settings
from pages.validation    import render as render_validation
from pages.diagnostic    import render as render_diagnostic
from pages.lifecycle     import render as render_lifecycle
from pages.history       import render as render_history
from pages.agent          import render as render_agent
from pages.cci_master    import render as render_cci_master
from pages.portfolio     import render as render_portfolio
from pages.data_source_check import render as render_data_source_check
from utils.scanner_engine import NIFTY500_SYMBOLS
from utils.settings_defaults import DEFAULTS

ss = st.session_state
settings = {
    "symbols":              ss.get("symbols",              NIFTY500_SYMBOLS),
    "data_source":          ss.get("data_source",           DEFAULTS["data_source"]),
    "cci_len":              ss.get("cci_len",              DEFAULTS["cci_len"]),
    "cci_ob":               ss.get("cci_ob",               DEFAULTS["cci_ob"]),
    "cci_os":               ss.get("cci_os",              DEFAULTS["cci_os"]),
    "workers":              ss.get("workers",              DEFAULTS["workers"]),
    "hold_days":            ss.get("hold_days",            DEFAULTS["hold_days"]),
    "min_score":            ss.get("min_score",            DEFAULTS["min_score"]),
    "auto_refresh":         ss.get("auto_refresh",         DEFAULTS["auto_refresh"]),
    "refresh_mins":         ss.get("refresh_mins",         DEFAULTS["refresh_mins"]),
    # Tier 1
    "t1_mom3":              ss.get("t1_mom3",              DEFAULTS["t1_mom3"]),
    "t1_mom6":              ss.get("t1_mom6",              DEFAULTS["t1_mom6"]),
    "t1_fib_hi":            ss.get("t1_fib_hi",            DEFAULTS["t1_fib_hi"]),
    "t1_fib_lo":            ss.get("t1_fib_lo",            DEFAULTS["t1_fib_lo"]),
    "t1_cci_window":        ss.get("t1_cci_window",        DEFAULTS["t1_cci_window"]),
    "t1_cloud":             ss.get("t1_cloud",             DEFAULTS["t1_cloud"]),
    "t1_squeeze_boost":     ss.get("t1_squeeze_boost",     DEFAULTS["t1_squeeze_boost"]),
    "t1_squeeze_pts":       ss.get("t1_squeeze_pts",       DEFAULTS["t1_squeeze_pts"]),
    "t1_no_squeeze_pts":    ss.get("t1_no_squeeze_pts",    DEFAULTS["t1_no_squeeze_pts"]),
    "t1_ps_weight":         ss.get("t1_ps_weight",         DEFAULTS["t1_ps_weight"]),
    "t1_ps_penalty":        ss.get("t1_ps_penalty",       DEFAULTS["t1_ps_penalty"]),
    # Tier 2
    "t2_comp_bars":         ss.get("t2_comp_bars",         DEFAULTS["t2_comp_bars"]),
    "t2_atr_ratio":         ss.get("t2_atr_ratio",         DEFAULTS["t2_atr_ratio"]),
    "t2_vol_mult":          ss.get("t2_vol_mult",          DEFAULTS["t2_vol_mult"]),
    # Nifty regime (original gate)
    "nifty_regime_filter":  ss.get("nifty_regime_filter",  DEFAULTS["nifty_regime_filter"]),
    # Regime engine threshold
    "execute_threshold":    ss.get("execute_threshold",    DEFAULTS["execute_threshold"]),
    # Tier 1 strength gate
    "t1_rs_min":            ss.get("t1_rs_min",            DEFAULTS["t1_rs_min"]),
    "t1_adx_min":           ss.get("t1_adx_min",           DEFAULTS["t1_adx_min"]),
    "t1_use_adx":           ss.get("t1_use_adx",           DEFAULTS["t1_use_adx"]),
    # ── Institutional Continuation (VWAP Reclaim) — Five Pillars Momentum
    # pillar tuning. Previously defined on the Settings page but never
    # forwarded here, so they had no effect on the scanner or backtest.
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
    # ── Backtest engine default (Settings page → Backtest page) ──────
    "bt_default_engine":         ss.get("bt_default_engine",         DEFAULTS["bt_default_engine"]),
    # CV5 shadow comparison columns (never gates)
    "cv5_shadow_enabled":        ss.get("cv5_shadow_enabled",        DEFAULTS["cv5_shadow_enabled"]),
}

def _page_dashboard():
    render_dashboard(settings)

def _page_sectors():
    render_sectors(settings)

# [2026-09-09, SG request — "move the scanner page content to
# dashboard itself"] _page_scanner (nav title "Live Scanner") removed.
# pages.scanner.render() is no longer registered as its own st.Page —
# pages/dashboard.py's render() now calls it directly instead (see that
# file's own 2026-09-09 comment at the call site). Confirmed via grep
# before this change that no other page st.page_link's/switch_page's to
# a "scanner" nav entry, so nothing else in the app was pointing here.

def _page_backtest():
    render_backtest(settings)


def _page_lifecycle():
    render_lifecycle()

def _page_history():
    render_history()

def _page_settings():
    render_settings()

def _page_validation():
    render_validation(settings)

def _page_diagnostic():
    render_diagnostic(settings)

def _page_agent():
    render_agent(settings)

def _page_cci_master():
    render_cci_master(settings)

def _page_portfolio():
    render_portfolio()

def _page_data_source_check():
    render_data_source_check(settings)

# ── Navigation ──────────────────────────────────────────────────
# [Scanner Refactor 2026-07] Previously this was a single st.tabs() shell,
# which — regardless of which tab was visually active — re-executed EVERY
# tab's render_*() function on every rerun (any widget interaction, anywhere
# in the app, reruns the whole script). That meant Backtest interactions
# were silently re-running the full Scanner scan/render in the background
# on every click, which got heavy enough after the Promotion Engine
# additions to cause a visible flash/jump back to the Scanner tab.
#
# st.navigation + st.Page only ever executes the ONE page function the
# user actually has selected — the other nine pages simply don't run.
# _page_sectors is wrapped in its own st.Page here (rather than inline in
# the list below) so the object can be handed to Dashboard via `settings`
# for its "→ Full Sector Rotation Analysis" st.page_link — with callable-
# based pages (as opposed to physical pages/*.py files Streamlit runs
# directly), st.page_link needs the actual st.Page instance, a bare
# "pages/sectors.py" string doesn't resolve to anything.
_page_sectors_obj = st.Page(_page_sectors, title="Sectors", icon="🧭")
settings["sectors_page"] = _page_sectors_obj

pg = st.navigation(
    [
        st.Page(_page_dashboard,    title="Dashboard",            icon="🖥️", default=True),
        _page_sectors_obj,
        st.Page(_page_backtest,     title="Backtest Engine",      icon="📈"),
        st.Page(_page_lifecycle,    title="Lifecycle",            icon="🔄"),
        st.Page(_page_history,      title="History",              icon="📊"),
        st.Page(_page_settings,     title="Settings",             icon="⚙️"),
        st.Page(_page_validation,   title="CV/EQ Validation",     icon="🔬"),
        st.Page(_page_diagnostic,   title="Diagnostic",           icon="🧬"),
        st.Page(_page_agent,        title="Agent",                icon="🤖"),
        st.Page(_page_cci_master,   title="CCI Master",           icon="📐"),
        st.Page(_page_portfolio,    title="Portfolio",            icon="📁"),
        st.Page(_page_data_source_check, title="Data Source Check", icon="🔍"),
    ],
    position="top",   # matches the original inline-controls look (sidebar stays collapsed)
)
pg.run()

# [2026-10-23, SG request] Diagnostic expanders live at the bottom of the page.
_render_diagnostic_expanders()

# See the "2026-07-29 bugfix" comment near the top of this file for why
# this moved here from pages/dashboard.py.
from utils.inprocess_scheduler import start_background_scans
start_background_scans()
