# 🔱 Trinity (MasterScanner) — NSE/BSE Quant Trading Platform

A production-grade Streamlit application for scanning, scoring, backtesting, and
managing positions across the Nifty 500 universe and its F&O (futures & options)
segment. What began as a Pine Script indicator port has grown into a full
multi-engine platform: a legacy points-based scanner, an SMC-driven options
engine (the **DORE Options Engine**), an intraday **Index Scalp** lane for
NIFTY / BANKNIFTY / SENSEX, a Five Pillars ranking system, a
walk-forward backtester, a portfolio exit-management engine, and an
LLM-assisted news intelligence panel — all persisted to Neon (Postgres) and runnable
unattended via a background scheduler.

> **Naming warning — two different engines are called "DORE".**
> `utils/dore_options_engine.py` (the **DORE Options Engine**) is the live,
> production F&O pipeline and the only one any UI reads. `utils/dore_engine.py`
> (**DORE 2.0**, the older Stage 0–5b design) is retained for reference and
> rollback only — its scheduler jobs are disabled and nothing in the app
> consumes its output. See "DORE" below before changing either.

---

## 📸 What It Does

| Feature | Details |
|---|---|
| **Dashboard** | Landing page — index cards (SENSEX/NIFTY OHLCV + EMA20/50/200 badges), Market Intelligence and F&O Scan panels refreshed on their own `st.fragment` timers, kicks off background scan loops |
| **Live Scanner** | Legacy points-based engine — EMA trend, RSI, volume, breakout, momentum, RS vs Nifty, and CCI signals, plus HTF-momentum "Qualification" gating. **No longer its own nav entry** (2026-09-09) — `pages/scanner.py`'s `render()` is called directly by the Dashboard |
| **Pre-Breakout Scanner (Five Pillars)** | Independent ranking engine — Structure / Acceptance / Leadership / Momentum / Risk pillars (30/25/20/15/10% weights) |
| **DORE Options Engine** | Live F&O options pipeline — SMC-on-futures direction, structural strike anchoring, IV/PCR gating. See below |
| **Index Scalp** | Intraday CE/PE ideas on NIFTY, BANKNIFTY and SENSEX with locked trade plans. See below |
| **Sectors** | Sector rotation / relative-strength view (`pages/sectors.py`) |
| **Backtest Engine** | Walk-forward simulation on daily OHLCV with full PnL stats, threaded (not multiprocess) execution |
| **Lifecycle** | Setup lifecycle tracking (Forming → Qualified → Executed → Exited, etc.) |
| **History** | Historical scan/backtest browsing |
| **Portfolio** | Position tracking with a multi-factor exit-scoring engine (stop-loss override, exhaustion, time decay, regime adaptation) |
| **CCI Master** | Standalone CCI-focused signal view |
| **Settings** | Scan / Advanced / System tabs — universe, thresholds, cache management |
| **CV/EQ Validation** | Sandbox page for testing conviction/entry-quality threshold changes without touching production scoring |
| **Diagnostic** | Engine-internals inspection (funnel stage counts, gate trip reasons, etc.) |
| **Agent** | LLM-assisted chat/agent tooling over the app's data (OpenAI) |
| **Data Source Check** | Compares/validates Upstox vs. yfinance data for a given symbol |
| **News Intelligence** | RSS ingestion (Economic Times, Moneycontrol, Financial Express) + Groq LLM sentiment/impact tagging, surfaced on the Dashboard |
| **Dark UI** | Custom dark theme (JetBrains Mono / Syne), colour-coded by score/action/CCI state |

---

## 🔔 Closing Auction Session (CAS) handling

* `utils/market_session.py` — date-aware schedule; `frozen_symbols()` / `symbol_phase()` resolve CAS membership from the F&O list (fail-open: unknown universe = nobody frozen).
* **Frozen prices** — during the auction a CAS stock is not re-fetched (if its bar was patched after the freeze began) and not re-scored by the live-scanner loop. Scan rows carry `PricePhase` (CTS / CAS / CLOSE_FINAL / CLOSED).
* **Auction close as the daily close** — `utils/auction_close.py` decides when a bar holds the official close (`CloseSource`: `auction`, `ltp_post_cas`, `ltp_no_auction`), widens H/L to include it, and locks it for the day.
* **Split/bonus** — `utils/corporate_actions.py` rescales OPEN `portfolio_positions` (qty ×f, entry ÷f, initial_stop ÷f) once per ex-date, logged in `portfolio_corporate_actions`; runs from `load_portfolio()` at most once a day per process.

---

## 🗂️ Project Structure

```
MasterScanner/
├── app.py                     # Entry point: page router, CSS, logging, scheduler kickoff
├── pages/                     # Streamlit pages. scanner.py has no nav entry of its own;
│                              # dashboard.py renders it (Index Scalp + DORE tables)
├── utils/
│   │  # Index Scalp
│   ├── index_scalp.py             # 5m direction, FVG targets, contract choice, fetch + caching
│   ├── index_scalp_persistence.py # Trade plans: lock, track, close
│   ├── index_scalp_replay.py      # Point-in-time replay and FVG on/off comparison
│   │  # DORE and options
│   ├── dore_options_engine.py     # ★ The production swing F&O engine
│   ├── dore_options_scan.py       # Stage 1: technical plans
│   ├── dore_live_state.py         # Stage 2: live refresh of open plans
│   ├── dore_options_persistence.py
│   ├── option_analytics.py        # Option pricing, EV and execution grade
│   ├── option_validation.py       # Forward-validation log for the option models
│   ├── position_accounting.py     # Fill accounting
│   │  # Scanners and analysis
│   ├── scanner_engine.py, scoring_core.py, canonical_scores.py
│   ├── smc_engine.py, structural_levels.py, pillar_engine.py, portfolio_engine.py
│   ├── backtest_engine.py
│   │  # Data and infrastructure
│   ├── upstox_client.py, upstox_budget.py   # Upstox calls and the shared request budget
│   ├── db.py                      # Neon/Postgres connection pool
│   ├── supabase_client.py         # Read/write helpers and main schema (name predates Neon)
│   ├── history_store.py           # Cached OHLCV history
│   ├── scan_state.py, snapshot_cache.py, system_state.py, inprocess_scheduler.py
│   ├── scan_health_monitor.py, memory_profiler.py
│   │  # Retired, kept for reference
│   └── dore_engine.py, dore_settings.py, fo_scan.py, index_dore_job.py
├── scheduler/scan_worker.py   # Standalone scheduler process
├── scripts/                   # Replays, validation reports and diagnostics
├── tests/                     # pytest suite
└── docs/
```

---

## 🚀 Quick Start

### 1 — Clone the repo

```bash
git clone https://github.com/srikanthgodavarthy/MasterScanner.git
cd MasterScanner
```

### 2 — Install dependencies

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3 — Configure secrets

The app reads credentials from **Streamlit secrets** (`.streamlit/secrets.toml` locally,
or the Secrets UI on Streamlit Community Cloud). The Upstox token can also come from an
environment variable or a local `.env` file.

```toml
# Persistence: snapshots, trade plans, portfolio, history. Use Neon's POOLED (-pooler) URL.
NEON_DATABASE_URL = "postgresql://<user>:<password>@<host>-pooler.<region>.aws.neon.tech/<db>?sslmode=require"

# Live quotes, option chain, F&O scan, DORE and Index Scalp
UPSTOX_ACCESS_TOKEN = "your-upstox-access-token"

# Optional: Agent tab
OPENAI_API_KEY = "sk-..."

# Optional: news sentiment tagging
GROQ_API_KEY = "gsk_..."
```

The app fails soft when a credential is missing: the features that need it stay empty.

> ⚠️ **Upstox token lifecycle:** an access token expires daily at 3:30 AM IST. The app does
> not refresh it, so update it before market hours. If Index Scalp shows "No completed
> intraday bars" for every index during market hours, check the token first with
> **🔌 Upstox Pilot Check** at the bottom of the app.

**Database schema.** Tables are not created automatically. Run the SQL once in the
**Neon SQL Editor**. The main block, which includes `index_scalp_plans`, prints with:

```bash
python -c "from utils.supabase_client import SCHEMA_SQL; print(SCHEMA_SQL)"
```

Some modules keep their own `*SCHEMA_SQL` block: `scan_state.py`, `system_state.py`,
`settings_state.py`, `event_cache.py`, `entry_snapshot.py` and `outcome_tracking.py`.

### 4 — Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📐 Scoring Systems

MasterScanner runs **multiple, independent** scoring/ranking engines rather than one
unified score — see `docs/SCORING_SYSTEMS.md` for the full breakdown. At a high level:

- **Legacy Scanner** (`scanner_engine.py` / `scoring_core.py`) — points-based, rooted in
  the original Pine Script port: EMA trend, RSI, volume, breakout, momentum, relative
  strength vs. Nifty, and CCI oversold/overbought/extended states, gated by an HTF-momentum
  "Qualification" layer (1m/3m/6m return thresholds + EMA trend structure).
- **Five Pillars** (`pillar_engine.py`) — Structure (30%) / Acceptance (25%) / Leadership
  (20%) / Momentum (15%, Stochastic + RSI(14)) / Risk (10%).
- **DORE Options Engine** (`dore_options_engine.py`) — see below; entirely independent of
  the above two, sharing only the market-data layer. (`dore_engine.py` / "DORE 2.0" is the
  retired predecessor — not on the live path.)
- **SMC** (`smc_engine.py`) — Smart Money Concepts structural read: order blocks, BOS/CHoCH,
  liquidity sweeps, FVG, producing an `SMCState` with a direction and an `evidence_tier`
  (0–4). Supplies DORE's direction and gates its structural targets.
- **CV4** (`canonical_scores.py`) — the CV4 conviction/entry-quality/leadership scores that
  superseded CV1/CV3 in the Phase 7 cutover.
- **Portfolio exit scoring** (`portfolio_engine.py`) — a separate multi-factor system for
  *when to exit* an existing position, distinct from entry scoring.

Trade levels (Entry / SL / T1-T2-T3) are ATR- and structure-based; see
`utils/trade_levels.py`.

---

## ⚡ Index Scalp (intraday)

An intraday lane for NIFTY, BANKNIFTY and SENSEX, shown on the Dashboard above the DORE
tables. It is independent of DORE: no shared scoring, gates or tables. Code and docstrings in
`utils/index_scalp*.py` are the reference; settings are in `ScalpSettings`.

> **Not validated on live results.** Thresholds are judgement calls, premium stop and targets
> are model estimates, and charge rates are assumptions. Replay it before sizing anything.

### Direction (5-minute, completed bars only)

Four votes: EMA9 vs EMA21, futures VWAP, 15-minute opening range, and today's open. CE needs a
net score of +3 or more, PE −3 or less. Signals are offered inside anchored entry windows, and
the lane stands aside when the move is over-extended or the day is choppy. If the futures feed
is missing, stale or misaligned, the VWAP vote counts as zero.

### Reversal detector (shadow mode, log only)

A 1-minute fast reversal detector runs beside the lane (`reversal_shadow`, on by default). It **never creates,
blocks or changes a trade**. It records each watch and confirmation in `index_scalp_reversal_shadow`; create the
table once with `SHADOW_SCHEMA_SQL` from `utils/index_scalp_shadow.py`. It adds one 1-minute index request per
index per refresh, plus futures requests when a candidate appears. Score the log with
`python scripts/reversal_shadow_report.py --days 20`.

### Levels and contract

* Underlying levels from 5-minute ATR: stop 1.0×, T1 1.5×, T2 3.0×.
* An unfilled opposing fair value gap pulls targets short of the gap (0.10 ATR buffer). T1 may
  be capped, T2 may be unavailable, and a setup with under 1.2 ATR of room is rejected. These
  thresholds are experimental.
* Strike near 0.55 delta, filtered by spread, open interest and volume. A signal must pass
  reward-to-risk both gross (1.2) and net of estimated costs (1.0).

### Timing (IST)

| Rule | Value |
|---|---|
| Earliest / last entry | 09:30 / 15:00 (14:15 on expiry day) |
| Trade time stop | 60 minutes from first sighting; 30 minutes if first seen at or after 14:30 |
| Hard exit | 15:30 |

### Trade plans

The first sighting locks strike, entry ask and levels in `index_scalp_plans`, with one open plan
per index and direction. Stop, T2 or the time stop close a plan. T1 is a milestone, except when
there is no T2, where T1 closes it. Price seen before entry cannot trigger a level. Premiums are
observed quotes or trades, not your fills.

### Checking it

```bash
python scripts/verify_index_scalp_feeds.py          # feeds usable?
python scripts/replay_index_scalp.py --days 15      # 5-minute engine, CE and PE separately
python scripts/replay_index_scalp.py --days 60 --compare-fvg --min-winner-retention <percent>
python scripts/validate_options.py                  # option model estimates vs observed
```

Replays measure index points. They are not premium P&L and do not include every live gate.

---

## 🎯 DORE — F&O Options Engine

DORE is architecturally independent of the scanners above — it shares **only** the
market-data layer (OHLCV, option chain, symbol master), never scores or classifications.

### Which engine is live

| | **DORE Options Engine** (live) | **DORE 2.0** (retired) |
|---|---|---|
| Module | `utils/dore_options_engine.py` | `utils/dore_engine.py` |
| Driven by | `dore_options_scan.py` (Stage 1) + `dore_live_state.py` (Stage 2) | `fo_scan.py`, `index_dore_job.py` |
| Settings | `DoreOptionsSettings` (in-module) | `utils/dore_settings.py` |
| Scheduler jobs | runs inside `live_scanner` + `dore_live_state` | `fo_scan`, `index_dore` — **both disabled** |
| Read by any UI page? | **Yes** — Live Scan + Active Plans tabs | **No** — nothing consumes its output |

DORE 2.0's Stage 0–5b design (Trend → Execution → Derivative → Option Intelligence →
Risk → Opportunity → Strike/Expiry) is preserved in `dore_engine.py` for reference and
rollback, but its scheduler entries were commented out (2026-09-15) after both jobs were
traced to Upstox option-chain 429s — three concurrent 60s jobs contending for one token's
rate-limit budget, for output nothing reads.

### Live pipeline

```
live_scanner cycle (~5min)
  └─ dore_options_scan.py ── spot OHLCV + futures OHLCV (O/H/L/C) + option chain
        └─ dore_options_engine.compute_dore_trade_plan()
              │
              ├─ Qualification score            (spot momentum — feeds ranking, not direction)
              ├─ DIRECTION (CE/PE):
              │     1. SMC structural read on FUTURES OHLC (order blocks + SMCState)
              │        → decides direction when evidence_tier ≥ smc_direction_min_evidence_tier
              │     2. fallback: EMA9/21 cross (futures-confirmed, else spot)
              │     → recorded as direction_source: SMC-Futures | SMC-Spot | Futures-EMA | Spot-EMA
              ├─ Structural anchor / geometry    (order-block-anchored entry/SL/target, R:R gate)
              ├─ Strike selection                (chain-driven: premium, delta, strike_interval)
              ├─ Premium + OI/liquidity validation (incl. PCR agreement/conflict)
              ├─ IV gates                        (IV-crush hard gate, CE/PE skew caution)
              └─ Final weighted score → OptionTradePlan
        └─ rank_recommendations() → dore_technical_plans snapshot
        └─ dore_options_persistence: mint / entry-lock / close → dore_options_plans

dore_live_state cycle (60s)
  └─ refreshes ONLY market-dependent fields on open plans
     (premium, OI, IV, POP, drift %, entry_trigger_status). Never re-decides direction.
```

**Direction is the only place futures data feeds the decision.** Everything downstream
(structural anchor, strikes, validation, scoring) works off spot price levels and the
option chain, keyed to whichever direction the SMC/EMA step settled on.

### Notable gates

- **SMC-on-Futures direction** (`use_smc_direction`, default on) — the SMC read runs on the
  futures contract's own OHLC, falling back to spot only when no usable futures series is
  available. Fail-soft throughout: a symbol never goes directionless.
- **PCR never gates a trade.** It only adjusts the OI-quality sub-score; direction stays with
  SMC/EMA. (An earlier index-only demotion on PCR conflict has been removed.)
- **IV-crush hard gate** (`enable_iv_crush_hard_gate`, trips at IV rank ≥ 90).
- **CE/PE IV skew caution** (`iv_skew_caution_threshold_pp`, default 3.0pp) — both
  `fetch_stock_atm_option()` (stocks) and `fetch_oi_resistance()` (indices) return
  `ce_iv`/`pe_iv` separately; the index path used to collapse them into one blended
  average and discard the skew.

> **Terminology note:** "Stage 1 / Stage 2" refers to *cadence* (`dore_options_scan.py`
> ~5min vs. `dore_live_state.py` ~60s), not to DORE 2.0's Stage 0–5b *scoring* stages.
> The two numbering schemes are unrelated.

---

## 🧪 Backtest Methodology

- **Data**: yfinance daily OHLCV (`.NS` suffix), pinned to `yfinance==0.2.66`
- **Signal generation**: Walk-forward day-by-day — no look-ahead bias
- **Entry**: Next-bar open after signal
- **Exit priority**: SL hit → T2 hit → T1 hit → timeout after N days
- **Execution**: threaded (not multiprocess) — `ProcessPoolExecutor` deadlocks when forked
  inside Streamlit's multi-threaded runtime on Linux, so `use_processes` defaults to `False`
- **Metrics**: Win rate, avg win/loss, profit factor, expectancy, R:R, per-symbol breakdown
- **Storage**: Trade log saved to the database

---

## 🗄️ Data Layer

- **yfinance** — primary historical/daily OHLCV source for the legacy scanner and backtester.
- **Upstox** — live quotes, option chain, and F&O instrument resolution (`utils/upstox_client.py`);
  feeds DORE, the F&O scan panel, Market Intelligence, and the Data Source Check page.
  Note: Upstox's `instrument_type` label for equities is `'EQUITY'`, not `'EQ'` — a past
  source of near-total F&O instrument-key resolution failures if assumed otherwise.
- **Request budget** — `utils/upstox_budget.py` shares one per-minute and per-30-minute
  allowance across the app's Upstox calls and pauses after a 429.
- **`utils/history_store.py`** — two-tier Parquet-on-disk + database cache, purpose-built to
  survive Streamlit Community Cloud's ephemeral filesystem between redeploys. Live in-RAM
  history is trimmed to a 280-bar-per-symbol ring buffer to bound memory growth.
- **Neon (Postgres)** — persistence for scan snapshots, trade plans, backtest logs, portfolio
  state and OI/premium history. Accessed directly with psycopg2 (`utils/db.py`); configure
  `NEON_DATABASE_URL`.

  **Snapshot vs. state tables (2026-08-04 migration):** most sections (`market_intelligence`,
  `dore_options_scan`, `dore_technical_plans`, `scan_snapshots`/archive/sector history) are
  still append-only — one new row per producer cycle, pruned on a retention schedule (see
  `utils/supabase_client.py`'s `prune_scan_snapshot_tables()`). `live_scanner` and
  `dore_live_state` are the exception: they used to follow the same append-only pattern but
  hit database size limits — `live_scanner_snapshots` alone reached 1.22GB (~98% of the
  whole database) in about 28 hours, since there's only ever one current record per stock
  that matters, not a growing history of full-universe blobs. Both sections now UPSERT one
  row per symbol into a fixed-size `*_state` table instead, keeping table size bounded by
  symbol count rather than uptime — see `utils/scan_state.py`'s `_STATE_SECTIONS` for the
  current mapping and full rationale.

  **Read-side caching:** `utils/snapshot_cache.py` sits in front of `scan_state`'s reads for
  Streamlit-side (page/fragment) callers, keyed on `(section, version)` rather than a fixed
  TTL — the first caller in any browser tab to see a new version pays for the real database
  read, every other caller sharing that version gets the same cached object, and a genuine
  version bump is never served stale. Deliberately **not** used by the scheduler or by DORE
  Stage 1/2 producer code, which need a fresh read every cycle regardless of what any
  browser tab has cached.

  **Retention:** database space is limited, so every insert-only table needs an explicit retention cap — see
  `utils/supabase_client.py`'s `prune_scan_snapshot_tables()` and the `prune_snapshot_table`/
  `prune_backtest_results` Postgres functions it calls. `backtest_results` in particular is
  pruned by **run count** (most recent N `run_at` values), not row count, since a plain
  row-count cap could silently truncate the older half of the oldest surviving run.

---

## ⏱️ Background Scheduling

Market Intelligence (~180s), DORE Stage 2 / Live Market Refresh (~60s, includes index-level
DORE compute for NIFTY/SENSEX/BANKNIFTY), Index Scalp (~60s), and the Live Scanner (~5min, batched, with
DORE Stage 1 Technical Plans produced once per Live Scanner cycle) run as background loops,
coordinated by **one of two interchangeable mechanisms**:

- `scheduler/scan_worker.py` — a standalone process (`python -m scheduler.scan_worker`),
  the preferred setup for hosts that can run a second process.
- `utils/inprocess_scheduler.py` — the same jobs run as daemon threads inside the Streamlit
  process itself, for single-process-only hosts (e.g. Streamlit Community Cloud). Started
  automatically from `app.py` after the first page's initial synchronous render.

Both coordinate through an ownership lock in `utils/system_state.py`, so accidentally
running both in the same deployment is safe (one claims the lock, the other backs off)
rather than silently double-executing every job.

> **Note:** the two legacy DORE 2.0 jobs — `fo_scan` and `index_dore` (both ~60s) — are
> **disabled** in `scheduler/scan_worker.py`'s `JOBS` list. Briefly restored 2026-09-09,
> they were commented back out on 2026-09-15: nothing in the UI reads either one, yet both
> hit Upstox's option-chain endpoint every 60s, drawing on the *same* per-token rate-limit
> budget as `dore_live_state` (the actually-live pipeline). Traced from a `scan_health_monitor`
> RAM warning plus a burst of 429s (NIFTY rate-limited 6× in 12s, several stocks dropped after
> exhausting retries). Their compute functions are left defined for a future restore.
>
> Market Intelligence's cadence was slowed from an original 30s to 180s (2026-07-25) once
> profiling showed the 30s interval was doing 3-4 full index OHLCV/OI fetches per call —
> far more frequently than that data actually changes.
>
> **Market-hours pausing** goes through `utils/system_state.py`'s `market_hours_pause_active()`
> (2026-09-09), which honours the Settings toggle — not a bare wall-clock
> `is_market_hours_ist()` call. Use it for any new pause check.

**Self-protection:** both loop mechanisms check `utils/scan_health_monitor.py` before each
cycle and skip it (rather than risk an OOM kill) if resident memory or CPU is over a
configured threshold — see that module for current `RAM_WARN_MB`/`RAM_CRITICAL_MB` values,
which are tuned for Streamlit Community Cloud's free-tier container ceiling and may need
raising/lowering on a different host.

---

## 🌐 Deployment

### Streamlit Community Cloud (free)

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Set **Main file**: `app.py`
4. Add secrets in **Advanced settings → Secrets** (paste your `secrets.toml` contents)
5. Background scans run in-process automatically (`utils/inprocess_scheduler.py`) — no
   second process needed on this host.
6. Also add these to **Secrets**, as top-level entries, to limit memory fragmentation:
   ```toml
   MALLOC_ARENA_MAX = "2"
   MALLOC_TRIM_THRESHOLD_ = "65536"
   ```
   The app also applies the tuning itself at startup (`utils/malloc_tuning.py`). Reboot after
   changing them.

> ⚠️ **Do not leave the memory profiler on.** `MASTERSCANNER_MEMORY_PROFILE=1` is a temporary
> diagnostic: a single run has taken over 40 seconds, every 5 minutes, slowing other jobs.
> Remove it after an investigation. The **Capture Memory Snapshot** button runs the same scan.

In-process, the live scanner uses 3 workers and batches of 25; the standalone worker uses
larger values (`scheduler/scan_worker.py`).

### Self-hosted / VPS (with a standalone scheduler process)

```bash
export MALLOC_ARENA_MAX=2   # see note above — must be set before either process starts
streamlit run app.py --server.port 8501 --server.headless true
python -m scheduler.scan_worker   # optional: run as a separate always-on process
```

Use **nginx** as a reverse proxy and **systemd** or **pm2** to keep both processes running.

---

## 📦 Dependencies

See `requirements.txt` for versions and the reasons for each pin.

| Package | Purpose |
|---|---|
| `streamlit`, `starlette<1.0` | Web app; the starlette pin avoids a startup crash |
| `pandas==2.2.3`, `numpy==1.26.4`, `scipy` | Data and numerics |
| `psycopg2-binary` | Neon/Postgres client |
| `yfinance==0.2.66` | Daily OHLCV for the scanner and backtester |
| `requests`, `python-dotenv` | Upstox REST calls and local `.env` |
| `openai`, `groq` | Agent tab and news sentiment |
| `plotly`, `pyarrow`, `feedparser`, `psutil` | Charts, Parquet cache, RSS, health checks |

## 🧰 Tests

```bash
pip install pytest
python -m pytest
python -m pytest tests/test_index_scalp*.py    # Index Scalp only
```

---

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. It does not constitute
financial advice. Always do your own research before making any investment decisions.
Past backtest performance does not guarantee future results.

---

## 📄 License

MIT License — free to use, modify, and distribute.
