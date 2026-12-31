# Stock Scalp (paper) and the DORE auto-scan switch

## Worker sequence
| Job | Before | After (default) |
|---|---|---|
| market_intelligence (180s) | runs | unchanged |
| dore_live_state (60s) | runs | not registered |
| index_scalp (60s) | runs | unchanged |
| live_scanner (5 min) | + DORE Stage 1 | scan unchanged, Stage 1 skipped |
| retention | prunes DORE | DORE plan / IV / OI / premium pruning skipped |
| stock_scalp_monitor (60s) | - | new, critical Upstox priority |
| stock_scalp (300s) | - | new, bulk priority |

DORE points gated: `_run_live_scanner_loop` (Stage 1), `JOBS` (Stage 2), `_run_retention_loop`.
The standalone worker and the in-app scheduler share all three.

## Data flow
Nifty 200 ∩ F&O -> one batch quote + Live Scanner RS / volume ratio -> top 20 -> 5m candles -> stock filters ->
four-vote direction (own VWAP) -> expiry (DORE rollover) -> index_scalp.pick_contract -> DORE Greek validation ->
index_scalp.build_levels -> sizing -> stock_scalp_plans -> monitor (batch quote) -> exit at observed bid.

## Environment variables
| Name | Default |
|---|---|
| DORE_AUTO_ENABLED | false |
| STOCK_SCALP_ENABLED | true (false stops new trades; open ones are still monitored) |
| STOCK_SCALP_CAPITAL | 500000 |
| STOCK_SCALP_RISK_PCT | 0.5 |
| STOCK_SCALP_DAILY_LOSS_PCT | 1.5 |
| STOCK_SCALP_MAX_PREMIUM | 15000 |
Other thresholds: `StockScalpSettings` in utils/stock_scalp.py.

## Manual DORE
    python scripts/run_dore.py --stage 1
    python scripts/run_dore.py --stage 2
    python scripts/run_dore.py --stage both --live-write      # type LIVE to confirm

## Entry freshness
Entry needs an underlying quote no older than 60s (`entry_quote_max_age_secs`), including `last_trade_time`
when sent. A candidate is re-quoted after its candles and chain load, then re-checked before the paper entry.
Exits accept quotes up to 180s. `last_trade_time` is used only when `timestamp` is absent, with a 60s limit.

## Upstox requests and budget telemetry
Each `[stock_scalp] scan:` log line shows this pass's granted / refused / rate_limited / retries by tag, and
the process-wide 60s and 30m usage. A separate standalone worker or page process has its own counters.
Estimate from the code, not measured: scan 6 x (1 quote + up to 20 intraday + a chain and a re-quote per live
signal) per 30 minutes; monitor 30. Once a day per symbol: warm-up candles and contract list.

## Deploy
1. Run migrations/2026-12-30_stock_scalp_plans.sql on Neon.
2. Deploy. Leave DORE_AUTO_ENABLED unset. Restart the standalone worker if you use one.
3. In market hours check the logs for "[stock_scalp] scan:" and its reject counts.

## Rollback
- Stock Scalp only: STOCK_SCALP_ENABLED=false.
- DORE back on: DORE_AUTO_ENABLED=true and restart. Stalled open plans resume and may close at once on time limits.
- Full: revert the commit. The new table can stay.

## Known limitations
- Paper only. Not backtested; thresholds are starting assumptions.
- Stocks outside the top 20 are not examined.
- Exits are checked every 60s against the bid, so a touch between checks is missed and a stop can fill worse.
- Upstox quote time and circuit-limit fields are not yet verified on live responses. If circuit limits are missing
  every stock is rejected ("circuit limits unavailable"); if quote times are missing, trades are not exited and
  close as UNPRICED the next day. Check both on the first live session.
- Charges and slippage use Index Scalp's assumed rates.
- The Nifty 200 list comes from NSE once a day; if that fails on a fresh start there are no candidates.
