# Option Analytics V3.1 — correction report

Branch `option-analytics-v3.1`, on top of the V3 WIP (3 commits over `b203861`). Not merged to `main`.

## File-by-file changes (V3.1 commit)
| File | Change |
|---|---|
| `utils/dore_options_engine.py` | `option_analytics_hold_sessions` (P1); forecast-vol blend from realised + ATM implied, no analytics without implied (P2); baseline / ranked / actual labels, ranking computed from the baseline (P4) |
| `utils/option_analytics.py` | `strike_report` returns `realised_vol`, `implied_vol`, `forecast_vol` separately (P5) |
| `utils/index_scalp.py` | first touch driven by forecast vol (P2); `model_gates_enabled=False` so entry decisions match `main` |
| `utils/option_analytics_live.py` | only filled positions count, at open quantity; unfilled and unpriced listed (P3); session-based hold |
| `utils/position_accounting.py` | `fill_id` / `order_id` / `position_id`, duplicate protection, brokerage once per order, entry costs follow units (P6) |
| `utils/option_validation.py` | pending/completed records, scalp prediction outcomes, DORE reconciliation, slippage metric (P7) |
| `utils/index_scalp_persistence.py` | logs a prediction when a plan is minted and completes it on close |
| `scripts/validate_options.py` | reconciles, then reports with sample-size status |
| `pages/scanner.py` | order / trade id inputs, filled-only portfolio, volatility and model-R:R lines |
| `requirements-dev.txt` | `pytest`, `pgserver` |
| `tests/` | `test_option_integration.py`, `test_option_validation_db.py` (new); `test_option_analytics.py` updated |

## Test execution (2026-12-29, Python 3.12)
| Suite | Result |
|---|---|
| V3 mathematical | 73 passed |
| Shared analytics | 13 passed |
| Integration (P1–P6) | 20 passed |
| Validation and fills on real PostgreSQL | 4 passed |
| All DORE (`test_dore*`) | 993 passed |
| All Index Scalp (`test_index_scalp*`) | 157 passed |
| Full repository | 2411 passed, 10 failed, 4 skipped |

The 10 failures are the identical tests that fail on `origin/main` (7 `test_cv4_activation_gate`, 1 each in
`test_cas_frozen_close_and_splits`, `test_sector_rotation_signal`, `test_setup_closed_price`).

Decision parity with `origin/main`: 24 synthetic scenarios (8 DORE plans, 12 scalp signals among them),
0 differences in selection, direction, score, stops, targets, scalp status, reason and R:R.

## Production integration
Off: Greek / EV ranking (`enable_greek_strike_ranking`), model gates (`model_gates_enabled`), probability
display (`show_model_probabilities`). No probability is used to qualify anything.

Visible changes if merged (display and logging only):
* Index Scalp premium SL / T1 / T2 figures become model estimates (index levels unchanged). The R:R that filters
  trades is still delta-only, so the two are on different bases; the model R:R is shown beside it.
* DORE plan reasons gain one analytics line; new panels for option analytics and filled positions.
* Extra writes to the database at scan time and while scalp plans are open.

Before using the new panels, run the validation and fills SQL once. `option_fills` from the V2 SQL, if it was
created, is unused and can be dropped.

## Known limitations
* Nothing has been run against live Upstox or the production database.
* Forecast volatility: see the V3.2 section below.
* Depth is Level-1 only. DORE has no order size, so its model EV includes spread but no extra slippage or charges.
* DORE outcomes use daily closes (no bid), need the script run manually, and are unavailable once a contract expires.
* Scalp outcomes are reconciled only while the panel or scheduler is running.
* Fills are typed in by hand, long options only; a spread cannot be recorded as one position.
* The live analytics screen has no realised volatility and compares spreads using implied volatility only.
* No calibration claim is possible until 30 completed observations exist, and 30 is a floor, not proof.

## V3.2 changes
* **Premium forecasts.** At entry, pending forecasts for the T1, SL and T2 premiums are stored; each is completed
  with the bid seen when its index level is touched, or marked not reached / unavailable. The older per-tick
  sample is now reported as *repricing* error, because it uses the index level actually reached.
* **Fills.** Check and insert run in one transaction under advisory locks; safe to retry.

## Forecast volatility: what it is and is not
* It is a fixed variance blend of realised and implied volatility, 40 / 60, or 15 / 85 with one session or less to
  expiry. The weights are not fitted or tested; `walk_forward_blend` has never been run on market data.
* Its accuracy is **not measured**: nothing records forecast against subsequently realised volatility.
* Because implied dominates, forecast stays near implied, so model EV is mostly costs; its sign largely follows
  whether realised is above or below implied.
* The holding period does not change the forecast: 1 session and 5 sessions get the same number.
* DORE uses one ATM-based forecast for every strike. A strike whose IV is above ATM (skew) shows lower EV for that
  reason alone, which affects the ranked pick.
* Index Scalp blends with the strike's own IV when ATM IV is missing; without enough bars for realised volatility
  it shows no model. DORE shows no model without ATM IV, and uses implied only if realised is missing.
* Realised estimators differ: Index Scalp uses 5-minute ranges (no overnight gaps, biased low by discrete
  sampling); DORE uses 20 daily bars (overnight included, no awareness of results or events).
* The result is clamped to 5%-150%, held constant over the hold, and the analytics screen uses implied only.

## Outcome capture limits
* A touch is detected on a completed 5-minute bar and the quote is accepted up to 10 minutes after it, so the
  observed bid can be up to 15 minutes from the actual touch.
* Observation needs the panel or scheduler running. Missed quotes are "unavailable", never estimated.

## V3.2 test run (2026-12-29)
DORE, Index Scalp and option tests: 1266 passed. Full repository: 2417 passed, 4 skipped, 10 failed (the same 10
as before, also failing on `origin/main`). The test table above is the V3.1 run.
