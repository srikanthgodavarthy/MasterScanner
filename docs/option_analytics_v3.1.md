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
* Forecast weights (0.4 realised / 0.6 implied) are untuned; `walk_forward_blend` is not yet fed with data.
* Depth is Level-1 only. DORE has no order size, so its model EV includes spread but no extra slippage or charges.
* DORE outcomes use daily closes (no bid), need the script run manually, and are unavailable once a contract expires.
* Scalp outcomes are reconciled only while the panel or scheduler is running.
* Fills are typed in by hand, long options only; a spread cannot be recorded as one position.
* The live analytics screen has no realised volatility and compares spreads using implied volatility only.
* No calibration claim is possible until 30 completed observations exist, and 30 is a floor, not proof.
