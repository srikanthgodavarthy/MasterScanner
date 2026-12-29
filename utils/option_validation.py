"""utils/option_validation.py -- forward validation of the option models: what is logged, and the metrics.

No historical bid/ask exists to backtest against, so evidence accumulates from live use. Metrics below the
minimum sample report "insufficient data"; nothing is activated automatically."""
from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta

from utils import db
from utils import option_analytics as oa

logger = logging.getLogger(__name__)
MIN_SAMPLE = 30
PROMPT_MIN = 10                                       # a quote later than this after a touch is not that touch's
_LEVELS = (("T1", "t1_est", "t1"), ("SL", "stop_est", "stop"), ("T2", "t2_est", "t2"))

VALIDATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS option_validation_log (
    kind     text NOT NULL,
    key      text NOT NULL,
    at       timestamp NOT NULL,
    payload  jsonb NOT NULL,
    PRIMARY KEY (kind, key)
);
ALTER TABLE option_validation_log ADD COLUMN IF NOT EXISTS outcome jsonb;
ALTER TABLE option_validation_log ADD COLUMN IF NOT EXISTS completed_at timestamp;
"""


def log(kind: str, key: str, at: datetime, payload: dict) -> None:
    """Fail-soft: validation logging never affects trading."""
    try:
        if db.is_available():
            from psycopg2.extras import Json
            db.execute("INSERT INTO option_validation_log (kind, key, at, payload) VALUES (%s, %s, %s, %s) "
                       "ON CONFLICT (kind, key) DO NOTHING", (kind, key, at, Json(db.json_safe(payload))))
    except Exception:                                           # noqa: BLE001
        logger.warning("[option_validation] %s not logged", kind, exc_info=True)


def complete(kind: str, key: str, at: datetime, outcome: dict) -> None:
    """Attach the observed outcome to a pending prediction. A completed record never changes. Fail-soft."""
    try:
        if db.is_available():
            from psycopg2.extras import Json
            db.execute("UPDATE option_validation_log SET outcome = %s, completed_at = %s "
                       "WHERE kind = %s AND key = %s AND completed_at IS NULL",
                       (Json(db.json_safe(outcome)), at, kind, key))
    except Exception:                                           # noqa: BLE001
        logger.warning("[option_validation] %s outcome not stored", kind, exc_info=True)


def records(kind: str) -> list:
    return db.fetch_all("SELECT key, at, payload, outcome, completed_at FROM option_validation_log "
                        "WHERE kind = %s ORDER BY at", (kind,))


def status_counts(rows: list) -> dict:
    done = sum(1 for r in rows if r.get("completed_at"))
    return {"pending": len(rows) - done, "completed": done,
            "unavailable": sum(1 for r in rows if (r.get("outcome") or {}).get("unavailable")),
            "not_reached": sum(1 for r in rows if (r.get("outcome") or {}).get("not_reached"))}


def scalp_forecast(plan: dict, spot: float, bid: float, now: datetime):
    """Predicted vs observed bid for an open scalp plan, at the index level and time actually reached."""
    lv = plan["levels"]
    an, idx, entry = lv.get("analytics") or {}, lv["index"], lv["premium"]["entry"]
    if not all(k in an for k in ("mid", "years", "half_spread", "forward", "iv")):
        return None
    move = spot - idx["ref"]
    is_call = plan["direction"] == "CE"
    elapsed = oa.trading_minutes(plan["seen_at"], now) / oa.YEAR_MIN
    predicted = oa.project_premium(an["mid"], an["forward"], an["forward"] + move, float(plan["contract"]["strike"]),
                                   an["years"], an["iv"] / 100.0, is_call, elapsed) - an["half_spread"]
    delta_only = entry + lv["premium"]["delta_used"] * move * (1 if is_call else -1)
    return {"predicted": round(max(predicted, 0.0), 2), "delta_only": round(delta_only, 2), "observed": bid,
            "elapsed_min": round(elapsed * oa.YEAR_MIN, 1)}


def capture_scalp(plan: dict) -> None:
    """Pending records for a scalp plan, built from the STORED plan so a failed write can be repeated: one
    probability prediction and one premium forecast per level (T1, SL, T2). Idempotent."""
    lv = plan.get("levels") or {}
    an, pr, idx = lv.get("analytics"), lv.get("premium") or {}, lv.get("index") or {}
    if not an:
        return
    from utils.index_scalp import DEFAULT_SETTINGS
    pid, at, entry = plan["plan_id"], plan["seen_at"], pr["entry"]
    log("scalp_prediction", pid, at, {
        **{k: an.get(k) for k in ("p_t1", "p_sl", "realised_vol", "implied_vol", "forecast_vol")},
        "entry": entry, "stop_est": pr.get("stop_est"), "t1_est": pr.get("t1_est")})
    sign = 1.0 if plan["direction"] == "CE" else -1.0
    for name, est, level in _LEVELS:
        if pr.get(est) is None or idx.get(level) is None:
            continue
        simple = entry + pr["delta_used"] * (idx[level] - idx["ref"]) * sign
        if name == "SL":
            simple = max(simple, entry * (1.0 - DEFAULT_SETTINGS.max_loss_pct))
        log("scalp_premium", f"{pid}|{name}", at, {"level": name, "forecast": pr[est],
                                                   "delta_only": round(max(simple, 0.0), 2), "index_level": idx[level]})


def reconcile_scalp_plan(plan: dict, bid, spot, now: datetime) -> None:
    """Complete whatever the plan's current state settles. Safe to call on every tick.

    A level touched: the observed bid is kept if seen within PROMPT_MIN of the touch bar's close, else
    "unavailable"; with no quote yet it stays pending. A closed plan marks untouched levels "not_reached"."""
    pid, closed = plan["plan_id"], plan.get("status") == "CLOSED"
    reason = plan.get("closed_reason")
    if (plan.get("contract") or {}).get("exit_source") == "candle":       # a traded price, not an observed bid
        plan = {**plan, "exit_premium": None}
    if closed:
        unknown = plan.get("result_r") is None
        complete("scalp_prediction", pid, now, {"unavailable": True} if unknown else {
            "t1_hit": plan.get("t1_hit_at") is not None, "reason": reason, "result_r": plan["result_r"],
            "exit_premium": plan.get("exit_premium")})
    for name, _, _ in _LEVELS:
        key = f"{pid}|{name}"
        at = plan.get("t1_hit_at") if name == "T1" else plan.get("closed_at") if reason == name else None
        if at is None:
            if closed:                                    # a TIME exit with no bars cannot say what was touched
                complete("scalp_premium", key, now, {"unavailable": True, "why": "exit unknown"}
                         if plan.get("result_r") is None else {"not_reached": True, "closed_reason": reason})
            continue
        lag = (now - at).total_seconds() / 60.0
        # SL / T2 end the plan: its stored exit_premium is the prompt quote taken then
        stored = plan.get("exit_premium") if name != "T1" else None
        if stored is not None:
            complete("scalp_premium", key, now, {"observed": float(stored)})
        elif lag <= PROMPT_MIN and bid:
            model = scalp_forecast(plan, spot, bid, now) if spot else None
            complete("scalp_premium", key, now, {"observed": bid, "lag_min": round(lag, 1),
                                                 "repriced": model and model["predicted"]})
        elif lag > PROMPT_MIN:
            complete("scalp_premium", key, now, {"unavailable": True, "why": "no quote near the touch"})


def sweep_scalp(store, now: datetime) -> None:
    """Recover anything a failed write or a stopped app left behind (run by scripts/validate_options.py)."""
    for plan in store.load_open() + store.load_closed(500):
        capture_scalp(plan)
        reconcile_scalp_plan(plan, None, None, now)


def reconcile_dore(now: datetime, price_fn, hold_sessions: int = 2) -> dict:
    """Complete DORE picks whose holding period has ended. price_fn(symbol, leg, strike, expiry, day) -> close or
    None. Baseline and ranked strikes are each priced on their own. Unpriceable after expiry = "unavailable"."""
    from utils.nse_calendar import is_trading_day
    for r in [r for r in records("dore_pick") if not r.get("completed_at")]:
        p, day, left = r["payload"], r["at"].date(), int(hold_sessions)
        expiry = date.fromisoformat(str(p["expiry"])[:10])
        while left and day < expiry:
            day += timedelta(days=1)
            left -= is_trading_day(day)
        if day > now.date() or (day == now.date() and now.time() < time(15, 30)):
            continue

        def price(strike):
            return price_fn(p["symbol"], p["direction"], strike, p["expiry"], day)

        def ret(value, debit):
            return None if value is None or not debit else round((value / debit - 1) * 100, 2)

        base, ranked = p["baseline"], p["ranked"]
        base_px = price(base["strike"])
        if base_px is None:
            if now.date() > expiry:
                complete("dore_pick", r["key"], now, {"unavailable": True})
            continue
        differs = ranked["strike"] != base["strike"]
        ranked_px = price(ranked["strike"]) if differs else base_px
        if ranked_px is None:
            if now.date() > expiry:
                complete("dore_pick", r["key"], now, {"unavailable": True})
            continue
        spread, spread_ret = p.get("spread"), None
        if spread:
            long_px, short_px = price(spread["long_strike"]), price(spread["short_strike"])
            if long_px is not None and short_px is not None:
                spread_ret = ret(long_px - short_px, spread["debit"])
        complete("dore_pick", r["key"], now, {
            "as_of": day.isoformat(), "baseline_return_pct": ret(base_px, base["debit"]),
            "ranked_return_pct": ret(ranked_px, ranked["debit"]), "differs": differs, "spread_return_pct": spread_ret,
            # spread is built on the ACTUAL strike, so it is compared with that single option
            "single_for_spread_pct": ret(price(spread["long_strike"]), p["actual"]["debit"]) if spread else None})
    return status_counts(records("dore_pick"))


def log_dore_shadow(plan, now: datetime) -> None:
    """One record per symbol / direction / day: engine's own pick, ranked pick and actual, at executable prices."""
    an = getattr(plan, "analytics", None)
    if an:
        log("dore_pick", f"{plan.symbol}|{plan.direction}|{now:%Y-%m-%d}", now, {
            "symbol": plan.symbol, "direction": plan.direction, "expiry": plan.expiry,
            "baseline": {"label": an["baseline_label"], "strike": an["baseline_strike"], "debit": an["baseline_debit"]},
            "ranked": {"label": an["ranked_label"], "strike": an["ranked_strike"], "debit": an["ranked_debit"]},
            "actual": {"label": an["actual_label"], "strike": an["strike"], "debit": an["debit"]},
            "spread": an.get("best_spread"), "p_target": an.get("p_target"),
            "vol": {k: an.get(k) for k in ("realised_vol", "implied_vol", "forecast_vol")}})


# -- metrics (pure) ---------------------------------------------------------
def _enough(n: int) -> dict:
    return {"n": n, "status": "ok" if n >= MIN_SAMPLE else f"insufficient data (need {MIN_SAMPLE})"}


def forecast_error(rows: list) -> dict:
    """rows = payloads of scalp_forecast. Errors in % of the observed bid; positive bias = model too high."""
    rows = [r for r in rows if r.get("observed")]
    out = _enough(len(rows))
    for name in ("predicted", "delta_only"):
        errs = [(r[name] - r["observed"]) / r["observed"] * 100 for r in rows]
        if errs:
            out[name] = {"bias_pct": round(sum(errs) / len(errs), 2),
                         "mae_pct": round(sum(map(abs, errs)) / len(errs), 2)}
    return out


def premium_forecast(rows: list) -> dict:
    """Premium forecast made at entry against the bid observed when that index level was touched, per level.
    Errors in % of the observed bid; positive bias = forecast too high. Levels never reached are only counted."""
    out = {**status_counts(rows), "by_level": {}}
    for name, _, _ in _LEVELS:
        seen = [r for r in rows if r["payload"]["level"] == name and (r.get("outcome") or {}).get("observed")]
        level = _enough(len(seen))
        for field in ("forecast", "delta_only"):
            errs = [(r["payload"][field] / r["outcome"]["observed"] - 1) * 100 for r in seen]
            if errs:
                level[field] = {"bias_pct": round(sum(errs) / len(errs), 2),
                                "mae_pct": round(sum(map(abs, errs)) / len(errs), 2)}
        out["by_level"][name] = level
    return out


def calibration(rows: list) -> dict:
    """Completed scalp predictions: P(T1 before SL) against what happened (Brier, and four bins)."""
    pairs = [(r["payload"]["p_t1"], 1.0 if r["outcome"].get("t1_hit") else 0.0) for r in rows
             if r.get("outcome") and not r["outcome"].get("unavailable") and r["payload"].get("p_t1") is not None]
    out = _enough(len(pairs))
    if pairs:
        base = sum(y for _, y in pairs) / len(pairs)
        out.update(brier=round(sum((p - y) ** 2 for p, y in pairs) / len(pairs), 4),
                   brier_base_rate=round(base * (1 - base), 4), observed_rate=round(base, 3), bins=[])
        for lo in (0.0, 0.25, 0.5, 0.75):
            chunk = [(p, y) for p, y in pairs if lo <= p < lo + 0.25 or (lo == 0.75 and p == 1.0)]
            if chunk:
                out["bins"].append({"from": lo, "n": len(chunk),
                                    "predicted": round(sum(p for p, _ in chunk) / len(chunk), 3),
                                    "observed": round(sum(y for _, y in chunk) / len(chunk), 3)})
    return out


def slippage(fills: list) -> dict:
    """Recorded fills against the quote the app showed (positive = worse)."""
    from utils.position_accounting import slippage_pct
    values = [v for v in (slippage_pct(f) for f in fills) if v is not None]
    out = _enough(len(values))
    if values:
        out.update(mean_pct=round(sum(values) / len(values), 3), worst_pct=round(max(values), 3))
    return out


def compare(pairs: list) -> dict:
    """[(baseline_return_pct, alternative_return_pct)] -> mean returns and how often the alternative won."""
    out = _enough(len(pairs))
    if pairs:
        a, b = zip(*pairs)
        out.update(baseline_mean_pct=round(sum(a) / len(a), 2), alternative_mean_pct=round(sum(b) / len(b), 2),
                   alternative_won_pct=round(sum(y > x for x, y in pairs) / len(pairs) * 100, 1))
    return out
