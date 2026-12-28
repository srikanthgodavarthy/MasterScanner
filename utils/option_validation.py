"""utils/option_validation.py -- forward validation of the option models: what is logged, and the metrics.

No historical bid/ask exists to backtest against, so evidence accumulates from live use. Metrics below the
minimum sample report "insufficient data"; nothing is activated automatically."""
from __future__ import annotations

import logging
from datetime import datetime

from utils import db
from utils import option_analytics as oa

logger = logging.getLogger(__name__)
MIN_SAMPLE = 30

VALIDATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS option_validation_log (
    kind     text NOT NULL,
    key      text NOT NULL,
    at       timestamp NOT NULL,
    payload  jsonb NOT NULL,
    PRIMARY KEY (kind, key)
);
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


def log_dore_shadow(plan, now: datetime) -> None:
    """One record per symbol / direction / day: current pick, ranked pick and spread, at executable prices."""
    an = getattr(plan, "analytics", None)
    if an:
        log("dore_pick", f"{plan.symbol}|{plan.direction}|{now:%Y-%m-%d}", now, {
            "symbol": plan.symbol, "direction": plan.direction, "expiry": plan.expiry,
            "current": {"strike": an["strike"], "debit": an["debit"]},
            "shadow": {"strike": an["shadow_strike"], "debit": an.get("shadow_debit")},
            "spread": an.get("best_spread")})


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


def calibration(plans: list) -> dict:
    """Closed scalp plans: predicted P(T1 before SL) against what happened (Brier, and four bins)."""
    pairs = [(p["levels"]["analytics"]["p_t1"], 1.0 if p.get("t1_hit_at") else 0.0) for p in plans
             if (p.get("levels", {}).get("analytics") or {}).get("p_t1") is not None
             and p.get("result_r") is not None]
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


def compare(pairs: list) -> dict:
    """[(baseline_return_pct, alternative_return_pct)] -> mean returns and how often the alternative won."""
    out = _enough(len(pairs))
    if pairs:
        a, b = zip(*pairs)
        out.update(baseline_mean_pct=round(sum(a) / len(a), 2), alternative_mean_pct=round(sum(b) / len(b), 2),
                   alternative_won_pct=round(sum(y > x for x, y in pairs) / len(pairs) * 100, 1))
    return out
