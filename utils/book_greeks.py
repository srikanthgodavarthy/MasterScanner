"""utils/book_greeks.py -- book-level Greeks of the ACTIVE DORE plans (2026-12-14, item 2).

Pure functions, no I/O: callers pass the plan rows (utils.dore_options_persistence.
active_plan_rows(), which now carry live_delta / live_vega / live_theta / live_gamma) and the
two inputs the feed does not supply.

ASSUMPTIONS (returned in the result so a display can print them next to the number):
  * 1 lot per plan. Upstox gives no per-symbol lot size, and utils.settings_defaults has one
    `stock_lot_size` for every F&O stock, so a rupee figure scaled by it is only right when the
    caller passes the true lot per symbol in `lot_size_by_symbol`. Until then the label must read
    "assumes 1 lot per plan" and the number is a relative exposure, not a trading limit.
  * beta to NIFTY defaults to 1.0 per symbol when not supplied (no beta calculation exists in the
    app yet). Symbols that fell back are listed in `beta_defaulted` so it is never silent.
    beta_to_index() below is the estimator to feed it with.

Units: delta/gamma/theta/vega are the feed's RAW per-contract values. Vega is assumed per 1 IV
point and theta per calendar day -- the assumption scripts/verify_upstox_greeks_units.py checks.
Run it before trusting any rupee figure here.

  delta_rs_per_1pct_nifty = sum( delta * lot * spot * beta * 0.01 )   # long options: +premium sign in delta
  vega_rs_per_iv_pt       = sum( vega * lot )
  theta_rs_per_day        = sum( theta * lot )
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Optional, Sequence

ASSUMES_LABEL = "assumes 1 lot per plan"


def _num(v) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def beta_to_index(stock_closes: Sequence[float], index_closes: Sequence[float],
                  min_obs: int = 60) -> Optional[float]:
    """OLS beta of the stock's daily log returns on the index's, over the aligned tail of both
    series (equal-length, same dates, oldest first). None when there are fewer than `min_obs`
    returns or the index has no variance -- never a guessed number."""
    n = min(len(stock_closes), len(index_closes))
    if n < min_obs + 1:
        return None
    s, i = list(stock_closes)[-n:], list(index_closes)[-n:]
    rs, ri = [], []
    for k in range(1, n):
        if min(s[k - 1], s[k], i[k - 1], i[k]) <= 0:
            return None
        rs.append(math.log(s[k] / s[k - 1]))
        ri.append(math.log(i[k] / i[k - 1]))
    mi, ms = sum(ri) / len(ri), sum(rs) / len(rs)
    var = sum((x - mi) ** 2 for x in ri)
    if var <= 0:
        return None
    return sum((x - mi) * (y - ms) for x, y in zip(ri, rs)) / var


def book_greeks(rows: Iterable[Mapping], spot_by_symbol: Mapping[str, float],
                beta_by_symbol: Optional[Mapping[str, float]] = None,
                lot_size_by_symbol: Optional[Mapping[str, float]] = None,
                default_lot: float = 1.0) -> dict:
    """Aggregate over ACTIVE plans only. A plan with no clean live delta is skipped and listed in
    `skipped` (with why) rather than counted as zero. Vega/theta are summed independently of
    delta, so a plan with delta but no vega still contributes its delta."""
    beta_by_symbol = beta_by_symbol or {}
    lot_size_by_symbol = lot_size_by_symbol or {}
    out = {"delta_rs_per_1pct_nifty": 0.0, "vega_rs_per_iv_pt": 0.0, "theta_rs_per_day": 0.0,
           "n_plans": 0, "n_in_delta": 0, "skipped": [], "beta_defaulted": [], "lot_defaulted": [],
           "assumptions": ASSUMES_LABEL}
    for r in rows:
        st = r.get("status")
        if st is not None and st not in ("ACTIVE", "OPEN"):
            continue
        sym = str(r.get("symbol") or "")
        out["n_plans"] += 1
        lot = _num(lot_size_by_symbol.get(sym))
        if lot is None:
            lot = default_lot
            out["lot_defaulted"].append(sym)
        d, v, t = _num(r.get("live_delta")), _num(r.get("live_vega")), _num(r.get("live_theta"))
        if v is not None:
            out["vega_rs_per_iv_pt"] += v * lot
        if t is not None:
            out["theta_rs_per_day"] += t * lot
        spot = _num(spot_by_symbol.get(sym))
        if d is None or spot is None or spot <= 0:
            out["skipped"].append({"symbol": sym, "why": "no_live_delta" if d is None else "no_spot"})
            continue
        beta = _num(beta_by_symbol.get(sym))
        if beta is None:
            beta = 1.0
            out["beta_defaulted"].append(sym)
        out["delta_rs_per_1pct_nifty"] += d * lot * spot * beta * 0.01
        out["n_in_delta"] += 1
    for k in ("delta_rs_per_1pct_nifty", "vega_rs_per_iv_pt", "theta_rs_per_day"):
        out[k] = round(out[k], 2)
    out["beta_defaulted"] = sorted(set(out["beta_defaulted"]))
    out["lot_defaulted"] = sorted(set(out["lot_defaulted"]))
    return out
