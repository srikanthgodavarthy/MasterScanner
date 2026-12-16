"""
utils/greeks_monitor.py -- pure helpers for watching an open position's Greeks. No I/O, no Streamlit,
no API calls, no database access: every function takes plain values and returns plain values.

What it answers, per position:
  * How old are the live Greeks, and can they still be trusted?  -> freshness()
  * What did the Greeks look like at mint, at entry, and now?     -> compare(), position_view()
  * What changed, in neutral terms?                               -> interpret()

DIAGNOSTICS ONLY. Nothing here recommends buying or selling, and no rule treats a rising or falling
Greek as bullish or bearish: a larger |delta| means more premium sensitivity to the stock, not a better
position.

Freshness states
  FRESH        valid values, newer than `fresh_within_s` (default 120 s = two 60 s refresh cycles)
  AGING        valid values, older than that but not past `stale_after_s`
  STALE        valid values, older than `stale_after_s` (default 300 s = 5 minutes). Old but VALID: the
               numbers are the last good read, kept, never erased, and shown as stale
  INVALID      the stored values fail validation (should not happen: bad reads are never stored)
  UNAVAILABLE  no live values, or no timestamp, so the age cannot be known

Units (as DORE stores them, raw feed units): delta per INR 1 of stock, gamma per INR 1 per INR 1,
theta INR/day per option unit, vega INR per IV point per option unit, IV in percent.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Optional

FRESH, AGING, STALE, INVALID, UNAVAILABLE = "FRESH", "AGING", "STALE", "INVALID", "UNAVAILABLE"

GREEK_KEYS = ("delta", "gamma", "theta", "vega", "iv")


@dataclass(frozen=True)
class GreeksMonitorConfig:
    stale_after_s: float = 300.0     # default stale threshold: 5 minutes
    fresh_within_s: float = 120.0    # FRESH up to this age

    @staticmethod
    def from_env() -> "GreeksMonitorConfig":
        def _f(name, default):
            try:
                return float(os.environ.get(name, default))
            except (TypeError, ValueError):
                return default
        stale = _f("GREEKS_STALE_AFTER_S", 300.0)
        return GreeksMonitorConfig(stale_after_s=stale, fresh_within_s=min(_f("GREEKS_FRESH_WITHIN_S", 120.0), stale))


DEFAULT_CONFIG = GreeksMonitorConfig()


def _num(v) -> Optional[float]:
    """Finite float or None. Missing stays None -- it is never turned into 0."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def parse_ts(v) -> Optional[datetime]:
    """ISO-8601 string (or datetime) -> aware UTC datetime; None if blank/unparseable."""
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    if not v or not isinstance(v, str):
        return None
    try:
        d = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def freshness(last_ok_at, now: Optional[datetime] = None, *, has_values: bool = True,
              valid: Optional[bool] = True, config: GreeksMonitorConfig = DEFAULT_CONFIG) -> dict:
    """Status of a stored live-Greeks snapshot.
    `last_ok_at`: when the last SUCCESSFUL (validated) read was stored. `valid`: whether the stored
    values pass validation (None = not checked). An old but valid snapshot is STALE, never INVALID."""
    t = parse_ts(last_ok_at)
    now = now or datetime.now(timezone.utc)
    if not has_values or t is None:
        return {"status": UNAVAILABLE, "age_s": None, "last_ok_at": t.isoformat() if t else None,
                "reason": "no live Greeks stored yet" if not has_values else "no refresh timestamp"}
    age = max(0.0, (now - t).total_seconds())
    base = {"age_s": age, "last_ok_at": t.isoformat()}
    if valid is False:
        return {**base, "status": INVALID, "reason": "stored values fail validation"}
    if age > config.stale_after_s:
        return {**base, "status": STALE, "reason": f"last good read {fmt_age(age)} ago (limit {fmt_age(config.stale_after_s)})"}
    if age > config.fresh_within_s:
        return {**base, "status": AGING, "reason": f"last good read {fmt_age(age)} ago"}
    return {**base, "status": FRESH, "reason": ""}


def fmt_age(seconds: Optional[float]) -> str:
    if seconds is None:
        return "—"
    s = int(round(seconds))
    if s < 90:
        return f"{s}s"
    if s < 5400:
        return f"{round(s / 60)}m"
    return f"{s / 3600:.1f}h"


# ── entry vs live ─────────────────────────────────────────────────────────────
_LABELS = {"delta": "Delta", "gamma": "Gamma", "theta": "Theta (₹/day)", "vega": "Vega (₹/IV pt)", "iv": "IV (%)"}


def _change(key: str, ref: Optional[float], live: Optional[float]) -> dict:
    """Absolute and relative change from `ref` to `live`.
    delta  -> change in |delta| (exposure size; the sign only says call or put)
    theta  -> change in |theta| (daily decay size)
    iv     -> percentage POINTS; no relative change (a % of a % misleads)
    pct    -> None when the reference is missing or ~0 (undefined, not 0)."""
    if ref is None or live is None:
        return {"abs": None, "pct": None}
    if key in ("delta", "theta"):
        a, b = abs(ref), abs(live)
    else:
        a, b = ref, live
    d = b - a
    pct = None if (key == "iv" or abs(a) < 1e-12) else d / abs(a) * 100.0
    return {"abs": d, "pct": pct}


def compare(mint: Optional[Mapping], entry: Optional[Mapping], live: Optional[Mapping]) -> list:
    """One row per Greek: values at mint / at entry / live, and the change entry -> live (live vs mint
    when there is no entry snapshot, flagged by `ref`). Missing stays None."""
    rows = []
    for k in GREEK_KEYS:
        m = _num((mint or {}).get(k))
        e = _num((entry or {}).get(k))
        l = _num((live or {}).get(k))
        ref_name, ref = ("entry", e) if e is not None else (("mint", m) if m is not None else (None, None))
        rows.append({"key": k, "label": _LABELS[k], "mint": m, "entry": e, "live": l,
                     "ref": ref_name, **_change(k, ref, l)})
    return rows


_REL_QUIET = 3.0     # |change| below this % reads as "little changed"
_IV_QUIET = 0.5      # IV points


def interpret(rows: list) -> list:
    """Neutral one-line readings of how the position's sensitivities moved since the reference
    snapshot. No direction is called good or bad."""
    by = {r["key"]: r for r in rows}
    out = []

    def _line(key, up, down, still):
        r = by.get(key)
        if not r or r["abs"] is None:
            return None
        if key == "iv":
            if abs(r["abs"]) < _IV_QUIET:
                return still
            return (up if r["abs"] > 0 else down).format(v=abs(r["abs"]))
        if r["pct"] is None or abs(r["pct"]) < _REL_QUIET:
            return still
        return (up if r["pct"] > 0 else down).format(v=abs(r["pct"]))

    for key, up, down, still in (
        ("delta", "Directional exposure (|Delta|) is {v:.0f}% larger.", "Directional exposure (|Delta|) is {v:.0f}% smaller.", "Directional exposure (|Delta|) is little changed."),
        ("gamma", "Gamma is {v:.0f}% higher: delta now responds faster to stock moves.", "Gamma is {v:.0f}% lower: delta responds more slowly to stock moves.", "Gamma is little changed."),
        ("theta", "Daily theta decay is {v:.0f}% larger.", "Daily theta decay is {v:.0f}% smaller.", "Daily theta decay is little changed."),
        ("vega", "Vega exposure is {v:.0f}% larger: premium is more sensitive to IV.", "Vega exposure is {v:.0f}% smaller: premium is less sensitive to IV.", "Vega exposure is little changed."),
        ("iv", "IV has expanded {v:.1f} points.", "IV has contracted {v:.1f} points.", "IV is little changed."),
    ):
        t = _line(key, up, down, still)
        if t:
            out.append(t)
    return out


def describe_reasons(codes) -> list:
    """Human wording for validation codes (errors and warnings)."""
    txt = {
        "incomplete": "one of Delta/Gamma/Theta/Vega was missing",
        "nonfinite_delta": "Delta was NaN or infinite", "nonfinite_gamma": "Gamma was NaN or infinite",
        "nonfinite_theta": "Theta was NaN or infinite", "nonfinite_vega": "Vega was NaN or infinite",
        "nonfinite_iv": "IV was NaN or infinite", "invalid_iv": "IV was not a number",
        "invalid_delta": "Delta was not a number", "invalid_gamma": "Gamma was not a number",
        "invalid_theta": "Theta was not a number", "invalid_vega": "Vega was not a number",
        "iv_nonpositive": "IV was zero or negative", "delta_range": "|Delta| above 1",
        "delta_sign": "Delta had the wrong sign for the option type", "gamma_negative": "Gamma was negative",
        "vega_negative": "Vega was negative", "theta_positive": "Theta was positive",
        "theta_exceeds_premium": "daily Theta exceeded the premium",
        "delta_near_zero": "|Delta| is below 0.01", "theta_positive_small": "Theta slightly positive",
        "theta_large_vs_premium": "daily Theta is over half the premium",
        "iv_missing": "IV was not supplied", "iv_out_of_range": "IV outside the plausible range was ignored",
    }
    return [txt.get(c, str(c)) for c in (codes or [])]


# ── per-position view ─────────────────────────────────────────────────────────
def position_view(row: Mapping, now: Optional[datetime] = None, *,
                  latest_read: Optional[Mapping] = None,
                  config: GreeksMonitorConfig = DEFAULT_CONFIG) -> dict:
    """Everything the Greeks detail needs for one active plan, from its Active Plans row.

    `latest_read`: optional result of validating the MOST RECENT live read (dore_options_engine.
    validate_raw_greeks), used only to show why a refresh was refused. The stored last-good values are
    never replaced by it. Never substitutes live values for the historical mint / entry snapshots."""
    mint = {"delta": row.get("greeks_delta_at_mint"), "gamma": row.get("greeks_gamma_at_mint"),
            "theta": row.get("greeks_theta_at_mint"), "vega": row.get("greeks_vega_at_mint"),
            "iv": row.get("greeks_iv_at_mint")}
    entry = {"delta": row.get("delta_at_entry"), "gamma": row.get("gamma_at_entry"),
             "theta": row.get("theta_at_entry"), "vega": row.get("vega_at_entry"), "iv": row.get("iv_at_entry")}
    live = {"delta": row.get("live_delta"), "gamma": row.get("live_gamma"), "theta": row.get("live_theta"),
            "vega": row.get("live_vega"), "iv": row.get("live_iv")}
    has_live = any(_num(v) is not None for v in live.values())
    fr = freshness(row.get("live_greeks_at"), now, has_values=has_live, config=config)
    rows = compare(mint, entry, live)
    warnings = []
    if latest_read is not None:
        if latest_read.get("errors"):
            warnings.append("Latest refresh rejected: " + "; ".join(describe_reasons(latest_read["errors"]))
                            + (". Showing the last good read." if has_live else "."))
        elif latest_read.get("warnings"):
            warnings.append("Latest refresh: " + "; ".join(describe_reasons(latest_read["warnings"])))
    chk = row.get("greeks_entry_check")
    if chk and not any(_num(v) is not None for v in entry.values()):
        warnings.append("Entry Greeks not captured: " + (", ".join(describe_reasons([chk])) if chk != "no_live_greeks"
                                                         else "the chain carried no Greeks at entry"))
    if fr["status"] == STALE:
        warnings.append("Live Greeks are stale (" + fr["reason"] + ").")
    return {
        "rows": rows, "interpretation": interpret(rows) if has_live else [],
        "freshness": fr, "warnings": warnings,
        "mint": mint, "entry": entry, "live": live,
        "entry_at": row.get("greeks_entry_at") or None, "live_at": row.get("live_greeks_at") or None,
        "has_entry": any(_num(v) is not None for v in entry.values()),
        "has_mint": any(_num(v) is not None for v in mint.values()), "has_live": has_live,
    }
