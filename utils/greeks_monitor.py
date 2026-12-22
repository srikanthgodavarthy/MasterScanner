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

import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Mapping, Optional

FRESH, AGING, STALE, INVALID, UNAVAILABLE = "FRESH", "AGING", "STALE", "INVALID", "UNAVAILABLE"
SKEW_TOLERANCE_S = 60.0     # a stamp up to this far ahead of "now" is treated as now; further ahead is INVALID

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


logger = logging.getLogger(__name__)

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
    raw_age = (now - t).total_seconds()
    if raw_age < -SKEW_TOLERANCE_S:
        # A timestamp from the future is not "fresh": it means clock skew or a timezone error, and the age
        # cannot be known. (Used to be clamped to age 0 and shown as FRESH.)
        return {"status": INVALID, "age_s": None, "last_ok_at": t.isoformat(), "skew_s": -raw_age,
                "reason": f"timestamp is {fmt_age(-raw_age)} in the future (clock skew or wrong timezone)"}
    age = max(0.0, raw_age)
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


# ── contract identity: never attach live Greeks to the wrong option ───────────────
# [2026-12-14 review F1] Expiry parsing is STRICT and fails closed. The only accepted string forms:
#   2026-12-29                    ISO date, zero-padded, exactly 10 characters
#   2026-12-29T15:30[:SS[.ffffff]][Z|+HH:MM]  (also with a space instead of 'T')   ISO timestamp
#   29-12-2026                    dd-mm-yyyy, zero-padded
#   29-Dec-2026 / 29Dec2026       dd-Mon-yyyy / ddMonyyyy (English month abbreviation, any case)
#   20261229                      yyyymmdd
# Anything else -- trailing characters, out-of-range time parts, slash dates (dd/mm vs mm/dd is ambiguous),
# non-padded fields, NUL bytes -- is None. Leading/trailing whitespace is the only thing trimmed.
_IST = timezone(timedelta(hours=5, minutes=30))
_RE_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_RE_ISO_TS = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d{1,6})?)?(Z|[+-]\d{2}:\d{2})?")
_RE_DMY = re.compile(r"\d{2}-\d{2}-\d{4}")
_RE_DMONY = re.compile(r"\d{2}-?[A-Za-z]{3}-?\d{4}")
_RE_YMD8 = re.compile(r"\d{8}")


def _date_of(d: datetime) -> str:
    """Calendar date of a datetime. A timezone-aware value is converted to IST first: NSE expiries are
    IST dates, so 2026-12-28 20:00 UTC is the 29th. A naive value is read as written."""
    if d.tzinfo is not None:
        d = d.astimezone(_IST)
    return d.date().isoformat()


def normalize_expiry(v) -> Optional[str]:
    """Expiry -> 'YYYY-MM-DD', or None when it cannot be read with certainty (fail-closed; see the format
    list above). Also accepts date / datetime / pandas Timestamp objects (NaT -> None); tz-aware values are
    converted to IST before the date is taken. Never guesses, never truncates."""
    if v is None or isinstance(v, bool):
        return None
    try:
        if v != v:                              # NaN / pandas NaT (NaT is a datetime subclass, so check first)
            return None
    except Exception:
        return None
    if isinstance(v, datetime):
        return _date_of(v)
    if isinstance(v, date):
        return v.isoformat()
    if hasattr(v, "to_pydatetime"):            # pandas Timestamp without importing pandas
        try:
            d = v.to_pydatetime()
        except Exception:
            return None
        return _date_of(d) if isinstance(d, datetime) else None
    if not isinstance(v, str):
        return None
    t = v.strip()
    try:
        if _RE_ISO_DATE.fullmatch(t):
            return datetime.strptime(t, "%Y-%m-%d").date().isoformat()
        if _RE_ISO_TS.fullmatch(t):
            return _date_of(datetime.fromisoformat(t.replace("Z", "+00:00")))
        if _RE_DMY.fullmatch(t):
            return datetime.strptime(t, "%d-%m-%Y").date().isoformat()
        if _RE_DMONY.fullmatch(t):
            t2 = re.sub(r"(?<=\d)-?(?=[A-Za-z])|(?<=[A-Za-z])-?(?=\d)", "-", t)        # 29Dec2026 -> 29-Dec-2026
            return datetime.strptime(t2, "%d-%b-%Y").date().isoformat()
        if _RE_YMD8.fullmatch(t):
            return datetime.strptime(t, "%Y%m%d").date().isoformat()
    except ValueError:
        return None
    return None


def contract_key(symbol, direction, strike, expiry) -> Optional[tuple]:
    """(SYMBOL, 'CE'|'PE', strike to 2 decimals, 'YYYY-MM-DD'), or None when ANY part is missing or
    unreadable. Two plans on one stock differ by strike, direction or expiry, so all four must match."""
    if not isinstance(symbol, str) or not symbol.strip():
        return None
    d = str(direction).strip().upper() if direction is not None else ""
    if d not in ("CE", "PE"):
        return None
    k = _num(strike)
    if k is None or k <= 0:
        return None
    e = normalize_expiry(expiry)
    if e is None:
        return None
    return (symbol.strip().upper(), d, round(k, 2), e)


def _record_key(rec: Mapping) -> Optional[tuple]:
    strike = (rec.get("primary") or {}).get("strike") if isinstance(rec.get("primary"), Mapping) else None
    if strike is None:
        strike = rec.get("strike")
    return contract_key(rec.get("symbol"), rec.get("direction"), strike, rec.get("expiry"))


def index_live_records(records: Optional[Iterable[Mapping]]) -> dict:
    """Index the live-state snapshot's rows by contract. Rules that keep Greeks on the right contract:
      * a row whose symbol / direction / strike / expiry cannot be read is not indexed (counted in `unkeyed`);
      * several rows for the same contract are fine only if their raw Greeks agree (or all but one carry
        none); rows that disagree make the contract AMBIGUOUS and it is not matched at all.
    Returns {"by_key": {key: row}, "ambiguous": {key}, "unkeyed": n, "n": rows}."""
    by_key, seen, ambiguous, unkeyed, n = {}, {}, set(), 0, 0
    for rec in (records or []):
        if not isinstance(rec, Mapping):
            continue
        n += 1
        k = _record_key(rec)
        if k is None:
            unkeyed += 1
            continue
        g = rec.get("live_greeks")
        sig = None if not isinstance(g, Mapping) else tuple(
            (f, g.get(f)) for f in ("delta", "gamma", "theta", "vega", "iv"))
        if k in by_key:
            prev = seen[k]
            if sig is not None and prev is not None and sig != prev:
                ambiguous.add(k)
            elif prev is None and sig is not None:      # prefer the row that carries Greeks
                by_key[k], seen[k] = rec, sig
        else:
            by_key[k], seen[k] = rec, sig
    for k in ambiguous:
        by_key.pop(k, None)
    return {"by_key": by_key, "ambiguous": ambiguous, "unkeyed": unkeyed, "n": n}


# Outcomes of the LATEST refresh attempt, as far as the cached live-state snapshot can tell
OK, OK_WARN, REJECTED, NO_GREEKS, NO_RECORD, AMBIGUOUS, CACHE_STALE, CACHE_MISSING, QUOTE_UNAVAILABLE = (
    "OK", "OK_WITH_WARNINGS", "REJECTED", "NO_GREEKS_IN_CHAIN", "NO_MATCHING_RECORD", "AMBIGUOUS_RECORD",
    "CACHE_STALE", "CACHE_UNAVAILABLE", "QUOTE_UNAVAILABLE")


def refresh_status(row: Mapping, index: Optional[dict], snapshot_at, now: Optional[datetime] = None, *,
                   validator=None, config: GreeksMonitorConfig = DEFAULT_CONFIG) -> dict:
    """Last ATTEMPTED refresh vs last SUCCESSFUL refresh, for one plan.

      last_success_at : row["live_greeks_at"]  -- when valid Greeks were last STORED (the stored values
                        are always the last good ones; a failed refresh never replaces them)
      attempted_at    : when the live-state snapshot itself was last produced (every 60 s while the
                        scheduler runs). Not per-plan: the refresh job is a single pass over all plans.
      outcome         : what that pass found for THIS contract -- see the constants above.
      reasons/warnings: validation codes for the latest read, when there was one.

    A snapshot older than the stale threshold says nothing reliable about the latest attempt, so the
    outcome is CACHE_STALE and no per-contract claim is made from it. `validator(raw, direction, premium)`
    is injected (dore_options_engine.validate_raw_greeks) to keep this module free of engine imports."""
    now = now or datetime.now(timezone.utc)
    att = parse_ts(snapshot_at)
    out = {"last_success_at": row.get("live_greeks_at") or None,
           "attempted_at": att.isoformat() if att else None,
           "attempt_age_s": max(0.0, (now - att).total_seconds()) if att else None,
           "outcome": CACHE_MISSING, "reasons": [], "warnings": [], "detail": ""}
    if index is None or att is None:
        out["detail"] = "live-state snapshot unavailable"
        return out
    if (att - now).total_seconds() > SKEW_TOLERANCE_S:
        out["attempt_age_s"] = None
        out["detail"] = f"live-state snapshot timestamp is {fmt_age((att - now).total_seconds())} in the future (clock skew)"
        return out
    if out["attempt_age_s"] > config.stale_after_s:
        out["outcome"], out["detail"] = CACHE_STALE, f"live-state snapshot is {fmt_age(out['attempt_age_s'])} old"
        return out
    key = contract_key(row.get("symbol"), row.get("direction"), row.get("strike"), row.get("expiry"))
    if key is None:
        out["outcome"], out["detail"] = NO_RECORD, "plan contract could not be identified"
        return out
    if key in index.get("ambiguous", ()):
        out["outcome"], out["detail"] = AMBIGUOUS, "conflicting live records for this contract; none used"
        return out
    rec = index.get("by_key", {}).get(key)
    if rec is None:
        out["outcome"], out["detail"] = NO_RECORD, "no live-state record for this contract in the latest snapshot"
        return out
    raw = rec.get("live_greeks")
    has_greeks = isinstance(raw, Mapping) and any(raw.get(f) is not None
                                                  for f in ("delta", "gamma", "theta", "vega", "iv"))
    if not has_greeks:
        if "current_premium" not in rec:
            out["outcome"], out["detail"] = NO_GREEKS, "no Greeks in the live record (quote status not recorded)"
        elif _num(rec.get("current_premium")) is None:
            # no premium either: the option quote itself was not obtained. That is a failed / refused /
            # unresolved request, which says nothing about whether the exchange supplies Greeks.
            out["outcome"] = QUOTE_UNAVAILABLE
            out["detail"] = ("no option quote was obtained for this contract (request failed, was refused by "
                             "the Upstox request budget, or the contract could not be resolved)")
        else:
            out["outcome"], out["detail"] = NO_GREEKS, "the option chain carried no Greeks for this contract"
        return out
    res = validator(raw, row.get("direction"), _num(row.get("last_premium"))) if validator else None
    out["matched_key"] = key
    out["read"] = {f: raw.get(f) for f in ("delta", "gamma", "theta", "vega", "iv")}    # the matched contract's raw read
    if res is None:
        out["outcome"], out["detail"] = NO_GREEKS, "the option chain carried no Greeks for this contract"
    elif res["errors"]:
        out["outcome"], out["reasons"] = REJECTED, list(res["errors"])
        out["warnings"] = list(res["warnings"])
    else:
        out["outcome"] = OK_WARN if res["warnings"] else OK
        out["warnings"] = list(res["warnings"])
    return out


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


# ── unreadable stored values ──────────────────────────────────────────────────
_SET_LABEL = {"mint": "At-mint", "entry": "At-entry", "live": "Live"}


def _unreadable(v) -> Optional[str]:
    """Why a STORED value cannot be read as a number, or None when it can be, or when it is simply
    missing. Missing (None, or NaN, which is how a pandas row carries SQL NULL) is not an error: it
    shows as a dash. What this flags is a value that IS there but unusable -- text, a bool, +/-inf --
    which must never pass for a valid-looking zero or blank."""
    if v is None:
        return None
    if isinstance(v, bool):
        return "not a number"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "not a number"
    if f != f:
        return None
    return None if math.isfinite(f) else "not a finite number"


def field_issues(mint: Mapping, entry: Mapping, live: Mapping, row: Mapping) -> list:
    """Stored Greeks / timestamps that are present but unreadable, one dict each:
    {"set": mint|entry|live, "key": delta|...|timestamp, "problem": str}. Display-only: the values are
    left as they are (they read as missing in the table), this only says WHY a cell is empty."""
    out = []
    for name, vals in (("mint", mint), ("entry", entry), ("live", live)):
        for k in GREEK_KEYS:
            why = _unreadable((vals or {}).get(k))
            if why:
                out.append({"set": name, "key": k, "problem": why})
    for name, col in (("entry", "greeks_entry_at"), ("live", "live_greeks_at")):
        v = row.get(col)
        if v not in (None, "") and not (isinstance(v, float) and v != v) and parse_ts(v) is None:
            out.append({"set": name, "key": "timestamp", "problem": "timestamp could not be read"})
    return out


def describe_issue(i: Mapping) -> str:
    label = _SET_LABEL.get(i.get("set"), str(i.get("set")))
    what = "timestamp" if i.get("key") == "timestamp" else _LABELS.get(i.get("key"), str(i.get("key"))).split(" (")[0]
    return f"{label} {what} could not be interpreted ({i.get('problem')}); the other values are shown normally."


def _refresh_warnings(refresh, latest_read, has_live) -> list:
    """Wording for the latest refresh outcome (or the older latest_read form)."""
    out = []
    if refresh is not None:
        w = _REFRESH_WORDS.get(refresh.get("outcome"), "")
        if refresh.get("outcome") == REJECTED:
            w += ": " + "; ".join(describe_reasons(refresh.get("reasons"))) + (
                ". Showing the last good read." if has_live else ".")
        elif w and refresh.get("detail"):
            # the outcome wording already names the problem; the detail only adds the specifics
            w = {CACHE_STALE: "Latest refresh status unknown: ", CACHE_MISSING: "Latest refresh status unknown: ",
                 NO_GREEKS: "Latest refresh: ", NO_RECORD: "Latest refresh: ", QUOTE_UNAVAILABLE: "Latest refresh: ",
                 AMBIGUOUS: "Latest refresh: "}.get(refresh.get("outcome"), w + " ") + refresh["detail"]
        if w:
            out.append(w)
        if refresh.get("outcome") == OK_WARN:
            out.append("Latest refresh: " + "; ".join(describe_reasons(refresh.get("warnings"))))
    elif latest_read is not None:
        if latest_read.get("errors"):
            out.append("Latest refresh rejected: " + "; ".join(describe_reasons(latest_read["errors"]))
                            + (". Showing the last good read." if has_live else "."))
        elif latest_read.get("warnings"):
            out.append("Latest refresh: " + "; ".join(describe_reasons(latest_read["warnings"])))
    return out


# ── per-position view ─────────────────────────────────────────────────────────
def live_label(fr: Mapping) -> str:
    """Column heading for the live values. Only a FRESH read is called "Live": anything older says so."""
    st, age = fr.get("status"), fmt_age(fr.get("age_s"))
    if st == FRESH:
        return "Live"
    if st == AGING:
        return f"Live ({age} old)"
    if st == STALE:
        return f"Last good read ({age} ago)"
    if st == INVALID:
        return "Live (invalid)"
    return "Live (none)"


_REFRESH_WORDS = {
    OK: "", OK_WARN: "", REJECTED: "Latest refresh REJECTED", NO_GREEKS: "Latest refresh: chain carried no Greeks",
    NO_RECORD: "Latest refresh: no matching live-state record for this contract",
    QUOTE_UNAVAILABLE: "Latest refresh: no option quote obtained",
    AMBIGUOUS: "Latest refresh: conflicting live records, none used",
    CACHE_STALE: "Latest refresh status unknown: live-state snapshot is stale",
    CACHE_MISSING: "Latest refresh status unknown: live-state snapshot unavailable",
}


def position_view(row: Mapping, now: Optional[datetime] = None, *,
                  latest_read: Optional[Mapping] = None, refresh: Optional[Mapping] = None,
                  config: GreeksMonitorConfig = DEFAULT_CONFIG) -> dict:
    """Everything the Greeks detail needs for one active plan, from its Active Plans row.

    `refresh`: refresh_status() result (last attempted vs last successful refresh and the latest outcome).
    `latest_read` (older, still supported): a validate_raw_greeks() result for the latest read.
    Neither replaces the stored last-good values, and live values never stand in for the historical mint /
    entry snapshots. Values older than the stale threshold are labelled as such, never as current."""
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
    try:
        issues = field_issues(mint, entry, live, row)
    except Exception:
        issues = []
    warnings.extend(describe_issue(i) for i in issues)
    try:
        warnings.extend(_refresh_warnings(refresh, latest_read, has_live))
    except Exception:
        logger.warning("[greeks_monitor] refresh outcome could not be interpreted", exc_info=True)
        warnings.append("Latest refresh status could not be interpreted.")
    chk = row.get("greeks_entry_check")
    chk = row.get("greeks_entry_check")
    if chk and not any(_num(v) is not None for v in entry.values()):
        warnings.append("Entry Greeks not captured: " + (", ".join(describe_reasons([chk])) if chk != "no_live_greeks"
                                                         else "the chain carried no Greeks at entry"))
    if fr["status"] == STALE:
        warnings.append("Live Greeks are stale (" + fr["reason"] + "); figures below are the last good read, not current.")
    elif fr["status"] == INVALID:
        warnings.append("Live Greeks age cannot be trusted: " + fr["reason"] + ".")
    interp = interpret(rows) if has_live else []
    if interp and fr["status"] != FRESH:
        interp = [f"As of the last good read ({fmt_age(fr.get('age_s'))} ago): " + interp[0]] + interp[1:]
    return {
        "rows": rows, "interpretation": interp, "live_label": live_label(fr),
        "freshness": fr, "warnings": warnings, "issues": issues, "refresh": dict(refresh) if refresh else None,
        "mint": mint, "entry": entry, "live": live,
        "entry_at": row.get("greeks_entry_at") or None, "live_at": row.get("live_greeks_at") or None,
        "has_entry": any(_num(v) is not None for v in entry.values()),
        "has_mint": any(_num(v) is not None for v in mint.values()), "has_live": has_live,
    }
