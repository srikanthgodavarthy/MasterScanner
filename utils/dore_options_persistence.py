"""
utils/dore_options_persistence.py
──────────────────────────────────
Trade-Plan Lifecycle Persistence for utils.dore_options_engine /
utils.dore_options_scan — the DORE Options Engine's counterpart to
utils/fo_setup_persistence.py (which does the same job for the legacy
DORE 2.0 F&O screener's "fo_scan" pipeline). Deliberately a separate,
smaller module rather than a shared one: dore_options_engine.py's own
docstring is explicit that it stays architecturally independent from
DORE 2.0, and OptionTradePlan's shape (primary/conservative/aggressive
StrikeCandidate, entry_zone tuple, top-level current_premium) is
different enough from FOSetupPlan's row-shaped input that reusing
enrich_fo_opportunities_df() directly would mean bending one contract
to fit the other rather than actually sharing logic.

What this module owns:

  1. DORE Recommendation (dynamic) — direction, primary/conservative/
     aggressive strikes, confidence_score, current_premium — all
     recomputed every scan tick by compute_dore_trade_plan(). This
     module never mutates any of it.

  2. Locked Entry (persistent) — owned by THIS module. The FIRST time a
     contract (symbol + direction + strike + expiry) is seen, its
     primary.premium is frozen as entry_locked, alongside that same
     tick's stop_loss/target1/target2. Every later tick for the SAME
     contract reuses the locked entry rather than re-freezing it, and
     Drift % is reported as the live premium's move away from that one
     saved number — the plan's own "how far has this moved since I'd
     have entered" readout, independent of the entry-zone-vs-LTP check
     Stage 6 already does inside dore_options_engine.py. Every cycle a
     contract is reproduced, its `last_premium`/`last_seen_at` are
     refreshed too (2026-08-01) — entry_locked itself never moves, but
     this gives a "last known" reading for the dedicated Active Plans
     tab (see below) to show even when the main DORE Options table's
     own scan cycle hasn't reproduced this contract recently.

     2026-08-01 (revised): Drift %/P&L is deliberately NOT persisted as
     its own column — it's fully derived from last_premium and
     entry_locked (both already stored), so a stored last_drift_pct
     would just be redundant state that could drift out of sync with
     its own inputs. Every consumer computes it fresh via _drift_pct()
     at read time instead — enrich_trade_plans_with_persistence() for
     the live table's THIS-tick current_premium, active_plan_rows() for
     the Active Plans tab's last-known last_premium.

Contract identity — like the legacy module, an option contract is
symbol + direction (CE/PE) + strike + expiry (calendar date here, not
a label — see OptionTradePlan.expiry / utils.dore_options_engine's
OptionChainSnapshot.expiry). A strike/expiry roll (DORE recommending a
different strike, or the contract rolling to a new expiry) therefore
mints a fresh locked entry rather than silently reusing a stale one.

A locked plan auto-closes (stops being "open", so it no longer seeds
future ticks) once its own expiry date has passed — options are wasting
assets; there is no reason to keep comparing drift against a dead
contract's frozen entry.

2026-08-01 — Active Plans tab: the main DORE Options Engine table
(pages/scanner.py's _dore_options_plan_table_html) only ever shows THIS
cycle's live OptionTradePlan output — a contract whose symbol drops out
of MasterScanner's own Stage 0-2 funnel, or misses this cycle's
option-chain-fetch shortlist, simply isn't in that list, even though its
locked plan is still OPEN. Rather than folding "stale" rows into that
live table (which would mean rendering a recommendation the engine
didn't actually reaffirm this cycle), every OPEN locked plan is instead
always visible in a SEPARATE "Active Plans" tab — its own read
straight off dore_options_plans, independent of whatever this cycle's
live scan did or didn't reproduce, the same way the Live Scanner tab
reads its own snapshot independent of the F&O panel.

Public API
──────────
  DoreOptionsPlan                  dataclass — one frozen entry (+ locked
                                    SL/T1/T2, + last-known premium) for
                                    one option contract
  DoreOptionsPlanStatus            enum — OPEN / CLOSED
  enrich_trade_plans_with_persistence()  main integration point, called
                                    by utils.dore_options_scan (locks
                                    entries, computes Drift % for the
                                    live table)
  active_plan_rows()                builds the Active Plans tab's rows
                                    from every currently-OPEN plan

All Supabase calls live in utils/supabase_client.py (dore_options_plans
table). This module is pure logic — no Streamlit, no Upstox calls, safe
to unit-test with plain dicts/dataclasses.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Optional

from utils.plan_validation import (
    DORE_PLAN_MINT_REQUIRED_FIELDS, DORE_PLAN_MINT_CARRIED_FORWARD_REQUIRED_FIELDS,
    DORE_PLAN_TRACK_REQUIRED_FIELDS, validate_single_plan,
)
from utils.entry_snapshot import build_dore_entry_snapshot, save_dore_entry_snapshot
from utils.outcome_tracking import record_final_outcome
# [PRE_BREAKOUT activation guard] SETUP_BREAKOUT is the setup_type value
# OptionTradePlan carries once a candidate's technical read is a genuinely
# confirmed breakout (see utils.dore_options_engine.setup_aware_conviction).
# Used below to decide whether a Pre-Breakout-origin plan (source == "PB",
# see DoreOptionsPlan.source's docstring) has actually earned the right to
# activate, or is still just coiling.
from utils.dore_options_engine import SETUP_BREAKOUT, DORE_OPTIONS_DEFAULTS, is_index_symbol

logger = logging.getLogger(__name__)


def _final_outcome_for_closed_reason(closed_reason: str) -> str:
    """[2026-08-10, DORE_LIVE_SCANNER_AUDIT P0 #3] Best-effort mapping
    from this module's free-text closed_reason onto the audit's fixed
    outcome vocabulary. 'Superseded'/'Retired' closes are a systemic
    replacement, not a trader-initiated exit — mapped to MANUAL_EXIT as
    the closest existing bucket rather than inventing a new one outside
    the audit's list; the full closed_reason string is still visible on
    the dore_options_plans row itself for anyone who needs the exact
    cause.

    [2026-08-11] Added the SL_HIT branch for the new stop-loss
    auto-close above — utils.outcome_tracking's own vocabulary already
    defines SL_HIT/T1_HIT/T2_HIT, this function just never had a
    reason string that could produce them before now.
    """
    r = (closed_reason or "").lower()
    if "stop-loss" in r or "stop loss" in r:
        return "SL_HIT"
    if "expired" in r:
        return "EXPIRED"
    if "max holding period" in r:
        return "TIMEOUT"
    if "superseded" in r or "retired" in r:
        return "MANUAL_EXIT"
    if "target 2" in r or "target2" in r:
        return "T2_HIT"
    if "thesis invalidated" in r:
        return "THESIS_INVALIDATION"
    if "invalidated" in r:
        return "MANUAL_EXIT"
    return "MANUAL_EXIT"


def _record_dore_final_outcome(plan: "DoreOptionsPlan") -> None:
    try:
        record_final_outcome(
            plan_key=plan.plan_id, source="DORE", symbol=plan.symbol,
            final_outcome=_final_outcome_for_closed_reason(plan.closed_reason),
            closed_at=plan.closed_at,
        )
    except Exception:
        logger.exception("[dore_options_persistence] record_final_outcome failed for plan_id=%s", plan.plan_id)

# [2026-08-04, SG request] Every OPEN locked plan auto-closes once it's
# been open this many calendar days, full stop — regardless of whether
# it ever entered its trigger zone. Options decay; there's no reason to
# keep carrying a multi-day-old locked entry's Drift %/RR as though it
# were still a live opportunity.
#
# This constant existed before with this exact name and a similar
# intent (was 5, and per its own comment meant to apply only to a plan
# that's "never within its own trigger zone") but was never actually
# wired into enrich_trade_plans_with_persistence() — see
# _is_stale_by_age() below for where that gap is now closed. Lowered
# to 2 and made unconditional (age alone, not "never triggered") per
# SG's request.
MAX_DORE_OPTIONS_PLAN_AGE_DAYS = 2
# [2026-10-28 review] The unit is now TRADING SESSIONS elapsed since the age
# clock started (see _is_stale_by_age), not calendar days. With calendar days a
# Friday entry was closed at Monday's first cycle (3 calendar days) and a
# Thursday entry too: they got roughly one session, while Mon-Wed entries got
# two. The name is kept for import compatibility.

# [2026-08-12, two-level lifecycle refactor] Confidence floor for
# LEVEL 1 — "is this opportunity good enough to remember and monitor?"
# A contract only becomes a persisted TRACKED plan the first time it's
# seen with confidence_score >= this floor AND a structurally valid
# entry/SL/T1/T2 AND acceptable option liquidity (already enforced
# upstream by utils.dore_options_engine.validate_oi_liquidity() before
# an OptionTradePlan is ever produced — see this module's docstring).
# This is deliberately NOT the bar for actually entering a trade —
# entry is a separate, execution-driven event (see
# _try_trigger_entry() below) that fires only once live premium enters
# the plan's entry_zone. A weak read simply isn't worth remembering at
# all; it still shows up as an ordinary Live Scan recommendation, it
# just never becomes a persisted plan. Floor applies to MINTING only —
# an already-TRACKED (non-CLOSED, non-ACTIVE) plan keeps being
# monitored through normal confidence fluctuation on later cycles.
#
# [History] Was MIN_CONFIDENCE_TO_ACTIVATE = 80 under the old single-
# step model, where crossing this floor meant "lock entry immediately"
# — conflating "worth tracking" with "worth entering". Reset to 70 (its
# original 2026-08-08 value) now that tracking and entering are two
# separate gates: 70 is the Level 1 (tracking) bar; Level 2 (entry) is
# governed by the entry-zone trigger, not by confidence at all.
# Floors now live in DoreOptionsSettings (single source of truth) and are
# resolved through utils.dore_options_engine.track_floor(). These module names
# are kept as read-only aliases for existing imports.
MIN_CONFIDENCE_TO_TRACK = DORE_OPTIONS_DEFAULTS.min_confidence_to_track
MIN_CONFIDENCE_TO_TRACK_INDEX = DORE_OPTIONS_DEFAULTS.min_confidence_to_track_index
MIN_CONFIDENCE_TO_ACTIVATE = MIN_CONFIDENCE_TO_TRACK   # backward-compatible alias


def _min_confidence_to_track(dte: Optional[int], symbol: str = "", settings=DORE_OPTIONS_DEFAULTS) -> float:
    """Thin wrapper over track_floor() (index -> index floor; stock 0-2/3-5 DTE
    -> gamma floors when gamma-zone selection is on; else the flat floor)."""
    from utils.dore_options_engine import track_floor
    return track_floor(symbol, dte, settings)


def _in_rollover_window(symbol: str, expiry, settings=DORE_OPTIONS_DEFAULTS, today=None) -> bool:
    """[2026-11-18, SG request] True when `symbol` is a single stock and `expiry` is inside the
    no-fresh-buy window (settings.stock_expiry_rollover_sessions trading sessions or fewer to
    expiry -- by default from the trading day before expiry). Index options are exempt; a blank
    or unparseable expiry is never "in the window"."""
    if not expiry or not symbol or is_index_symbol(symbol):
        return False
    from utils.nse_calendar import in_stock_rollover_window
    return in_stock_rollover_window(expiry, int(getattr(settings, "stock_expiry_rollover_sessions", 1)), today)


def high_conviction_threshold(symbol, settings=DORE_OPTIONS_DEFAULTS) -> float:
    """[2026-12-01, SG request] Minimum confidence for a pre-entry plan to count as 'high
    conviction' in the primary table: primary_table_min_confidence for stocks (the 🟢 band, 75) and
    primary_table_min_confidence_index for NIFTY / BANKNIFTY / SENSEX etc. (indices score lower by
    construction -- their tracking floor is 50 vs 65 for stocks)."""
    if symbol and is_index_symbol(str(symbol)):
        return float(getattr(settings, "primary_table_min_confidence_index", 60.0))
    return float(getattr(settings, "primary_table_min_confidence", 75.0))


def activation_eligibility(symbol, confidence, settings=DORE_OPTIONS_DEFAULTS, structure=None) -> tuple:
    """[2026-12-01, SG request] (eligible, reason): may this symbol / confidence ENTER (and be minted)?
    High-conviction stocks only: an index is never eligible while activation_stocks_only is on, and a
    stock needs confidence >= high_conviction_threshold (inclusive) while
    activation_high_conviction_only is on. NaN / missing confidence is not eligible. Never raises;
    a settings error fails OPEN (eligible) so a bug here cannot silence every plan."""
    try:
        # [2026-12-11] A high-IV debit spread is a recommendation only: tracking, entry and exits are
        # single-leg, so a two-leg plan is never minted or entered automatically.
        if structure == "DEBIT_SPREAD":
            return False, "Debit spread (high IV): enter manually; two-leg plans are not auto-tracked"
        if getattr(settings, "activation_stocks_only", True) and symbol and is_index_symbol(str(symbol)):
            return False, "Index options are not activated (stocks only)"
        if getattr(settings, "activation_high_conviction_only", True):
            bar = high_conviction_threshold(symbol, settings)
            c = float(confidence) if confidence is not None and not isinstance(confidence, bool) else float("nan")
            if not c >= bar:
                shown = "n/a" if c != c else f"{c:.0f}"
                return False, f"Below the high-conviction bar (confidence {shown} < {bar:g})"
        return True, ""
    except Exception:
        return True, ""


def _minutes_since(iso_ts, now=None):
    """Wall-clock minutes since a stored ISO timestamp, or None if unparseable."""
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_ts))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return ((now or datetime.now(timezone.utc)) - dt).total_seconds() / 60.0
    except Exception:
        return None


def entry_gate_violations(created_at, premium, now=None, settings=DORE_OPTIONS_DEFAULTS) -> list:
    """[2026-12-02] Entry-quality gates, evaluated when a plan is about to ACTIVATE.
    Returns [(code, reason, enforced), ...] -- one tuple per rule the plan breaks. `enforced`
    False means shadow mode (log/annotate only). Rules (see DoreOptionsSettings):
      MIN_PREMIUM  entry premium below min_entry_premium
      MAX_WAIT     minutes since creation above max_pre_entry_wait_minutes
    A missing/unparseable input skips that rule, and any error returns [] -- fails OPEN, like
    activation_eligibility, so a bug here can never silence every plan."""
    out: list = []
    try:
        floor = float(getattr(settings, "min_entry_premium", 0) or 0)
        if floor > 0 and premium is not None and float(premium) < floor:
            out.append(("MIN_PREMIUM",
                        f"Premium {float(premium):.2f} below the minimum entry premium {floor:g}",
                        bool(getattr(settings, "min_entry_premium_enforce", False))))
        cap = float(getattr(settings, "max_pre_entry_wait_minutes", 0) or 0)
        waited = _minutes_since(created_at, now) if cap > 0 else None
        if waited is not None and waited > cap:
            out.append(("MAX_WAIT",
                        f"Waited {waited:.0f} min since creation (max {cap:g}) -- entry window has passed",
                        bool(getattr(settings, "max_pre_entry_wait_enforce", False))))
    except Exception:
        return []
    return out


def is_high_conviction_entry(row, settings=DORE_OPTIONS_DEFAULTS) -> bool:
    """[2026-12-01, SG request] True for a clean, high-conviction ENTRY recommendation -- the rows
    the primary table adds beside ACTIVE plans. A row (from active_plan_rows) qualifies when ALL hold:
      * status is ENTRY_READY or IN_ENTRY_ZONE (valid structure, freshly reaffirmed, not yet entered);
      * its latest confidence (confidence_at_entry, refreshed every fresh cycle while pre-entry) is at
        least high_conviction_threshold() -- inclusive;
      * nothing is blocking entry (activation_blocked_reason empty): a recommendation the underlying
        isn't confirming, or that is inside the late-entry / expiry no-buy window or held back by the
        one-strike-per-stock rule, isn't something to act on, so it stays in the Pre-entry panel with
        its reason;
      * it isn't inactive (expired / past max holding).
    primary_table_show_entry_recommendations=False turns the whole rule off."""
    if not getattr(settings, "primary_table_show_entry_recommendations", True):
        return False
    try:
        if _sval(row.get("status")) not in (DoreOptionsPlanStatus.ENTRY_READY.value,
                                            DoreOptionsPlanStatus.IN_ENTRY_ZONE.value):
            return False
        if row.get("is_inactive") or str(row.get("activation_blocked_reason") or "").strip():
            return False
        conf = row.get("confidence_at_entry")
        if conf is None or isinstance(conf, bool):
            return False
        conf = float(conf)
        if conf != conf:
            return False
        return conf >= high_conviction_threshold(row.get("symbol"), settings)
    except Exception:
        return False


def _is_executable(symbol: str, dte: Optional[int], settings=DORE_OPTIONS_DEFAULTS,
                   expiry=None, today=None) -> bool:
    """[2026-08-25, SG request] Tradability floor, separate from and
    checked alongside _min_confidence_to_track — a real broker
    restriction (single-stock options can't be freshly bought within
    settings.min_dte_stock_options days of expiry), not a quality/
    confidence judgment. No confidence score should be able to override
    this, so it's a hard boolean, not a threshold that scales with
    signal strength. Index options (NIFTY/SENSEX/BANKNIFTY) are exempt
    — cash-settled, no such restriction applies. dte=None (unknown)
    passes — same fail-open convention as _min_confidence_to_track's
    dte=None case, since we don't want a missing DTE read to silently
    block otherwise-good candidates.

    [2026-11-18, SG request] When `expiry` is given, a single stock's contract inside the
    trading-session rollover window (see _in_rollover_window) is also not executable -- this is
    the session-accurate form of the same broker rule (the DTE floor above counts calendar days
    with weekends in, so it would let a Friday through before a Monday expiry)."""
    if _in_rollover_window(symbol, expiry, settings, today):
        return False
    if dte is None or is_index_symbol(symbol):
        return True
    return dte >= getattr(settings, "min_dte_stock_options", 2)

# [Sprint 1 — Portfolio Admission, 2026-08-05] Hard cap on simultaneously
# OPEN DORE Options plans. Once at cap, a new candidate can still mint —
# but only by retiring the single weakest OPEN plan (see
# _find_weakest_open_plan()), and only when it clears
# MATERIALLY_BETTER_MARGIN over that plan's confidence_at_entry. This is
# what keeps the book from growing without bound and concentrates
# capital in the strongest live ideas instead.
#
# [2026-11-26, SG request] NO CAP by default. With 10 active plans and a +15 confidence bar to
# replace the weakest, the book was full of stock plans at 64-69 (minted at >= 65) and a plan
# would have needed ~80 to get in, so NIFTY / BANKNIFTY (confidence 58 / 66, index tracking floor
# 50) sat IN_ENTRY_ZONE blocked with "Portfolio full" while meeting every entry condition. None =
# unlimited: every plan whose entry triggers becomes ACTIVE and nothing is retired to make room.
# Set an int (it was 10) to restore the cap AND the retire-the-weakest behaviour. Same-contract
# duplicate suppression (_blocking_open_plan / MATERIALLY_BETTER_MARGIN) is separate, unchanged.
# Note this lifts the only limit on simultaneous open option positions.
#
# [2026-12-01, SG request: "Total 10 - high conviction stocks only active"] Cap restored to 10, now
# with the two things that made it fail in November: only HIGH-CONVICTION STOCK plans may enter
# (activation_eligibility), so the book can no longer fill with 64-69 confidence plans, and an
# entered plan is never retired to make room (active_cap_retires_weakest=False) -- a new candidate
# simply waits for a slot. None restores unlimited.
MAX_ACTIVE_DORE_OPTIONS_PLANS: Optional[int] = 10

# Minimum confidence_score edge a new candidate must clear over an
# existing OPEN plan's confidence_at_entry before it's allowed to
# either (a) supersede a same-symbol/same-direction plan that would
# otherwise block minting (see _blocking_open_plan()), or (b) bump the
# portfolio's weakest plan when the book is already at
# MAX_ACTIVE_DORE_OPTIONS_PLANS. A same-or-marginal read isn't worth
# closing a live plan for — this is the "materially better" bar from
# both the Duplicate Suppression and Quality Ranking asks.
MATERIALLY_BETTER_MARGIN = 15

# [2026-09-24, SG request — win-rate review] Move the stop to breakeven
# the instant T1 fires, instead of leaving sl_locked at its original
# (much wider) flat level for the rest of the plan's life. Confirmed
# live and against the 44-trade calibration sample: plans that reach
# T1 but then get stopped out average +17.82% MFE before finishing at
# -39.81% — a real, repeatable give-back, not noise (BANKNIFTY PE and
# SOLARINDS PE were caught mid-reversal doing exactly this on
# 2026-09-24: +42% and +45% MFE respectively, both giving it back
# toward the original stop with nothing protecting the gain). Applied
# once, the moment t1_hit_at is set (see the "if not locked.t1_hit_at"
# block below) — never re-applied or re-widened afterward, and never
# applied if it would LOWER the existing stop (a plan already stopped
# in above breakeven by its own dynamic SL keeps the better level).
ENABLE_BREAKEVEN_STOP_ON_T1_HIT = True


class DoreOptionsPlanStatus(str, Enum):
    """[2026-08-12, two-level lifecycle refactor] Replaces the old
    binary OPEN/CLOSED model. LEVEL 1 (candidate/plan tracking):
    TRACKED. LEVEL 2 (execution/lifecycle): WAITING_FOR_ENTRY,
    ENTRY_READY, IN_ENTRY_ZONE, ACTIVE. Terminal: CLOSED.

      TRACKED            Qualified candidate persisted, not yet
                          executable — the instant-of-mint state,
                          normally superseded same-cycle by whichever
                          of the states below actually applies.
      WAITING_FOR_ENTRY   Plan remains valid but either (a) this
                          cycle's live premium is outside the entry
                          zone, or (b) the plan wasn't reproduced by
                          this cycle's fresh scan (carried-forward —
                          still monitored, just not reaffirmed).
      ENTRY_READY         This cycle's technical/execution conditions
                          were freshly reaffirmed and are valid, but
                          live premium is still outside the entry zone.
      IN_ENTRY_ZONE       Current premium is inside the entry zone —
                          transient: a plan reaching this state is
                          immediately promoted to ACTIVE the same
                          cycle (see _try_trigger_entry()), so this
                          value is mostly informational (visible in
                          this cycle's row/UI) rather than something
                          that sits persisted for long.
      ACTIVE              Entry has actually triggered — entry_locked/
                          sl_locked/target1_locked/target2_locked are
                          now frozen at the trigger tick's values.
      CLOSED              Terminal — see `closed_reason_code`.

    `OPEN` is kept as a legacy value only: rows written by the old
    single-step model may still carry it in Supabase. Every read path
    (see is_open()/is_active() and utils.supabase_client's
    _dore_options_plan_from_row/load_open_dore_options_plans) treats a
    legacy OPEN row as equivalent to ACTIVE — under the old model,
    OPEN always meant "entry already locked," which is exactly what
    ACTIVE means now. New rows never mint as OPEN.
    """
    TRACKED         = "TRACKED"
    WAITING_FOR_ENTRY = "WAITING_FOR_ENTRY"
    ENTRY_READY     = "ENTRY_READY"
    IN_ENTRY_ZONE   = "IN_ENTRY_ZONE"
    ACTIVE          = "ACTIVE"
    CLOSED          = "CLOSED"
    OPEN            = "OPEN"    # legacy — see docstring above


# Non-terminal statuses that predate an actual locked entry (Level 1 /
# pre-execution). Anything not in this set and not CLOSED is either
# ACTIVE or the legacy OPEN value (both = "entry is locked").
_PRE_ACTIVE_STATUSES = frozenset({
    DoreOptionsPlanStatus.TRACKED.value,
    DoreOptionsPlanStatus.WAITING_FOR_ENTRY.value,
    DoreOptionsPlanStatus.ENTRY_READY.value,
    DoreOptionsPlanStatus.IN_ENTRY_ZONE.value,
})

# closed_reason_code vocabulary — a short, queryable code alongside the
# existing free-text closed_reason (kept for display/audit detail).
CLOSE_REASON_STOP_LOSS   = "STOP_LOSS"
CLOSE_REASON_TARGET_2    = "TARGET_2"
CLOSE_REASON_TIMEOUT     = "TIMEOUT"
CLOSE_REASON_EXPIRY      = "EXPIRY"
CLOSE_REASON_INVALIDATED = "INVALIDATED"
# [2026-09-21] A plan that never entered (no locked entry) and is closed for
# being stale (older than MAX_DORE_OPTIONS_PLAN_AGE_DAYS) or for its contract
# having expired. Deliberately NOT mapped to an outcome_tracking outcome: a plan
# that never traded has no win/loss/timeout to record, and writing one would
# count it as a non-win in any outcome_final-based win rate.
CLOSE_REASON_STALE_NO_ENTRY = "STALE_NO_ENTRY"
# [Structural SMC trade geometry, 2026-08-16, DORE §3] Distal-line
# thesis invalidation — see enrich_trade_plans_with_persistence()'s
# live-monitoring loop below for where this actually fires.
CLOSE_REASON_STRUCTURAL_INVALIDATION = "STRUCTURAL_INVALIDATION"


# [2026-10-08, SG request] Display status for the "Recently Retired / Closed
# Plans" table. The persisted `status` is CLOSED for every row there (it is
# the terminal state, and is_open() treats anything else as still monitored),
# so it cannot distinguish a plan that finished on its own merits from one
# that was invalidated or timed out. This derives the user-facing status
# from closed_reason_code (falling back to the free-text closed_reason for
# older rows written before the code existed) without touching persistence.
DISPLAY_STATUS_CLOSED_SL = "Closed · SL"
DISPLAY_STATUS_CLOSED_T1 = "Closed · T1"
DISPLAY_STATUS_CLOSED_T2 = "Closed · T2"
DISPLAY_STATUS_CLOSED_TIMEOUT = "Closed · Timeout"
DISPLAY_STATUS_INACTIVE  = "Inactive"


def closed_plan_display_status(closed_reason_code, closed_reason, t1_hit_at) -> str:
    """Closed = the plan met T1, T2 or SL, or timed out (the 2-session limit / contract expiry,
    [2026-12-01] Closed · Timeout). Everything else (thesis / structural invalidation,
    superseded / retired, never-entered stale) is Inactive.

    Precedence: T2 and SL are explicit exits and win. Otherwise a plan that
    had already hit T1 before it was timed out / invalidated is Closed · T1
    (T1 is a sticky milestone, not an exit — see is_t1_hit()). No T1, no
    T2, no SL -> Inactive."""
    code = str(closed_reason_code or "").upper()
    text = str(closed_reason or "").lower()
    if code == CLOSE_REASON_TARGET_2 or "target 2" in text or "target2" in text:
        return DISPLAY_STATUS_CLOSED_T2
    if code == CLOSE_REASON_STOP_LOSS or "stop-loss" in text or "stop loss" in text:
        return DISPLAY_STATUS_CLOSED_SL
    if t1_hit_at not in (None, "") and str(t1_hit_at).lower() not in ("nan", "nat", "none"):
        return DISPLAY_STATUS_CLOSED_T1
    # [2026-12-01, SG request: recently closed = T1, T2, SL or the 2-day timeout] The time-based
    # exits of an ENTERED plan: the 2-session limit, or the contract's own expiry. ("Expired before
    # entry" is STALE_NO_ENTRY and stays Inactive.)
    if code in (CLOSE_REASON_TIMEOUT, CLOSE_REASON_EXPIRY) or (
            not code and ("max holding" in text or text.strip() == "expired")):
        return DISPLAY_STATUS_CLOSED_TIMEOUT
    return DISPLAY_STATUS_INACTIVE


def _sval(status) -> str:
    if isinstance(status, DoreOptionsPlanStatus):
        return status.value
    return str(status or "")



def _blast_at_mint(row) -> dict:
    """[2026-10-26, SG request] Gamma-blast read (utils/dore_gamma_blast.py),
    frozen onto the plan at mint so Active Plans and closed-trade analysis
    can show/slice it after the technical snapshot has moved on. `row` is
    this cycle's OptionTradePlan.to_dict(). OBSERVATION ONLY -- nothing
    downstream gates on it. Never raises; absent/odd input -> blanks."""
    out = {"gamma_blast_level_at_mint": "", "gamma_blast_score_at_mint": None,
           "gamma_blast_risk_at_mint": ""}
    try:
        gb = row.get("gamma_blast") if hasattr(row, "get") else None
        if isinstance(gb, dict):
            if gb.get("level") in ("NONE", "WATCH", "BLAST"):
                out["gamma_blast_level_at_mint"] = gb["level"]
            sc = gb.get("score")
            if isinstance(sc, (int, float)) and not isinstance(sc, bool) and sc == sc:
                out["gamma_blast_score_at_mint"] = round(float(sc), 1)
            out["gamma_blast_risk_at_mint"] = ",".join(str(x) for x in (gb.get("risk_flags") or []))
    except Exception:
        pass
    return out


def _greeks_at_mint(row) -> dict:
    """[2026-10-28, SG request] Expected stock move + the primary strike's
    Greeks read, frozen onto the plan at mint so Active Plans can show them
    after the live snapshot has moved on. `row` is this cycle's
    OptionTradePlan.to_dict(). OBSERVATION ONLY -- nothing gates on it.
    Never raises; absent/odd input -> blanks (None / "").

    Theta is deliberately stored as None when the chain contradicted the
    configured theta basis (theta_verified is False): a mis-scaled theta
    must not be persisted as if it were a fact. fav_pct is already BS-derived
    or None in that case (see evaluate_candidate_greeks)."""
    out = {"expected_move_at_mint": None, "expected_move_pct_at_mint": None,
           "greeks_theta_at_mint": None, "greeks_gamma_at_mint": None,
           "greeks_fav_pct_at_mint": None, "greeks_method_at_mint": "",
           "greeks_reliable_at_mint": None, "greeks_theta_verified_at_mint": None,
           "expected_price_at_mint": None}

    def _num(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else None

    try:
        if not hasattr(row, "get"):
            return out
        em, px = _num(row.get("expected_move")), _num(row.get("current_price"))
        if em is not None:
            out["expected_move_at_mint"] = round(abs(em), 2)
            if px:
                out["expected_move_pct_at_mint"] = round(abs(em) / px * 100.0, 3)
                # The definite stock price the expected move points to, in the
                # plan's direction: spot + move for a CE, spot - move for a PE.
                # Stored (not re-derived from the rounded pct) so the level is exact.
                _dir = str(row.get("direction") or "").upper()
                if _dir in ("CE", "PE"):
                    out["expected_price_at_mint"] = round(px + abs(em) if _dir == "CE" else px - abs(em), 2)
        g = row.get("greeks")
        if isinstance(g, dict) and g.get("ok"):
            tv = g.get("theta_verified")
            out["greeks_theta_verified_at_mint"] = tv if isinstance(tv, bool) else None
            out["greeks_theta_at_mint"] = None if tv is False else _num(g.get("theta"))
            out["greeks_gamma_at_mint"] = _num(g.get("gamma"))
            out["greeks_fav_pct_at_mint"] = _num(g.get("fav_pct"))
            out["greeks_method_at_mint"] = str(g.get("method") or "")
            rel = g.get("reliable")
            out["greeks_reliable_at_mint"] = rel if isinstance(rel, bool) else None
    except Exception:
        pass
    return out


_LIVE_GREEK_KEYS = ("delta", "gamma", "theta", "vega", "iv")


def _read_live_greeks(row, direction: str, premium) -> Optional[dict]:
    """[2026-12-14] The contract's Greeks as the live refresh just read them off the (<=60s cached)
    option chain -- row["live_greeks"], set by utils.dore_live_state. None when absent or empty.
    Otherwise validated with GreeksQuote.validate() (live-only; mint-time check() is unchanged):
    NaN / +-inf / non-numeric values, a wrong delta sign, negative gamma or vega, theta above premium,
    non-positive IV and missing Delta/Gamma/Theta/Vega are ERRORS and the read is not stored; suspicious
    values (near-zero delta, large theta, IV missing or outside the plausible range) are WARNINGS and are
    stored. "check" is the first error code ("" when clean), as before; "errors" / "warnings" carry the
    full lists. An out-of-range IV is dropped (None), exactly as from_chain_row does at mint. Raw feed
    units: nothing is rescaled here."""
    try:
        g = row.get("live_greeks") if hasattr(row, "get") else None
        from utils.dore_options_engine import validate_raw_greeks
        v = validate_raw_greeks(g, direction, _positive_float(premium))
        if v is None:
            return None
        q = v["quote"]
        return {"check": (v["errors"][0] if v["errors"] else ""), "errors": list(v["errors"]),
                "warnings": list(v["warnings"]), "delta": q.delta, "gamma": q.gamma, "theta": q.theta,
                "vega": q.vega, "iv": q.iv}
    except Exception:
        return None


def _apply_live_greeks(locked: "DoreOptionsPlan", row, current_premium, just_activated: bool) -> None:
    """Refresh live_* Greeks on an ACTIVE plan every cycle, and freeze the *_at_entry set the
    first time a clean read is available -- at the ACTIVE transition itself when the chain
    carried Greeks that tick (the normal case: the same cached chain that resolved the
    contract). If that tick had none, the first later clean read fills it instead and
    greeks_entry_at records when, so a late capture is distinguishable from
    entry_triggered_at. Observation only: nothing gates on these. Never raises."""
    try:
        g = _read_live_greeks(row, locked.direction, current_premium)
        if g is None:
            if just_activated:
                locked.greeks_entry_check = "no_live_greeks"
            return
        now = _now_iso()
        if not g["check"]:
            locked.live_delta, locked.live_gamma = g["delta"], g["gamma"]
            locked.live_theta, locked.live_vega, locked.live_iv = g["theta"], g["vega"], g["iv"]
            locked.live_greeks_at = now
        if locked.delta_at_entry is None and (just_activated or not locked.greeks_entry_at):
            if not g["check"]:
                locked.delta_at_entry, locked.gamma_at_entry = g["delta"], g["gamma"]
                locked.theta_at_entry, locked.vega_at_entry, locked.iv_at_entry = g["theta"], g["vega"], g["iv"]
                locked.greeks_entry_at = now
                locked.greeks_entry_check = ""
            elif just_activated:
                locked.greeks_entry_check = g["check"]
    except Exception:
        logger.exception("[dore_options_persistence] live Greeks capture failed (non-fatal)")


def _zone_pcr_from_row(row) -> Optional[float]:
    """Strike-level PCR (strike_oi_context()["zone_pcr"]) from the plan row, or None. Never raises."""
    try:
        so = row.get("strike_oi") if hasattr(row, "get") else None
        v = so.get("zone_pcr") if isinstance(so, dict) else None
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v >= 0 else None
    except Exception:
        return None


def _gate_inputs_at_mint(row) -> dict:
    """[2026-12-14, SG request] The Greeks gate's own inputs (be_sigma, t1_sigma_req) plus
    delta / vega / iv, frozen on the plan at mint so a closed trade can be matched to them
    without dore_technical_plans_snapshots, which keeps only its latest 500 rows (under 7
    sessions). Separate from _greeks_at_mint() because it has its own migration group
    (DORE_OPTIONS_PLANS_LIVE_GREEKS_MIGRATION_SQL). be_sigma / t1_sigma_req are already None
    when the theta basis was contradicted (see _THETA_SCALED_KEYS). OBSERVATION ONLY.
    Never raises; absent/odd input -> all None."""
    out = {"greeks_delta_at_mint": None, "greeks_vega_at_mint": None, "greeks_iv_at_mint": None,
           "greeks_be_sigma_at_mint": None, "greeks_t1_sigma_req_at_mint": None}
    try:
        g = row.get("greeks") if hasattr(row, "get") else None
        if isinstance(g, dict) and g.get("ok"):
            for col, key in (("greeks_delta_at_mint", "delta"), ("greeks_vega_at_mint", "vega"),
                             ("greeks_iv_at_mint", "iv"), ("greeks_be_sigma_at_mint", "be_sigma"),
                             ("greeks_t1_sigma_req_at_mint", "t1_sigma_req")):
                v = g.get(key)
                # abs < 1e5: the columns are numeric(8,x); one larger value would fail the
                # whole plan upsert ("numeric field overflow" names no column to drop).
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) < 1e5:
                    out[col] = float(v)
    except Exception:
        pass
    return out


@dataclass
class DoreOptionsPlan:
    """One frozen (symbol, direction, strike, expiry) entry — premium-
    denominated, not spot. `plan_id` is a deterministic hash so re-minting
    the SAME contract on the SAME calendar day is idempotent (upsert, not
    duplicate insert)."""

    plan_id:            str   = ""
    symbol:              str   = ""
    direction:           str   = ""    # "CE" | "PE"
    strike:              float = 0.0
    expiry:              str   = ""    # "YYYY-MM-DD" — OptionTradePlan.expiry

    created_date:        str   = ""    # date this entry was locked (== today when minted)
    created_at:          str   = ""    # UTC ISO timestamp

    # [2026-08-12] Now nullable/Optional — None until the entry actually
    # triggers (Level 2). Under the old single-step model this froze at
    # mint time and was never None; now it stays None through TRACKED /
    # WAITING_FOR_ENTRY / ENTRY_READY / IN_ENTRY_ZONE and is only ever
    # set once, at the moment status transitions to ACTIVE.
    entry_locked:        Optional[float] = None   # primary.premium at the moment ENTRY actually triggered
    # [2026-08-12] Before ACTIVE, these track the plan's CURRENT
    # (dynamic) SL/T1/T2 from each cycle's fresh technical read — not
    # yet frozen. The instant the plan goes ACTIVE, whatever these
    # hold at that tick is frozen and never touched again. This is the
    # same field/column as before; only when it stops being dynamic
    # has changed.
    sl_locked:           Optional[float] = None
    target1_locked:      Optional[float] = None
    target2_locked:      Optional[float] = None
    confidence_at_entry: float = 0.0   # confidence_score as of the most recent track/entry update (audit trail)
    # [2026-08-12] UTC ISO timestamp of the ACTUAL entry trigger (premium
    # entered the entry zone with valid execution conditions) — distinct
    # from created_at, which is when the plan was first TRACKED. Empty
    # until the plan goes ACTIVE.
    entry_triggered_at:  str   = ""

    # [2026-08-11, SG request — DORE_LIVE_SCANNER_AUDIT follow-up]
    # The underlying's spot price at the SAME instant entry_locked was
    # frozen — OptionTradePlan.current_price on the mint-cycle row.
    # Frozen exactly like entry_locked/sl_locked/etc. above (never
    # touched again). Existed nowhere on this plan before: utils.
    # outcome_tracking.update_forward_outcome() was being called with
    # entry_underlying hardcoded to None for every DORE plan (see
    # utils/dore_live_state.py), which meant underlying_return_pct —
    # and therefore "underlying direction after 15m/30m" and
    # underlying MFE/MAE — silently recorded as null in every
    # outcome_checkpoints row ever written for DORE, even though the
    # column and the checkpoint plumbing already existed. This field
    # is what lets that call finally pass a real value.
    entry_underlying:    Optional[float] = None

    # 2026-08-01: refreshed every cycle this contract is reproduced by
    # the live scan (never on cycles it isn't) — lets the Active Plans
    # tab show a "last known" premium even between live sightings,
    # without re-fetching the option chain itself. entry_locked/sl/t1/t2
    # above are never touched by this — those stay frozen at mint time.
    # NOTE: drift/P&L is intentionally NOT stored alongside this — it's
    # derived from last_premium vs entry_locked at read time (see
    # _drift_pct()), since storing it too would just be redundant state.
    last_premium:        Optional[float] = None
    last_seen_at:         str   = ""

    # [MFE/MAE tracking] Maximum Favorable/Adverse Excursion — the best
    # and worst premium this contract has actually traded at since entry
    # triggered (i.e. since entry_locked was frozen), independent of
    # where it currently sits. Long-premium-position math throughout
    # this module treats a HIGHER premium as favorable for both CE and
    # PE (you're long the option either way) — same convention
    # last_drift_pct/_fmt_pnl already use — so mfe_premium is a running
    # MAX and mae_premium a running MIN of every current_premium
    # observed while is_active(). Both start unset (None) until the
    # first ACTIVE cycle, then are seeded from entry_locked and updated
    # from there — see _update_mfe_mae(). Like last_premium, these are
    # a "last known extreme" (only updated on cycles this contract is
    # actually reproduced), never fabricated. Frozen the instant the
    # plan CLOSES (updated one final time on the closing tick's premium,
    # then never touched again) — a historical fact about the trade's
    # life, matching t1_hit_at's sticky pattern.
    mfe_premium:         Optional[float] = None
    mfe_at:               str   = ""
    mae_premium:         Optional[float] = None
    mae_at:               str   = ""

    status:              str   = DoreOptionsPlanStatus.TRACKED
    closed_at:           str   = ""
    closed_reason:       str   = ""
    # [2026-08-12] Short queryable code alongside closed_reason's free
    # text — see the CLOSE_REASON_* constants above.
    closed_reason_code:  str   = ""

    # [2026-08-05, SG request: "new plan on the same symbol only after
    # hitting T1"] Timestamp the first time this contract's live premium
    # reached target1_locked — empty until then, set once and never
    # cleared (a historical fact about this plan's life, not a live
    # state). Read by _blocking_open_plan() below to decide
    # whether a fresh contract on the SAME underlying is allowed to mint
    # while this one is still open. Naming matches setup_plans'
    # t1_hit_at column (utils/setup_persistence.py) for consistency.
    t1_hit_at:            str   = ""

    # [2026-08-08, SG request] "PB" (Pre-Breakout squeeze-release
    # exemption) or "LS" (ordinary Live Scanner ranking) — captured
    # once, at mint time, from the OptionTradePlan.source that produced
    # this entry (utils.dore_options_engine.OptionTradePlan.source).
    # Frozen like entry_locked/sl_locked/etc. above — a plan doesn't
    # change which scanner originally surfaced it just because a later
    # cycle's technical read differs.
    source:              str   = ""

    # [2026-08-20, DORE flow review] Frozen execution/thesis evidence.
    # These fields make the 24-SL forensic audit queryable from the plan
    # itself: DTE bucket, EMA state used for activation, and why the plan
    # did/didn't activate. They are observational except for the two guards
    # explicitly consumed by the lifecycle code below.
    dte_bucket:                 str = ""
    activation_ema9:            Optional[float] = None
    activation_ema21:           Optional[float] = None
    activation_momentum_score:  Optional[float] = None
    activation_trigger_type:    str = ""
    activation_reason:          str = ""
    activation_blocked_reason:  str = ""
    thesis_invalidation_level:  Optional[float] = None
    thesis_exit_enabled:        bool = True

    # [Phase 3, masterscanner_scoring_redesign_FINAL.md §2/§4 —
    # "DORE CV4/SMC persistence"] CV4EvidenceResult (utils.dore_engine.
    # stage2_5_cv4_evidence()) captured ONCE at mint time, same frozen-
    # snapshot pattern as `source` above — a plan's SMC/CV4 read at the
    # moment it was surfaced is a historical fact about that plan, not a
    # live value that should silently drift as later scan cycles produce
    # different SMC evidence for the same underlying. NON-GATING: nothing
    # reads these fields to decide entry/exit/status — they exist purely
    # for Phase 5's outcome attribution (bucket A-E classification on
    # closed plans) and Phase 4's CV1-vs-CV4 comparison view. All
    # Optional/blank-default so existing rows and existing callers that
    # don't pass them are unaffected (additive-only).
    cv4_leadership_at_mint:      Optional[int]   = None
    cv4_conviction_at_mint:      Optional[int]   = None
    cv4_entry_quality_at_mint:   Optional[int]   = None
    cv4_composite_at_mint:       Optional[float] = None
    cv4_signal_class_at_mint:    str = ""    # ELITE | EXECUTE | WATCH | SKIP
    cv4_smc_evidence_tier_at_mint: Optional[int] = None
    cv4_smc_state_at_mint:       str = ""    # e.g. BULLISH_CONTINUATION, LIQUIDITY_SWEEP, ...
    cv4_smc_fvg_retest_at_mint:  str = ""    # none | in_zone | through_unfilled | through_filled

    # [Structural SMC trade geometry, 2026-08-16, DORE §6/§8/§9] Full
    # underlying-scale structural trade geometry, captured ONCE at mint
    # time from OptionTradePlan.structural_* (utils.dore_options_engine)
    # — same frozen-snapshot pattern as the cv4_*_at_mint fields above
    # and source/entry_locked/sl_locked/etc.: DORE §8's explicit "freeze
    # the structural levels used for the decision... do not recompute a
    # different OB/FVG/liquidity structure during monitoring" requirement.
    # All None on any plan whose OptionTradePlan.structural_available was
    # False at mint time (no OB, no target found, or bad geometry) — this
    # module never re-derives them, and never fabricates a value here
    # that compute_dore_trade_plan() itself didn't produce.
    #
    # structural_invalidation_level is the one field of this group that
    # is ALSO load-bearing after mint — see enrich_trade_plans_with_
    # persistence()'s live-monitoring loop, which closes an ACTIVE plan
    # with CLOSE_REASON_STRUCTURAL_INVALIDATION the first cycle the live
    # underlying price crosses it. The rest (entry_reference/target/
    # risk/reward/RR) are audit/display fields only — nothing in this
    # module's control flow reads them to gate anything.
    structural_entry_reference:    Optional[float] = None
    structural_invalidation_level: Optional[float] = None
    structural_target_price:       Optional[float] = None
    structural_target_type:        str = ""    # LIQUIDITY | FVG | TECHNICAL_FALLBACK
    structural_risk:               Optional[float] = None
    structural_reward:             Optional[float] = None
    structural_risk_reward:        Optional[float] = None

    # [IV + direction-source diagnostics, frozen at mint, 2026-09-10]
    # OptionTradePlan.iv_skew/iv_rank/iv_percentile/direction_source/
    # futures_confirmation_used/futures_directional_agreement captured
    # ONCE at mint time — same frozen-snapshot pattern as the cv4_*_at_
    # mint fields above: what DORE actually saw when it minted this
    # plan is a historical fact about the plan, not a live value that
    # should drift as later scan cycles re-run Stage 3.5/direction
    # selection for the same underlying. NON-GATING: nothing reads
    # these fields to decide entry/exit/status — they exist purely for
    # post-mortem/live-state display and outcome attribution. All
    # Optional/blank-default so existing rows and existing callers that
    # don't pass them are unaffected (additive-only). iv_rank_at_mint/
    # iv_percentile_at_mint are None whenever the symbol hadn't cleared
    # iv_history_store._MIN_HISTORY_DAYS yet — that's the same "no
    # value yet" case as everywhere else these two fields appear, not
    # a persistence bug.
    iv_skew_at_mint:                    Optional[float] = None
    iv_skew_caution_at_mint:            str = ""
    iv_rank_at_mint:                    Optional[float] = None
    iv_percentile_at_mint:              Optional[float] = None
    # [2026-10-26, SG request] Gamma-blast read frozen at mint -- level
    # (NONE|WATCH|BLAST, "" when the detector didn't run or the plan was
    # minted before this migration), score, and risk flags
    # (e.g. "total_loss_if_stalls"). Additive-only, observation-only, same
    # contract as the iv_*_at_mint block above.
    gamma_blast_level_at_mint:          str = ""
    gamma_blast_score_at_mint:          Optional[float] = None
    gamma_blast_risk_at_mint:           str = ""
    direction_source_at_mint:           str = ""    # SMC-Futures | SMC-Spot | Futures-EMA | Spot-EMA
    # [Review fix, 2026-09-15] structural_data_source_at_mint was the
    # one field this block's own docstring named (line ~540, "...
    # direction_source/...") but never actually carried into the mint
    # mapping below or to_dict() — sat right next to direction_source
    # on OptionTradePlan itself, just missed when this block was built.
    # Same frozen-at-mint, non-gating, additive-only contract as
    # everything else here.
    structural_data_source_at_mint:     str = ""    # "Futures" | "Spot" | ""
    futures_confirmation_used_at_mint:  bool = False
    futures_directional_agreement_at_mint: Optional[bool] = None
    # [SG request] Raw same-day ATM leg IVs behind iv_skew_at_mint —
    # same frozen-at-mint, non-gating, additive-only pattern as the
    # rest of this block.
    ce_iv_at_mint:                      Optional[float] = None
    pe_iv_at_mint:                      Optional[float] = None
    # [2026-09-15] Frozen copy of OptionTradePlan.expected_move_source —
    # "ATR" or "IV" — same rationale as the rest of this block: lets
    # closed trades be backtested by which expected_move source actually
    # drove their POP/targets at mint time.
    expected_move_source_at_mint:      str = "ATR"
    # [2026-09-16, SG request] Frozen copy of whichever line in
    # OptionTradePlan.reasons (Stage 7's validate_oi_liquidity — see
    # the PCR conflict-vs-neutral fix on that function) contains the
    # word "CONFLICTS" -- i.e. a PCR that actively clears the OPPOSITE
    # direction's own threshold, not a merely ambiguous one. Empty
    # string when there was no conflict (or PCR was unavailable this
    # cycle). reasons itself isn't persisted (it's a list, and most of
    # its lines are routine confirmations, not worth a column) — this
    # captures only the one line worth surfacing to a trader looking
    # at a closed/active plan later. Same frozen-at-mint, non-gating,
    # additive-only contract as the rest of this block.
    pcr_conflict_note_at_mint:          str = ""
    # [DORE table columns, options-buying UI request] Frozen numeric PCR
    # itself (OptionTradePlan.pcr, i.e. chain.pcr at mint) — same mint-
    # time-frozen, additive-only contract as everything else in this
    # block. pcr_conflict_note_at_mint above is the derived "did it
    # conflict" text; this is the raw ratio the "Strike PCR" table
    # column reads.
    pcr_at_mint:                        Optional[float] = None
    # [2026-12-14, SG request] STRIKE-level PCR frozen at mint: put OI / call OI summed over the
    # primary strike +/- strike_zone_halfwidth strikes (strike_oi_context()["zone_pcr"]). This is
    # what the table's "Strike PCR" column now shows. DISPLAY / MEASUREMENT ONLY -- it is not
    # scored (OTM calls sit in call-heavy OI, so the raw level is structurally low for every CE);
    # the scored PCR is still the chain-wide pcr_at_mint above. None for plans minted before this.
    zone_pcr_at_mint:                   Optional[float] = None
    # [2026-10-28, SG request] Frozen at mint, observation-only -- see
    # _greeks_at_mint(). expected_move_* is the underlying's 1-SD move
    # (rupees, and % of spot at mint); greeks_* is the primary strike's
    # read: theta (None when the theta basis was contradicted), gamma, and
    # fav_pct = premium change in the favourable-move scenario (+1 sigma
    # over the hold window, see greeks_scenario_* settings).
    expected_move_at_mint:              Optional[float] = None
    expected_move_pct_at_mint:          Optional[float] = None
    greeks_theta_at_mint:               Optional[float] = None
    greeks_gamma_at_mint:               Optional[float] = None
    greeks_fav_pct_at_mint:             Optional[float] = None
    greeks_method_at_mint:              str = ""
    greeks_reliable_at_mint:            Optional[bool] = None
    greeks_theta_verified_at_mint:      Optional[bool] = None
    # [2026-10-28 review] The stock price the expected move points to in the
    # plan's direction (spot +/- expected_move_at_mint), frozen at mint.
    expected_price_at_mint:             Optional[float] = None
    # [2026-11-20, SG request] SHADOW PATH of a plan that has NOT entered. ~65% of plans never
    # enter (95% of those "no longer reproduced by Stage 1"), and nothing recorded whether those
    # ideas would have won or lost, so "are we missing winners or dodging losers?" was
    # unanswerable. mint_* freeze the premium and the stop / T1 / T2 levels at mint; while the
    # plan is pre-entry, pre_entry_hi / pre_entry_lo are the highest / lowest live premium seen
    # (live quotes keep arriving even after Stage 1 stops reproducing the contract), and
    # shadow_*_at is the FIRST time the premium touched each level -- so the order is known.
    # Observation only: nothing reads these to decide anything. None / "" for plans minted
    # before this existed and for index plans with no live premium.
    mint_premium:                       Optional[float] = None
    mint_sl:                            Optional[float] = None
    mint_t1:                            Optional[float] = None
    mint_t2:                            Optional[float] = None
    pre_entry_hi:                       Optional[float] = None
    pre_entry_lo:                       Optional[float] = None
    shadow_sl_at:                       str = ""
    shadow_t1_at:                       str = ""
    shadow_t2_at:                       str = ""
    # [2026-12-14, SG request] Gate inputs + delta/vega/iv frozen at mint (see _greeks_at_mint).
    greeks_delta_at_mint:               Optional[float] = None
    greeks_vega_at_mint:                Optional[float] = None
    greeks_iv_at_mint:                  Optional[float] = None
    greeks_be_sigma_at_mint:            Optional[float] = None
    greeks_t1_sigma_req_at_mint:        Optional[float] = None
    # [2026-12-14, SG request] LIVE position Greeks, separate from the at-mint values above:
    # *_at_entry are frozen at the ACTIVE transition (the contract's own Greeks from the chain
    # the 60s refresh already loads); live_* are overwritten every cycle while ACTIVE and stop
    # changing at close. Raw feed units -- run scripts/verify_upstox_greeks_units.py before
    # turning any of these into a rupee figure. greeks_entry_check is "" for a clean capture,
    # else the reason it was withheld (a GreeksQuote.check code, or "no_live_greeks").
    delta_at_entry:                     Optional[float] = None
    gamma_at_entry:                     Optional[float] = None
    theta_at_entry:                     Optional[float] = None
    vega_at_entry:                      Optional[float] = None
    iv_at_entry:                        Optional[float] = None
    greeks_entry_at:                    str = ""
    greeks_entry_check:                 str = ""
    live_delta:                         Optional[float] = None
    live_gamma:                         Optional[float] = None
    live_theta:                         Optional[float] = None
    live_vega:                          Optional[float] = None
    live_iv:                            Optional[float] = None
    live_greeks_at:                     str = ""

    @property
    def contract_key(self) -> str:
        return f"{self.symbol.upper()}|{self.direction}|{self.strike:.1f}|{self.expiry}"

    def is_open(self) -> bool:
        """True for ANY non-terminal state — TRACKED through ACTIVE
        (plus the legacy OPEN value). This is the "still being
        monitored, hasn't closed" check; use is_active() when you
        specifically need "entry has actually been triggered"."""
        return _sval(self.status) != DoreOptionsPlanStatus.CLOSED.value

    def is_active(self) -> bool:
        """True only once entry has actually triggered — ACTIVE, or
        the legacy OPEN value (which always meant exactly that under
        the old single-step model)."""
        s = _sval(self.status)
        return s == DoreOptionsPlanStatus.ACTIVE.value or s == DoreOptionsPlanStatus.OPEN.value

    def is_pre_active(self) -> bool:
        """True for a persisted-but-not-yet-entered Level 1 candidate
        (TRACKED / WAITING_FOR_ENTRY / ENTRY_READY / IN_ENTRY_ZONE)."""
        return _sval(self.status) in _PRE_ACTIVE_STATUSES

    def is_t1_hit(self) -> bool:
        return bool(self.t1_hit_at)

    def to_db_dict(self) -> dict:
        return {
            "plan_id":            self.plan_id,
            "symbol":              self.symbol,
            "direction":           self.direction,
            "strike":              self.strike,
            "expiry":              self.expiry or None,
            "created_date":        self.created_date,
            "created_at":          self.created_at,
            "entry_locked":        self.entry_locked,
            "sl_locked":           self.sl_locked,
            "target1_locked":      self.target1_locked,
            "target2_locked":      self.target2_locked,
            "confidence_at_entry": self.confidence_at_entry,
            "entry_underlying":    self.entry_underlying,
            "last_premium":        self.last_premium,
            "last_seen_at":        self.last_seen_at or None,
            # [MFE/MAE tracking] Additive-only, nullable — see the
            # dataclass field comments above. mfe_at/mae_at are "" (not
            # None) to match every other *_at text/timestamp column's
            # existing empty-default convention in this same dict
            # (entry_triggered_at, t1_hit_at) rather than introducing a
            # new nullability style just for these two.
            "mfe_premium":         self.mfe_premium,
            "mfe_at":              self.mfe_at or None,
            "mae_premium":         self.mae_premium,
            "mae_at":              self.mae_at or None,
            "status":              _sval(self.status),
            "closed_at":           self.closed_at or None,
            "closed_reason":       self.closed_reason,
            "closed_reason_code":  self.closed_reason_code or "",
            "entry_triggered_at":  self.entry_triggered_at or None,
            "t1_hit_at":           self.t1_hit_at or None,
            # NOT NULL DEFAULT '' in the DB (unlike closed_at/expiry
            # etc. above, which are nullable) — must send "" for an
            # unset source, never None, or upsert_dore_options_plans_
            # batch's NOT NULL constraint rejects the row. Plans minted
            # before the 2026-08-08 Source migration have source=""
            # (the dataclass default), so this hits on every refresh of
            # any pre-existing open plan until they're closed out.
            "source":              self.source or "",
            "dte_bucket":          self.dte_bucket or "",
            "activation_ema9":    self.activation_ema9,
            "activation_ema21":   self.activation_ema21,
            "activation_momentum_score": self.activation_momentum_score,
            "activation_trigger_type": self.activation_trigger_type or "",
            "activation_reason":  self.activation_reason or "",
            "activation_blocked_reason": self.activation_blocked_reason or "",
            "thesis_invalidation_level": self.thesis_invalidation_level,
            "thesis_exit_enabled": bool(self.thesis_exit_enabled),
            # Phase 3 CV4/SMC mint-time snapshot (§2/§4) — non-gating,
            # additive-only. See dataclass field comments above.
            "cv4_leadership_at_mint":       self.cv4_leadership_at_mint,
            "cv4_conviction_at_mint":       self.cv4_conviction_at_mint,
            "cv4_entry_quality_at_mint":    self.cv4_entry_quality_at_mint,
            "cv4_composite_at_mint":        self.cv4_composite_at_mint,
            "cv4_signal_class_at_mint":     self.cv4_signal_class_at_mint or "",
            "cv4_smc_evidence_tier_at_mint":self.cv4_smc_evidence_tier_at_mint,
            "cv4_smc_state_at_mint":        self.cv4_smc_state_at_mint or "",
            "cv4_smc_fvg_retest_at_mint":   self.cv4_smc_fvg_retest_at_mint or "",
            # Structural SMC trade geometry (DORE §6/§8/§9) — see the
            # dataclass field comments above. All Optional/blank-default,
            # additive-only, same as the cv4_*_at_mint block above.
            "structural_entry_reference":    self.structural_entry_reference,
            "structural_invalidation_level": self.structural_invalidation_level,
            "structural_target_price":       self.structural_target_price,
            "structural_target_type":        self.structural_target_type or "",
            "structural_risk":               self.structural_risk,
            "structural_reward":             self.structural_reward,
            "structural_risk_reward":        self.structural_risk_reward,
            # IV + direction-source diagnostics, frozen at mint — see
            # dataclass field comments above. All Optional/blank-default,
            # additive-only, same as the cv4_*_at_mint block above.
            "iv_skew_at_mint":               self.iv_skew_at_mint,
            "iv_skew_caution_at_mint":       self.iv_skew_caution_at_mint or "",
            "iv_rank_at_mint":               self.iv_rank_at_mint,
            "iv_percentile_at_mint":         self.iv_percentile_at_mint,
            "gamma_blast_level_at_mint":     self.gamma_blast_level_at_mint or "",
            "gamma_blast_score_at_mint":     self.gamma_blast_score_at_mint,
            "gamma_blast_risk_at_mint":      self.gamma_blast_risk_at_mint or "",
            "direction_source_at_mint":      self.direction_source_at_mint or "",
            "structural_data_source_at_mint": self.structural_data_source_at_mint or "",
            "futures_confirmation_used_at_mint":    bool(self.futures_confirmation_used_at_mint),
            "futures_directional_agreement_at_mint": self.futures_directional_agreement_at_mint,
            "ce_iv_at_mint":                 self.ce_iv_at_mint,
            "pe_iv_at_mint":                 self.pe_iv_at_mint,
            "expected_move_source_at_mint":  self.expected_move_source_at_mint or "ATR",
            "pcr_conflict_note_at_mint":     self.pcr_conflict_note_at_mint or "",
            "pcr_at_mint":                   self.pcr_at_mint,
            "zone_pcr_at_mint":              self.zone_pcr_at_mint,
            "expected_move_at_mint":         self.expected_move_at_mint,
            "expected_move_pct_at_mint":     self.expected_move_pct_at_mint,
            "greeks_theta_at_mint":          self.greeks_theta_at_mint,
            "greeks_gamma_at_mint":          self.greeks_gamma_at_mint,
            "greeks_fav_pct_at_mint":        self.greeks_fav_pct_at_mint,
            "greeks_method_at_mint":         self.greeks_method_at_mint or "",
            "greeks_reliable_at_mint":       self.greeks_reliable_at_mint,
            "greeks_theta_verified_at_mint": self.greeks_theta_verified_at_mint,
            "expected_price_at_mint":        self.expected_price_at_mint,
            "mint_premium":                  self.mint_premium,
            "mint_sl":                       self.mint_sl,
            "mint_t1":                       self.mint_t1,
            "mint_t2":                       self.mint_t2,
            "pre_entry_hi":                  self.pre_entry_hi,
            "pre_entry_lo":                  self.pre_entry_lo,
            "shadow_sl_at":                  self.shadow_sl_at or "",
            "shadow_t1_at":                  self.shadow_t1_at or "",
            "shadow_t2_at":                  self.shadow_t2_at or "",
            "greeks_delta_at_mint":          self.greeks_delta_at_mint,
            "greeks_vega_at_mint":           self.greeks_vega_at_mint,
            "greeks_iv_at_mint":             self.greeks_iv_at_mint,
            "greeks_be_sigma_at_mint":       self.greeks_be_sigma_at_mint,
            "greeks_t1_sigma_req_at_mint":   self.greeks_t1_sigma_req_at_mint,
            "delta_at_entry":                self.delta_at_entry,
            "gamma_at_entry":                self.gamma_at_entry,
            "theta_at_entry":                self.theta_at_entry,
            "vega_at_entry":                 self.vega_at_entry,
            "iv_at_entry":                   self.iv_at_entry,
            "greeks_entry_at":               self.greeks_entry_at or None,
            "greeks_entry_check":            self.greeks_entry_check or "",
            "live_delta":                    self.live_delta,
            "live_gamma":                    self.live_gamma,
            "live_theta":                    self.live_theta,
            "live_vega":                     self.live_vega,
            "live_iv":                       self.live_iv,
            "live_greeks_at":                self.live_greeks_at or None,
        }


def _make_plan_id(symbol: str, direction: str, strike: float, expiry: str, created_date: str) -> str:
    raw = f"{symbol.upper().strip()}|{direction}|{strike:.1f}|{expiry}|{created_date}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_ist_display(iso_ts: str) -> str:
    """Convert a stored UTC ISO timestamp (created_at / last_seen_at — both
    from _now_iso()) to 'YYYY-MM-DD HH:MM' IST for display. Mirrors
    utils.fo_setup_persistence._to_ist_display's logic/rationale exactly
    (see that docstring) — duplicated rather than imported to keep this
    module's stated architectural independence from the DORE 2.0 pipeline.
    Falls back to the raw string if parsing fails; "" in, "" out."""
    if not iso_ts:
        return ""
    try:
        import pytz
        dt = datetime.fromisoformat(iso_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(pytz.timezone("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(iso_ts)


def _today_str() -> str:
    # IST, matching the rest of the DORE Options pipeline's day boundary
    # (utils.dore_options_scan._days_to_expiry uses the same UTC+5:30
    # convention).
    from datetime import timedelta
    return (datetime.utcnow() + timedelta(hours=5, minutes=30)).date().isoformat()


def _compute_days_active(created_date: str) -> int:
    """Calendar days since created_date, measured against the IST date (the
    clock created_date itself is stamped with), not the server's local date --
    the two differ for ~5.5 h around IST midnight on a UTC host."""
    try:
        d0 = date.fromisoformat(str(created_date)[:10])
        return (date.fromisoformat(_today_str()) - d0).days
    except Exception:
        return 0


def _is_expired(expiry: str, today: str) -> bool:
    if not expiry:
        return False
    try:
        return date.fromisoformat(str(expiry)[:10]) < date.fromisoformat(today)
    except Exception:
        return False


def _is_stale_by_age(created_date: str, today: str, max_days: int = MAX_DORE_OPTIONS_PLAN_AGE_DAYS) -> bool:
    """True once a locked plan has been open >= max_days TRADING SESSIONS,
    regardless of expiry or whether it ever triggered — see
    MAX_DORE_OPTIONS_PLAN_AGE_DAYS' docstring."""
    try:
        d0 = date.fromisoformat(str(created_date)[:10])
        from utils.nse_calendar import trading_days_between
        return trading_days_between(d0, date.fromisoformat(today)) >= max_days
    except Exception:
        return False


def _lifecycle_age_start(plan: "DoreOptionsPlan") -> tuple[str, str]:
    """[Timeout fix, 2026-08-12] Returns (age_date, age_at) — the clock a
    plan's staleness/age should be measured from.

    ACTIVE trades are timed from entry_triggered_at (the moment the trade
    actually triggered), NEVER from created_at/created_date (when the
    candidate merely started being TRACKED) — otherwise a candidate that
    sat pre-active for N days before finally triggering would age out
    (or report a misleading "Nd old") the instant it went ACTIVE, purely
    because the TRACKED clock had already been running. Pre-active states
    (TRACKED / WAITING_FOR_ENTRY / ENTRY_READY / IN_ENTRY_ZONE) have no
    entry event yet, so they keep using created_at/created_date exactly as
    before.

    Falls back to created_at/created_date if entry_triggered_at is
    unexpectedly empty on an ACTIVE plan (e.g. a legacy OPEN row minted
    under the old single-step model, which never set entry_triggered_at)
    rather than raising — matches this module's existing fail-soft style.
    """
    if plan.is_active() and plan.entry_triggered_at:
        return plan.entry_triggered_at[:10], plan.entry_triggered_at
    return plan.created_date, plan.created_at


def _drift_pct(current_premium: Optional[float], entry_locked: Optional[float]) -> Optional[float]:
    if not current_premium or not entry_locked:
        return None
    try:
        # [2026-08-12 bugfix] entry_locked is written once, at the ACTIVE
        # transition, from that cycle's in-memory current_premium (a
        # plain float off the live scan's JSON) — but every subsequent
        # read of this plan loads entry_locked back from Postgres as
        # decimal.Decimal (psycopg2), and it's never reassigned after
        # that (frozen by design). last_premium, meanwhile, keeps
        # getting refreshed from a fresh in-memory float each cycle. So
        # from the SECOND cycle onward this was Decimal-minus-float,
        # which raises TypeError — silently caught below — meaning
        # last_drift_pct was None for every ACTIVE plan past its very
        # first tick. This is the same Post-Neon-migration Decimal/float
        # mismatch already worked around ad hoc in pages/scanner.py's
        # _fmt_pnl(); fixing it at the shared source here covers every
        # caller (Active Plans tab's P&L %, this dashboard card's Drift
        # column, etc.) instead of needing the cast repeated per call site.
        current_premium = float(current_premium)
        entry_locked = float(entry_locked)
        return round((current_premium - entry_locked) / entry_locked * 100, 2)
    except Exception:
        return None


def _mfe_mae_pct(extreme_premium: Optional[float], entry_locked: Optional[float]) -> Optional[float]:
    """Same numerator/denominator convention as _drift_pct — % move of
    the MFE/MAE premium off the frozen entry_locked. Kept as a separate
    derived helper (not stored) rather than persisting mfe_pct/mae_pct
    columns alongside mfe_premium/mae_premium, matching this module's
    existing "derive at read time" pattern for last_drift_pct."""
    return _drift_pct(extreme_premium, entry_locked)


def _update_mfe_mae(locked: "DoreOptionsPlan", current_premium: Optional[float]) -> None:
    """Updates locked.mfe_premium/mae_premium (running max/min) from
    this cycle's current_premium, in place. Call once per cycle for
    every ACTIVE plan, BEFORE any exit-check branch below (so the tick
    that actually triggers a close is still captured as this trade's
    final MFE/MAE candidate — same reasoning as last_premium being
    updated ahead of the close-event branches).

    Long-premium-position convention (see class docstring): a HIGHER
    premium is favorable for both CE and PE, so mfe_premium is a
    running MAX and mae_premium a running MIN. Seeded from entry_locked
    on the first ACTIVE tick (a trade's own entry is neither favorable
    nor adverse yet — it's the starting point both extremes are
    measured from), then only ever widened, never narrowed.

    No-op (leaves both fields untouched) when current_premium is None
    this cycle — same "don't blank out a perfectly good previous
    reading on a transient miss" rule last_premium already follows —
    or when entry_locked isn't set yet (shouldn't happen inside an
    is_active() branch, but fails soft rather than seeding from a
    missing entry).
    """
    if current_premium is None:
        return
    try:
        current_premium = float(current_premium)
        if locked.mfe_premium is None or locked.mae_premium is None:
            seed = float(locked.entry_locked) if locked.entry_locked is not None else current_premium
            if locked.mfe_premium is None:
                locked.mfe_premium = seed
            if locked.mae_premium is None:
                locked.mae_premium = seed
        if current_premium > float(locked.mfe_premium):
            locked.mfe_premium = current_premium
            locked.mfe_at = _now_iso()
        if current_premium < float(locked.mae_premium):
            locked.mae_premium = current_premium
            locked.mae_at = _now_iso()
    except Exception:
        logger.exception("[dore_options_persistence] _update_mfe_mae failed for %s — left untouched this cycle",
                          getattr(locked, "plan_id", "?"))


def _positive_float(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if (f == f and f > 0 and f != float("inf")) else None


def _mint_shadow_fields(p, row: dict, current_premium) -> dict:
    """mint_* kwargs for a freshly minted plan: the premium this cycle (live quote, else the plan's
    own primary premium) and the stop / targets of this cycle's technical plan."""
    return {
        "mint_premium": _positive_float(current_premium) or _positive_float((row or {}).get("premium")),
        "mint_sl": _positive_float(getattr(p, "stop_loss", None)),
        "mint_t1": _positive_float(getattr(p, "target1", None)),
        "mint_t2": _positive_float(getattr(p, "target2", None)),
    }


def _track_pre_entry_path(locked: "DoreOptionsPlan", current_premium: Optional[float]) -> None:
    """[2026-11-20] Shadow path for a plan that has not entered: running high / low of the live
    premium and the first time it touched the mint stop / T1 / T2. In place, no-op once the plan
    has entered (the real MFE/MAE take over), when there is no mint baseline (a plan minted before
    this instrumentation) or when this cycle has no usable premium. Never raises."""
    try:
        if locked.entry_locked or locked.is_active() or locked.mint_premium is None:
            return
        px = _positive_float(current_premium)
        if px is None:
            return
        if locked.pre_entry_hi is None or px > locked.pre_entry_hi:
            locked.pre_entry_hi = px
        if locked.pre_entry_lo is None or px < locked.pre_entry_lo:
            locked.pre_entry_lo = px
        now = _now_iso()
        if not locked.shadow_sl_at and locked.mint_sl is not None and px <= locked.mint_sl:
            locked.shadow_sl_at = now
        if not locked.shadow_t1_at and locked.mint_t1 is not None and px >= locked.mint_t1:
            locked.shadow_t1_at = now
        if not locked.shadow_t2_at and locked.mint_t2 is not None and px >= locked.mint_t2:
            locked.shadow_t2_at = now
    except Exception:
        logger.exception("[dore_options_persistence] _track_pre_entry_path failed for %s -- left untouched",
                         getattr(locked, "plan_id", "?"))


def _plan_status_label(days_active: int, created_date: str, just_minted: bool, created_at: str = "") -> str:
    """'Plan' column badge on the main DORE Options table — 2026-07-31:
    there is no WAITING state in this engine (unlike the legacy
    fo_setup_plans lifecycle) because a contract's entry is locked the
    instant it's first seen, so every row returned by
    enrich_trade_plans_with_persistence() is, by construction, ACTIVE
    the moment it exists. This just makes that state (and how long it's
    been true) visible on the table, which previously showed no
    lifecycle information at all.

    [2026-08-04] Now shows the full IST timestamp (via created_at, the
    UTC ISO stamp set by _now_iso() at lock time) rather than just the
    IST calendar date (created_date) — same "since" wording, more
    precision. Falls back to date-only if created_at wasn't passed
    (e.g. an older cached row) so this never breaks on missing data."""
    since = _to_ist_display(created_at) if created_at else created_date
    if just_minted:
        return f"🟢 Active (new · {since})"
    return f"🟢 Active ({days_active}d · since {since})"


def _lifecycle_label(status: str, days_active: int, since: str) -> str:
    """[2026-08-12] Active Plans / Live Scan table badge — makes TRACKED
    vs ENTERED visually obvious per the TARGET ARCHITECTURE's ACTIVE
    PLAN UI requirement ("TRACKED ≠ ENTERED")."""
    icons = {
        DoreOptionsPlanStatus.TRACKED.value:           "🔵 Tracked",
        DoreOptionsPlanStatus.WAITING_FOR_ENTRY.value:  "🟡 Waiting for entry",
        DoreOptionsPlanStatus.ENTRY_READY.value:        "🟠 Entry ready",
        DoreOptionsPlanStatus.IN_ENTRY_ZONE.value:      "🟠 In entry zone",
        DoreOptionsPlanStatus.ACTIVE.value:             "🟢 Active",
        DoreOptionsPlanStatus.OPEN.value:                "🟢 Active",
    }
    label = icons.get(status, status)
    return f"{label} ({days_active}d · since {since})"


def _blast_promotion(row, execution_ok: bool, is_fresh: bool, current_premium,
                     ez_hi, stop_loss=None) -> tuple:
    """[2026-11-12, SG request] (promote, note). True when an ENTRY-stage plan
    (valid structure AND freshly reaffirmed this cycle -- the same condition that
    classifies ENTRY_READY / IN_ENTRY_ZONE) has a Gamma-Blast score ABOVE
    blast_promotion_min_score. Uses THIS cycle's read (row["gamma_blast"]), not the
    frozen at-mint copy, and requires Blast's own `eligible` flag so its IV-rank /
    convexity / days / moneyness preconditions are never bypassed. Never raises."""
    try:
        if not getattr(DORE_OPTIONS_DEFAULTS, "enable_blast_promotion", False):
            return False, ""
        if not (execution_ok and is_fresh) or current_premium is None:
            return False, ""
        gb = row.get("gamma_blast") if hasattr(row, "get") else None
        if not isinstance(gb, dict) or not gb.get("eligible"):
            return False, ""
        sc = gb.get("score")
        if isinstance(sc, bool) or not isinstance(sc, (int, float)) or sc != sc:
            return False, ""
        floor = float(getattr(DORE_OPTIONS_DEFAULTS, "blast_promotion_min_score", 60.0))
        if not sc > floor:
            return False, ""
        if (getattr(DORE_OPTIONS_DEFAULTS, "blast_promotion_block_above_zone", True)
                and ez_hi is not None and current_premium > ez_hi):
            return False, ""
        # [2026-11-30] The stop must sit clear of the live premium. Without this a premium already
        # at / below its own stop was promoted and stopped out in the same cycle (0.0% "trade").
        sl = _positive_float(stop_loss)
        if sl is not None:
            px = _positive_float(current_premium)
            gap_floor = float(getattr(DORE_OPTIONS_DEFAULTS, "blast_promotion_min_stop_gap_pct", 10.0))
            if px is None or (px - sl) / px * 100.0 < gap_floor:
                return False, ""
        return True, f"Gamma blast promotion (score {sc:.0f} > {floor:g}, level {gb.get('level')})"
    except Exception:
        return False, ""


def _classify_pre_active(execution_ok: bool, is_fresh: bool,
                          current_premium: Optional[float], entry_zone) -> str:
    """[2026-08-12] Level-2 classification for a plan that hasn't
    triggered yet. Returns one of WAITING_FOR_ENTRY / ENTRY_READY /
    IN_ENTRY_ZONE (never TRACKED/ACTIVE/CLOSED — callers handle those
    separately). `is_fresh` = this cycle's live scan actually
    reproduced/reaffirmed this contract (not a carried-forward row) —
    distinguishes ENTRY_READY (freshly reaffirmed, still outside the
    zone) from WAITING_FOR_ENTRY (either invalid this cycle or only
    being monitored via a carried-forward row, not reaffirmed)."""
    if not execution_ok:
        return DoreOptionsPlanStatus.WAITING_FOR_ENTRY.value
    try:
        lo, hi = entry_zone
    except Exception:
        lo = hi = None
    if current_premium is not None and lo is not None and hi is not None and lo <= current_premium <= hi:
        return DoreOptionsPlanStatus.IN_ENTRY_ZONE.value
    return (DoreOptionsPlanStatus.ENTRY_READY.value if is_fresh
            else DoreOptionsPlanStatus.WAITING_FOR_ENTRY.value)


def _has_valid_plan_structure(row: dict) -> bool:
    """[2026-08-12, two-level lifecycle refactor] LEVEL 1 eligibility —
    "valid entry zone exists AND valid stop loss exists AND valid
    Target 1 / Target 2 exist". Unlike validate_single_plan() (which
    treats a None field as "not applicable yet" — the right behavior
    for a field like entry_locked that legitimately doesn't exist
    before entry), a missing/None stop_loss, target1, target2, or
    entry_zone bound here means the candidate genuinely isn't
    structurally sound, not merely "not triggered yet" — so None is
    treated as invalid, same as NaN/inf."""
    from utils.plan_validation import is_invalid_number
    for f in ("stop_loss", "target1", "target2"):
        v = row.get(f)
        if v is None or is_invalid_number(v):
            return False
    try:
        lo, hi = row.get("entry_zone") or (None, None)
    except Exception:
        return False
    if lo is None or hi is None or is_invalid_number(lo) or is_invalid_number(hi):
        return False
    return True


def _blocking_open_plan(symbol: str, direction: str, this_key: str,
                         existing_plans: dict) -> Optional[DoreOptionsPlan]:
    """[2026-08-05, SG request: "new plan on the same symbol only after
    hitting T1"; extended Sprint 1 — Duplicate Suppression] Returns the
    OPEN, not-yet-T1 plan (if any) that would block minting a new
    contract on this exact (symbol, direction) pair — i.e. the same
    underlying AND the same CE/PE side. A CE and a PE on the same
    symbol are opposite bets, not duplicates, so they no longer block
    each other (this used to be symbol-only).

    Only blocks MINTING a new contract — an already-open plan (the `if
    existing...` branch in enrich_trade_plans_with_persistence) never
    goes through this check, it just keeps refreshing. `this_key` is
    excluded so a plan doesn't block its own (re-)mint after being
    closed and reopened same-day.

    Returns the blocking DoreOptionsPlan itself (not just a bool) so
    the caller can compare its confidence_at_entry against the new
    candidate's confidence_score and decide whether the new one is
    "materially better" and should supersede it (see
    MATERIALLY_BETTER_MARGIN) rather than being unconditionally
    rejected."""
    sym = symbol.upper().strip()
    for key, plan in existing_plans.items():
        if key == this_key:
            continue
        if plan.symbol.upper().strip() != sym:
            continue
        if plan.direction != direction:
            continue
        # [2026-08-12] Only an ACTUALLY ENTERED (ACTIVE) plan ties up
        # real capital on this symbol/direction — a merely TRACKED /
        # WAITING_FOR_ENTRY / ENTRY_READY candidate is just being
        # monitored, so it no longer blocks a fresh mint the way an
        # entered trade does.
        # [2026-11-26, SG request] A new strike on the same stock may only become active once the
        # current one is CLOSED. The old "not yet T1" exception (2026-08-05: "new plan on the same
        # symbol only after hitting T1") is gone: an entered plan blocks for as long as it is open.
        if plan.is_active():
            return plan
    return None


def _active_sibling(symbol: str, direction: str, this_key: str,
                    open_plans: dict) -> Optional[DoreOptionsPlan]:
    """[2026-11-26, SG request: one strike per stock] Another ENTERED plan (any strike or expiry)
    on this (symbol, direction), or None. Used at ACTIVATION: while it is open, a second strike on
    the same stock stays pre-entry. CE and PE on one stock are opposite bets and do not block each
    other (same rule as _blocking_open_plan)."""
    sym = symbol.upper().strip()
    for key, plan in (open_plans or {}).items():
        if key == this_key or plan.symbol.upper().strip() != sym or plan.direction != direction:
            continue
        if plan.is_open() and plan.is_active():
            return plan
    return None


def _close_ineligible_pre_entry(open_plans: dict, updated_plans: list, settings=DORE_OPTIONS_DEFAULTS) -> int:
    """[2026-12-01, SG request: stocks only] End-of-cycle sweep: close every not-yet-entered INDEX plan
    while activation_stocks_only is on. Such a plan can never enter (activation_eligibility), is not
    shown anywhere, and -- because Stage 1 keeps reproducing an index every cycle -- would never age
    out. Closed as STALE_NO_ENTRY with NO final-outcome record (it never traded). Entered plans are
    never touched. Returns how many were closed."""
    if not getattr(settings, "activation_stocks_only", True):
        return 0
    closed = 0
    for key, plan in list((open_plans or {}).items()):
        if plan.is_open() and not plan.is_active() and is_index_symbol(str(plan.symbol or "")):
            plan.status = DoreOptionsPlanStatus.CLOSED
            plan.closed_at = _now_iso()
            plan.closed_reason = "Not eligible -- stocks only (index options are not activated)"
            plan.closed_reason_code = CLOSE_REASON_STALE_NO_ENTRY
            if all(u is not plan for u in updated_plans):
                updated_plans.append(plan)
            closed += 1
    return closed


def _one_strike_per_stock(open_plans: dict, updated_plans: list, reproduced_keys=frozenset()) -> int:
    """[2026-11-26, SG request: "multiple strikes on same stock need to be removed"] End-of-cycle
    pass over the open plans. Per (symbol, direction):
      * an ENTERED plan owns the stock -> every not-yet-entered strike is closed;
      * otherwise only ONE not-yet-entered strike is kept: the one the scan reproduced this cycle,
        else the most recently created -- the others are closed.
    Entered plans are never touched (several can already exist from before this rule; they run to
    their own exits and nothing new joins them). A closed plan is STALE_NO_ENTRY with a
    "Superseded" reason and NO final-outcome record: it never traded, so it must not count as a
    non-win (same as the stale / rolled / cleared closes). Returns how many were closed."""
    groups: dict = {}
    for key, plan in (open_plans or {}).items():
        if plan.is_open():
            groups.setdefault((plan.symbol.upper().strip(), plan.direction), []).append((key, plan))
    closed = 0
    for (sym, direction), plans in groups.items():
        entered = [pl for _, pl in plans if pl.is_active()]
        pre = [(k, pl) for k, pl in plans if not pl.is_active()]
        if not pre or (not entered and len(pre) < 2):
            continue
        if entered:
            owner = max(entered, key=lambda pl: pl.entry_triggered_at or pl.created_at or "")
            keep_key, why = None, f"{sym} {direction} {owner.strike:g} is ACTIVE -- one strike per stock"
        else:
            keep_key, keep_plan = max(
                pre, key=lambda kp: (kp[0] in reproduced_keys, kp[1].created_at or "", kp[1].plan_id))
            why = f"newer {sym} {direction} {keep_plan.strike:g} strike recommended -- one strike per stock"
        for key, plan in pre:
            if key == keep_key:
                continue
            plan.status = DoreOptionsPlanStatus.CLOSED
            plan.closed_at = _now_iso()
            plan.closed_reason = f"Superseded -- {why}"
            plan.closed_reason_code = CLOSE_REASON_STALE_NO_ENTRY
            if all(u is not plan for u in updated_plans):
                updated_plans.append(plan)
            closed += 1
    return closed


def _find_weakest_open_plan(existing_plans: dict) -> Optional[tuple[str, DoreOptionsPlan]]:
    """[Sprint 1 — Portfolio Manager / Quality Ranking, 2026-08-05]
    Among every currently-OPEN plan, returns the (key, plan) with the
    lowest confidence_at_entry — the single weakest live idea, and
    therefore the one a materially-better new candidate is allowed to
    retire when the book is already at MAX_ACTIVE_DORE_OPTIONS_PLANS.
    Returns None if nothing is open. Ties broken by created_date (older
    plan is considered weaker, since it's had longer to prove itself)."""
    weakest_key: Optional[str] = None
    weakest_plan: Optional[DoreOptionsPlan] = None
    for key, plan in existing_plans.items():
        # [2026-08-12] Portfolio cap protects capital tied up in
        # ACTUALLY ENTERED trades — a TRACKED/WAITING/ENTRY_READY
        # candidate isn't holding a position, so it's excluded here too.
        if not plan.is_active():
            continue
        if weakest_plan is None:
            weakest_key, weakest_plan = key, plan
            continue
        if plan.confidence_at_entry < weakest_plan.confidence_at_entry:
            weakest_key, weakest_plan = key, plan
        elif (plan.confidence_at_entry == weakest_plan.confidence_at_entry
                and plan.created_date < weakest_plan.created_date):
            weakest_key, weakest_plan = key, plan
    if weakest_plan is None:
        return None
    return weakest_key, weakest_plan


def _count_active(existing_plans: dict) -> int:
    """[2026-08-12] Portfolio cap counts ACTIVE (entered) plans only —
    TRACKED/WAITING_FOR_ENTRY/ENTRY_READY candidates don't occupy a
    capital slot. See MAX_ACTIVE_DORE_OPTIONS_PLANS."""
    return sum(1 for p in existing_plans.values() if p.is_active())


def _underlying_activation_confirmation(row: dict, current_underlying: Optional[float]) -> tuple[bool, str]:
    """Require the LIVE underlying to confirm the frozen Stage-1 EMA thesis.

    Premium entering the +/- entry band is deliberately insufficient. This
    guard uses only values already computed by Stage 1 (EMA9/EMA21) plus the
    current underlying quote supplied by Stage 2; it performs no OHLCV/EMA
    recomputation and therefore does not add a second technical pipeline.
    """
    if not DORE_OPTIONS_DEFAULTS.require_underlying_confirmation:
        return True, "Underlying confirmation disabled by settings"
    if current_underlying is None:
        return False, "Live underlying price unavailable"
    ema9 = row.get("activation_ema9")
    ema21 = row.get("activation_ema21")
    direction = row.get("direction") or ""
    if ema9 is None or ema21 is None:
        return False, "Stage-1 EMA9/EMA21 evidence unavailable"
    try:
        spot = float(current_underlying)
        ema9 = float(ema9)
        ema21 = float(ema21)
        buffer = float(DORE_OPTIONS_DEFAULTS.activation_underlying_ema_buffer_pct) / 100.0
    except (TypeError, ValueError):
        return False, "Invalid Stage-1/live underlying confirmation data"
    if direction == "CE":
        if ema9 <= ema21:
            return False, f"EMA alignment lost for CE (EMA9={ema9:.2f} <= EMA21={ema21:.2f})"
        trigger = ema9 * (1.0 + buffer)
        if spot < trigger:
            return False, f"Underlying {spot:.2f} below CE activation EMA9 trigger {trigger:.2f}"
    elif direction == "PE":
        if ema9 >= ema21:
            return False, f"EMA alignment lost for PE (EMA9={ema9:.2f} >= EMA21={ema21:.2f})"
        trigger = ema9 * (1.0 - buffer)
        if spot > trigger:
            return False, f"Underlying {spot:.2f} above PE activation EMA9 trigger {trigger:.2f}"
    else:
        return False, f"Unsupported DORE direction {direction!r}"
    return True, "Underlying EMA9/EMA21 confirmation passed"


def _ist_now() -> datetime:
    """Current wall-clock time in IST. Its own function (rather than an
    inline call) so tests can pin the clock without touching global time."""
    from utils.time_utils import now_ist
    return now_ist()


_DEFAULT_LATE_ENTRY_CUTOFF = (14, 30)


def _parse_hhmm(raw: str) -> tuple[int, int]:
    """'14:30' -> (14, 30). Falls back to the default (with a warning) on a
    malformed value rather than raising: this runs inside the live scan
    cycle, and a typo in a setting must never take activation down."""
    try:
        hh, mm = str(raw).strip().split(":")
        hh, mm = int(hh), int(mm)
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError(raw)
        return hh, mm
    except Exception:
        logger.warning("[dore_options_persistence] invalid late_entry_cutoff_ist=%r — "
                        "using %02d:%02d", raw, *_DEFAULT_LATE_ENTRY_CUTOFF)
        return _DEFAULT_LATE_ENTRY_CUTOFF


def _late_entry_blocked(now: Optional[datetime] = None) -> tuple[bool, str]:
    """True (with a human-readable reason) when a NEW entry must not be
    locked because the IST wall clock is at/after
    DoreOptionsSettings.late_entry_cutoff_ist. Only ever consulted at the
    activation decision — never for plans that are already ACTIVE.

    `now` may be naive (treated as IST) or tz-aware (converted to IST).
    """
    if not DORE_OPTIONS_DEFAULTS.enable_late_entry_cutoff:
        return False, ""
    now = now or _ist_now()
    from utils.time_utils import IST
    now = now.replace(tzinfo=IST) if now.tzinfo is None else now.astimezone(IST)
    hh, mm = _parse_hhmm(DORE_OPTIONS_DEFAULTS.late_entry_cutoff_ist)
    if (now.hour, now.minute) >= (hh, mm):
        return True, (f"Late-entry cutoff: no new entries at/after {hh:02d}:{mm:02d} IST "
                       f"(now {now:%H:%M}) — overnight-gap risk, too little time to work")
    return False, ""


def _ema_thesis_breached(row: dict, current_underlying: Optional[float]) -> tuple[bool, str]:
    """Return whether the frozen Stage-1 EMA9 thesis has been invalidated."""
    if not DORE_OPTIONS_DEFAULTS.enable_ema_thesis_exit:
        return False, ""
    if current_underlying is None:
        return False, ""
    level = row.get("thesis_invalidation_level") or row.get("activation_ema9")
    ema21 = row.get("activation_ema21")
    direction = row.get("direction") or ""
    if level is None or ema21 is None:
        return False, ""
    try:
        spot = float(current_underlying)
        level = float(level)
        ema21 = float(ema21)
    except (TypeError, ValueError):
        return False, ""
    if direction == "CE" and spot <= level:
        return True, f"CE thesis invalidated: underlying {spot:.2f} <= frozen EMA9 {level:.2f}"
    if direction == "PE" and spot >= level:
        return True, f"PE thesis invalidated: underlying {spot:.2f} >= frozen EMA9 {level:.2f}"
    return False, ""


def enrich_trade_plans_with_persistence(
    plans: list,
    existing_plans: dict,
) -> tuple[list[dict], list[DoreOptionsPlan]]:
    """Attaches a locked entry + Drift % to each `OptionTradePlan` in
    `plans` (utils.dore_options_engine.OptionTradePlan instances, as
    produced this cycle by compute_dore_trade_plan()/rank_recommendations()).

    Args:
        plans: this cycle's ranked OptionTradePlan list.
        existing_plans: {contract_key: DoreOptionsPlan} for every
            currently-OPEN locked entry, as returned by
            utils.supabase_client.load_open_dore_options_plans(). Pass
            {} if Supabase isn't configured / this is the first run —
            every contract just mints a fresh entry.

    Returns:
        (enriched_rows, updated_plans)
        enriched_rows — list of dicts (OptionTradePlan.to_dict() plus
            entry_locked / saved_stop_loss / saved_target1 /
            saved_target2 / drift_pct / plan_age_days / plan_created_at /
            plan_status_label), one per input plan, same order.
        updated_plans — DoreOptionsPlan objects to upsert this cycle:
            every reproduced OPEN contract (its last_premium/
            last_seen_at just refreshed) plus any newly minted or newly
            expired-closed entries. An empty list means `plans` was
            empty this cycle — nothing to persist.
    """
    today = _today_str()
    enriched_rows: list[dict] = []
    updated_plans: list[DoreOptionsPlan] = []
    seen_keys: set[str] = set()

    # [Sprint 1 — Portfolio Admission] Working copy of the open book,
    # mutated as we go (new mints added, superseded/retired plans
    # marked closed) so that duplicate-suppression and the portfolio
    # cap both see an accurate picture even when this SAME cycle mints
    # several plans back-to-back and/or retires one to make room for
    # another. `existing_plans` itself (the caller's dict) is left
    # untouched.
    open_now: dict = dict(existing_plans)

    for p in plans:
        try:
            direction = getattr(p, "direction", "") or ""
            strike = float(getattr(p.primary, "strike", 0.0) or 0.0)
            expiry = getattr(p, "expiry", "") or ""
            symbol = getattr(p, "symbol", "") or ""
            key = f"{symbol.upper()}|{direction}|{strike:.1f}|{expiry}"
            seen_keys.add(key)

            row = p.to_dict()
            current_premium = getattr(p, "current_premium", None)
            # [Structural SMC trade geometry, 2026-08-16, DORE §3] Live
            # underlying spot, surfaced onto the row by utils.dore_live_
            # state's _live_quote_for_plan() (the only caller of this
            # function — see that module). None on any cycle the live
            # quote fetch itself failed; the structural-invalidation
            # check below is a strict no-op whenever this is None, same
            # as every other Optional-guarded check in this loop.
            current_underlying = row.get("live_underlying_price")
            # [2026-08-12] Computed unconditionally (used both for the
            # Level 1 mint gate below AND to refresh confidence_at_entry
            # on an already-tracked, not-yet-active plan every cycle it's
            # freshly reproduced).
            confidence_score = float(getattr(p, "confidence_score", 0.0) or 0.0)
            is_fresh = not row.get("_carried_forward")

            existing = open_now.get(key)
            just_activated = False   # set True below only at the actual Level-2 entry trigger
            if existing is not None and existing.is_open():
                locked = existing
                just_minted = False
            else:
                # [2026-08-12, two-level lifecycle] Only mint a NEW
                # Level 1 TRACKED plan when this cycle's confidence_score
                # clears MIN_CONFIDENCE_TO_TRACK — see that constant's
                # docstring. This is a "worth remembering" gate only; it
                # does NOT lock an entry premium or mean the trade has
                # been entered (that's Level 2, decided below regardless
                # of how the plan came to exist). Deliberately only gates
                # the mint path (this `else` branch); an already-tracked
                # plan (the `if` branch above) is exempt and keeps being
                # monitored regardless of later confidence fluctuation.
                if confidence_score < _min_confidence_to_track(row.get("dte"), symbol):
                    enriched_rows.append(row)   # still shown as a Live Scan recommendation, just not tracked
                    continue

                # [2026-12-01, SG request] High-conviction stocks only: an index or a sub-bar
                # candidate is never tracked, because pre-entry plans are no longer shown and an
                # untracked-but-ineligible sibling would otherwise block (_blocking_open_plan) an
                # eligible strike on the same stock. Still a Live Scan recommendation.
                if not activation_eligibility(symbol, confidence_score,
                                              structure=getattr(p, "structure", None))[0]:
                    enriched_rows.append(row)
                    continue

                # [2026-09-21] Never mint a plan for a contract that has
                # already expired. _is_expired() was previously consulted only
                # by the not-reproduced cleanup pass at the bottom of this
                # function, so nothing stopped a stale/foreign row from minting
                # one (a NIFTY plan expiring 2026-09-15 was minted on 09-16).
                if _is_expired(row.get("expiry") or getattr(p, "expiry", None), today):
                    enriched_rows.append(row)
                    continue

                # [2026-08-25, SG request] Tradability gate — checked
                # separately from and after the confidence gate above,
                # since it's a broker-execution fact, not a signal-
                # quality one. A candidate can clear MIN_CONFIDENCE_TO_
                # TRACK comfortably and still be un-executable; still
                # surfaced in the Live Scan (so the setup itself is
                # visible for reference) but never minted into a
                # trackable plan.
                if not _is_executable(symbol, row.get("dte"), expiry=row.get("expiry") or getattr(p, "expiry", None)):
                    enriched_rows.append(row)
                    continue

                # [Sprint 1 — Duplicate Suppression, extends 2026-08-05
                # SG request] [2026-08-18, simplified] Same symbol + same
                # direction (CE/PE) already has an open plan (any
                # non-CLOSED status) — hard block, no exceptions. Was
                # previously allowed to be superseded by a "materially
                # better" new candidate (retiring the weaker one); that
                # override is gone — a second setup on the same stock is
                # never shown as a Live Scan recommendation at all while
                # the first one is still open, regardless of how much
                # stronger its confidence is. The blocked candidate is
                # dropped outright (not appended to enriched_rows), so it
                # never renders as a "—ⓘ" row needing a hover tooltip to
                # explain itself — it's simply not there until the
                # existing plan closes (T1/SL/expiry/manual).
                if _blocking_open_plan(symbol, direction, key, open_now) is not None:
                    continue

                # [Sprint 1 — Portfolio Manager, 2026-08-05; moved 2026-10-28]
                # The portfolio cap is enforced at ACTIVATION (see the
                # in_zone block below), not here: minting a TRACKED candidate
                # takes no capital slot (_count_active counts ACTIVE plans).
                locked = DoreOptionsPlan(
                    plan_id=_make_plan_id(symbol, direction, strike, expiry, today),
                    symbol=symbol,
                    direction=direction,
                    strike=strike,
                    expiry=expiry,
                    created_date=today,
                    created_at=_now_iso(),
                    entry_locked=None,
                    entry_underlying=None,
                    sl_locked=getattr(p, "stop_loss", None),
                    target1_locked=getattr(p, "target1", None),
                    target2_locked=getattr(p, "target2", None),
                    confidence_at_entry=confidence_score,
                    status=DoreOptionsPlanStatus.TRACKED,
                    source=row.get("source") or "",
                    dte_bucket=row.get("dte_bucket") or "",
                    activation_ema9=row.get("activation_ema9"),
                    activation_ema21=row.get("activation_ema21"),
                    activation_momentum_score=row.get("activation_momentum_score"),
                    activation_trigger_type=row.get("activation_trigger_type") or "UNDERLYING_EMA_CONFIRMATION",
                    activation_reason="",
                    activation_blocked_reason="",
                    thesis_invalidation_level=row.get("thesis_invalidation_level"),
                    thesis_exit_enabled=bool(row.get("thesis_exit_enabled", True)),
                    # [Phase 3, §2/§4] Captured at mint time IF the caller
                    # already ran utils.dore_engine.stage2_5_cv4_evidence()
                    # for this cycle and put its result on `row` — that
                    # upstream wiring (Stage 2.5 -> row) is a Phase 4
                    # integration step, not yet done as of Phase 3; until
                    # then these read as None/"" from row.get(), which is
                    # the same as omitting them (additive-only, no
                    # behavior change to minting either way).
                    cv4_leadership_at_mint=row.get("cv4_leadership"),
                    cv4_conviction_at_mint=row.get("cv4_conviction"),
                    cv4_entry_quality_at_mint=row.get("cv4_entry_quality"),
                    cv4_composite_at_mint=row.get("cv4_composite"),
                    cv4_signal_class_at_mint=row.get("cv4_signal_class") or "",
                    cv4_smc_evidence_tier_at_mint=row.get("cv4_smc_evidence_tier"),
                    cv4_smc_state_at_mint=row.get("cv4_smc_state") or "",
                    cv4_smc_fvg_retest_at_mint=row.get("cv4_smc_fvg_retest") or "",
                    # [Structural SMC trade geometry, 2026-08-16, DORE §6/
                    # §8/§9] Frozen once at mint time from this cycle's
                    # OptionTradePlan.structural_* — never recomputed by
                    # this module afterward (§8's "frozen structural
                    # geometry" requirement). None/"" on every field when
                    # the mint-cycle plan had no usable structural
                    # geometry (structural_available == False) — same
                    # additive-only, non-gating pattern as the cv4_*_at_
                    # mint fields above.
                    structural_entry_reference=row.get("structural_entry_reference"),
                    structural_invalidation_level=row.get("structural_invalidation_level"),
                    structural_target_price=row.get("structural_target_price"),
                    structural_target_type=row.get("structural_target_type") or "",
                    structural_risk=row.get("structural_risk"),
                    structural_reward=row.get("structural_reward"),
                    structural_risk_reward=row.get("structural_risk_reward"),
                    # [IV + direction-source diagnostics, frozen at mint,
                    # 2026-09-10] Same frozen-snapshot pattern as the
                    # cv4_*_at_mint/structural_*_at_mint fields above —
                    # `row` is this cycle's OptionTradePlan.to_dict(), so
                    # these read straight off it under their un-suffixed
                    # field names.
                    iv_skew_at_mint=row.get("iv_skew"),
                    iv_skew_caution_at_mint=row.get("iv_skew_caution") or "",
                    iv_rank_at_mint=row.get("iv_rank"),
                    iv_percentile_at_mint=row.get("iv_percentile"),
                    **_blast_at_mint(row),
                    **_greeks_at_mint(row),
                    **_gate_inputs_at_mint(row),
                    direction_source_at_mint=row.get("direction_source") or "",
                    structural_data_source_at_mint=row.get("structural_data_source") or "",
                    futures_confirmation_used_at_mint=bool(row.get("futures_confirmation_used", False)),
                    futures_directional_agreement_at_mint=row.get("futures_directional_agreement"),
                    ce_iv_at_mint=row.get("ce_iv"),
                    pe_iv_at_mint=row.get("pe_iv"),
                    expected_move_source_at_mint=row.get("expected_move_source") or "ATR",
                    # [2026-09-16, SG request] See DoreOptionsPlan.
                    # pcr_conflict_note_at_mint's own docstring above —
                    # pulls the single "CONFLICTS" line (if any) out of
                    # this cycle's reasons list, rather than persisting
                    # the whole list.
                    pcr_conflict_note_at_mint=next(
                        (r for r in (row.get("reasons") or []) if "CONFLICTS" in str(r)), ""
                    ),
                    pcr_at_mint=row.get("pcr"),
                    zone_pcr_at_mint=_zone_pcr_from_row(row),
                    **_mint_shadow_fields(p, row, current_premium),
                )
                just_minted = True
                open_now[key] = locked

            # ══════════════════════════════════════════════════════
            # LEVEL 1 eligibility (structural validity) for this cycle —
            # used both to decide the pre-active classification below and
            # (further down) to gate persistence. Liquidity is NOT
            # re-checked here: validate_oi_liquidity() already gated the
            # candidate strike before an OptionTradePlan was ever
            # produced — see this module's docstring / TARGET ARCHITECTURE.
            # ══════════════════════════════════════════════════════
            execution_ok = _has_valid_plan_structure(row)
            entry_zone = row.get("entry_zone") or getattr(p, "entry_zone", None) or (None, None)
            try:
                _ez_lo, _ez_hi = entry_zone
            except Exception:
                _ez_lo = _ez_hi = None

            if not locked.is_active():
                # ══════════════════════════════════════════════════
                # LEVEL 2 — has execution actually triggered this cycle?
                # Entry premium is locked ONLY here, at the real trigger
                # event — never merely because the plan was tracked or
                # confidence was high (CRITICAL BEHAVIOR CHANGE / target
                # architecture).
                # ══════════════════════════════════════════════════
                premium_in_zone = bool(is_fresh and execution_ok) and current_premium is not None \
                    and _ez_lo is not None and _ez_hi is not None and _ez_lo <= current_premium <= _ez_hi
                underlying_ok, underlying_reason = _underlying_activation_confirmation(row, current_underlying)
                in_zone = premium_in_zone and underlying_ok
                if premium_in_zone and not underlying_ok:
                    row["blocked_reason"] = underlying_reason
                    locked.activation_blocked_reason = underlying_reason
                elif premium_in_zone:
                    locked.activation_blocked_reason = ""

                # [2026-11-12, SG request] Gamma-Blast promotion: ENTRY -> ACTIVE
                # when this cycle's Blast score is above blast_promotion_min_score.
                # It relaxes ONLY the premium-zone condition. The underlying EMA9
                # confirmation is deliberately still required: the thesis-invalidation
                # rule closes an ACTIVE plan whose underlying is on the wrong side of
                # its frozen EMA9, so promoting past that check would open the trade
                # and close it again in the same cycle. Placed BEFORE the late-entry /
                # Pre-Breakout / portfolio-cap guards below so each still applies.
                blast_promoted = False
                _promo, _promo_note = _blast_promotion(row, execution_ok, is_fresh, current_premium, _ez_hi,
                                                    getattr(p, "stop_loss", None))
                if _promo and not in_zone and underlying_ok:
                    in_zone = True
                    blast_promoted = True
                    row["blocked_reason"] = ""
                    locked.activation_blocked_reason = ""

                # [2026-09-21] Late-entry cutoff — see DoreOptionsSettings.
                # late_entry_cutoff_ist. Checked only when everything else
                # would have activated, so a blocked_reason that already
                # explains a more fundamental miss (premium/underlying) is
                # never overwritten by this softer, time-of-day one.
                if in_zone:
                    _late, _late_reason = _late_entry_blocked()
                    if _late:
                        in_zone = False
                        row["blocked_reason"] = _late_reason
                        locked.activation_blocked_reason = _late_reason

                # [2026-11-18, SG request] No entry on a stock-option contract inside the
                # broker's no-buy window (from the trading day before expiry). A still-tracked
                # plan on the old contract must not flip to ENTRY/ACTIVE -- that would be a buy
                # signal the broker rejects. Never touches an already-entered plan (this block
                # only runs for plans that haven't entered) or index options.
                if in_zone and _in_rollover_window(locked.symbol, locked.expiry):
                    in_zone = False
                    _roll_reason = (
                        "Stock option expires within the broker's no-buy window (from the trading day "
                        "before expiry) — DORE now recommends the next-month contract instead"
                    )
                    row["blocked_reason"] = _roll_reason
                    locked.activation_blocked_reason = _roll_reason

                # ══════════════════════════════════════════════════
                # [2026-08-12, PRE_BREAKOUT activation guard] Explicit
                # defensive gate — do NOT rely on the in_zone check above
                # by itself to keep a Pre-Breakout candidate from
                # activating. A plan minted via the Pre-Breakout squeeze-
                # release exemption (source == "PB" — see
                # OptionTradePlan.source's docstring; this is DORE's
                # PRE_BREAKOUT_CE/PRE_BREAKOUT_PE tier) is still only a
                # "coiling, about to move" read, not yet a genuine BUY/
                # BREAKOUT recommendation. Confidence clearing
                # MIN_CONFIDENCE_TO_TRACK or the premium wandering into
                # the entry zone must NOT be enough to flip it to ACTIVE
                # — this cycle's own technical read has to have actually
                # graduated the setup to setup_type == SETUP_BREAKOUT
                # first. Until then it stays tracked/monitored (still
                # correctly classified as WAITING_FOR_ENTRY/ENTRY_READY/
                # IN_ENTRY_ZONE below) rather than entering. Once the
                # setup genuinely breaks out, setup_type flips to
                # SETUP_BREAKOUT and normal Level 2 activation applies
                # with no special-casing.
                # ══════════════════════════════════════════════════
                still_pre_breakout = locked.source == "PB" and getattr(p, "setup_type", None) != SETUP_BREAKOUT
                if in_zone and still_pre_breakout:
                    in_zone = False
                    row["blocked_reason"] = (
                        "Pre-Breakout candidate — waiting for a confirmed breakout "
                        "before entry is allowed"
                    )

                # [2026-11-26, SG request] One strike per stock: while another strike on this
                # (symbol, direction) is ENTERED, this one stays pre-entry -- it can enter only
                # after that one closes. Checked at activation (not only at mint) because several
                # strikes can already be pre-entry together, or reach their zone in the same cycle.
                _other = _active_sibling(symbol, direction, key, open_now) if in_zone else None
                if _other is not None:
                    in_zone = False
                    _why = (f"{symbol} {direction} {_other.strike:g} is already ACTIVE — "
                            f"a new strike can enter only after it closes")
                    row["blocked_reason"] = _why
                    locked.activation_blocked_reason = _why

                # [2026-12-01, SG request] High-conviction stocks only, at the moment of entry too:
                # confidence can fall after mint, and a plan carried over from before this rule can
                # be an index or sit below the bar.
                if in_zone:
                    _eligible, _why_not = activation_eligibility(symbol, confidence_score,
                                                                 structure=getattr(p, "structure", None))
                    if not _eligible:
                        in_zone = False
                        row["blocked_reason"] = _why_not
                        locked.activation_blocked_reason = _why_not

                # [2026-12-02] Entry-quality gates (min premium, max pre-entry wait). Enforced
                # rules block this activation; shadow rules only annotate it (below).
                _shadow_viol: list = []
                if in_zone:
                    _viol = entry_gate_violations(locked.created_at, current_premium)
                    _hard = [v for v in _viol if v[2]]
                    _shadow_viol = [v for v in _viol if not v[2]]
                    if _hard:
                        in_zone = False
                        _why_gate = "; ".join(v[1] for v in _hard)
                        row["blocked_reason"] = _why_gate
                        locked.activation_blocked_reason = _why_gate

                _cap = MAX_ACTIVE_DORE_OPTIONS_PLANS
                if in_zone and _cap is not None and _count_active(open_now) >= _cap:
                    # [2026-10-28 review] Capacity is checked where the slot is
                    # actually taken -- the ACTIVE transition -- not when a
                    # candidate is merely minted TRACKED. Before, a TRACKED
                    # candidate that might never activate could retire a live,
                    # entered trade, and the cap was never re-checked at
                    # activation (so more than MAX plans could be active).
                    weakest = _find_weakest_open_plan(open_now)   # ACTIVE plans only; `locked` is not one yet
                    if (getattr(DORE_OPTIONS_DEFAULTS, "active_cap_retires_weakest", False)
                            and weakest is not None
                            and confidence_score >= weakest[1].confidence_at_entry + MATERIALLY_BETTER_MARGIN):
                        weakest_key, weakest_plan = weakest
                        weakest_plan.status = DoreOptionsPlanStatus.CLOSED
                        weakest_plan.closed_at = _now_iso()
                        weakest_plan.closed_reason = (
                            f"Retired — portfolio full, replaced by stronger candidate "
                            f"({confidence_score:.0f} vs {weakest_plan.confidence_at_entry:.0f})"
                        )
                        weakest_plan.closed_reason_code = CLOSE_REASON_INVALIDATED
                        updated_plans.append(weakest_plan)
                        open_now.pop(weakest_key, None)
                        _record_dore_final_outcome(weakest_plan)
                    else:
                        in_zone = False
                        _full = (f"Portfolio full ({_cap} active) — waiting for a slot to free up"
                                 if not getattr(DORE_OPTIONS_DEFAULTS, "active_cap_retires_weakest", False) else
                                 f"Portfolio full ({_cap} active) — "
                                 f"no materially weaker plan to replace")
                        row["blocked_reason"] = _full
                        locked.activation_blocked_reason = _full
                if in_zone:
                    locked.entry_locked = current_premium
                    locked.entry_underlying = row.get("current_price")
                    locked.sl_locked = getattr(p, "stop_loss", None)
                    locked.target1_locked = getattr(p, "target1", None)
                    locked.target2_locked = getattr(p, "target2", None)
                    locked.confidence_at_entry = confidence_score
                    locked.status = DoreOptionsPlanStatus.ACTIVE
                    locked.entry_triggered_at = _now_iso()
                    locked.activation_reason = (
                        _promo_note if blast_promoted
                        else "Premium entry zone + underlying EMA9/EMA21 confirmation"
                    )
                    locked.activation_blocked_reason = ""
                    if _shadow_viol:
                        locked.activation_reason += " [shadow: " + ", ".join(v[0] for v in _shadow_viol) + "]"
                        logger.info("[dore-gate shadow] %s %s %s entered despite: %s",
                                    symbol, direction, getattr(locked, "strike", ""),
                                    "; ".join(v[1] for v in _shadow_viol))
                    just_activated = True
                else:
                    # Still pre-active. Keep SL/T1/T2 dynamic — refreshed
                    # from this cycle's own technical read only when this
                    # cycle actually reaffirmed the contract (not a
                    # carried-forward row monitored between sightings).
                    if is_fresh:
                        locked.sl_locked = getattr(p, "stop_loss", None)
                        locked.target1_locked = getattr(p, "target1", None)
                        locked.target2_locked = getattr(p, "target2", None)
                        locked.confidence_at_entry = confidence_score
                    locked.status = _classify_pre_active(execution_ok, is_fresh, current_premium, entry_zone)

            # ══════════════════════════════════════════════════════
            # [2026-09-21] STALE / EXPIRED PRE-ACTIVE PLANS.
            # A pre-active plan that Stage 1 stops reproducing is carried
            # forward by dore_live_state with entry_zone == (None, None), so it
            # can never activate; and because that carried-forward row is
            # "seen" every cycle, the not-reproduced cleanup pass at the bottom
            # of this function skips it, while the inline age check further
            # down only runs for ACTIVE plans. Net effect before this fix: such
            # a plan stayed WAITING_FOR_ENTRY forever, even past its contract's
            # expiry (observed: 12 of 19 open plans older than the 2-day cap,
            # one 6 days past expiry).
            #
            # Scope, deliberately narrow:
            #   - only pre-active plans (never an ACTIVE trade — those keep
            #     their existing exits/timeouts untouched);
            #   - only plans NOT reproduced this cycle (`not is_fresh`): a plan
            #     Stage 1 still recommends is left alone, and a carried-forward
            #     plan younger than the cap is left alone too, so a transient
            #     Stage-1 miss (API error, shortlist rotation) can still revive
            #     and activate exactly as before;
            #   - closes with STALE_NO_ENTRY and records NO outcome_final row.
            # ══════════════════════════════════════════════════════
            if not locked.is_active() and not just_minted and not is_fresh:
                _age_date, _ = _lifecycle_age_start(locked)
                _expired = _is_expired(locked.expiry, today)
                _stale = _is_stale_by_age(_age_date, today)
                # [2026-12-02] Enforced max pre-entry wait: a plan Stage 1 no longer reproduces
                # and that has outlived the wait window will not be entered -- close it now
                # instead of carrying it for MAX_DORE_OPTIONS_PLAN_AGE_DAYS sessions.
                _wait_over = any(v[0] == "MAX_WAIT" and v[2]
                                 for v in entry_gate_violations(locked.created_at, None))
                _stale = _stale or _wait_over
                if _expired or _stale:
                    if current_premium is not None:
                        locked.last_premium = current_premium
                    locked.last_seen_at = _now_iso()
                    locked.status = DoreOptionsPlanStatus.CLOSED
                    locked.closed_at = _now_iso()
                    locked.closed_reason = (
                        "Expired before entry" if _expired else
                        (f"Stale — never entered (waited past the {DORE_OPTIONS_DEFAULTS.max_pre_entry_wait_minutes:g} min "
                         f"entry window, no longer reproduced by Stage 1)" if _wait_over else
                         f"Stale — never entered (open >= {MAX_DORE_OPTIONS_PLAN_AGE_DAYS} sessions, "
                         f"no longer reproduced by Stage 1)")
                    )
                    locked.closed_reason_code = CLOSE_REASON_STALE_NO_ENTRY
                    updated_plans.append(locked)
                    enriched_rows.append(p.to_dict())   # keep enriched_rows 1:1 with input plans
                    continue

            drift = _drift_pct(current_premium, locked.entry_locked)

            if locked.is_active():
                # [MFE/MAE tracking] Updated first, ahead of every exit-
                # check branch below, so a cycle that closes the plan
                # (structural invalidation / SL / T2 / age-out) still
                # gets this tick's premium folded into the trade's final
                # MFE/MAE before status flips to CLOSED. See
                # _update_mfe_mae()'s own docstring.
                _update_mfe_mae(locked, current_premium)
                # [2026-12-14] Live position Greeks (entry set frozen once, live set refreshed).
                _apply_live_greeks(locked, row, current_premium, just_activated)

                # [Structural SMC trade geometry, 2026-08-16, DORE §3]
                # Distal-line thesis invalidation — an ADDITIONAL,
                # independent exit alongside the existing premium stop-
                # loss below, never a replacement for it. Checked FIRST
                # among this cycle's exit checks (whichever fires first
                # wins via the `continue` below, so only one close event
                # is ever recorded per cycle — no duplicates). Uses
                # locked.structural_invalidation_level — the level
                # FROZEN at mint time (§8) — never a level recomputed
                # from this cycle's fresh SMC read, so a plan's own
                # thesis can't silently drift underneath it while it's
                # being monitored. A no-op whenever either input is
                # missing: existing plans minted before this feature (or
                # any plan whose mint-time OptionTradePlan had no usable
                # OB for its direction) simply have structural_
                # invalidation_level == None and are completely
                # unaffected — legacy behavior preserved exactly.
                # [2026-12-01, SG request: "once locked into entry, let it move to SL"] Off by default
                # (enable_structural_invalidation_exit): an entered plan leaves through its stop,
                # T2 or the 2-session limit. The mint-time structural invalidation LEVEL is still
                # recorded; only the exit it used to trigger is gated.
                if (getattr(DORE_OPTIONS_DEFAULTS, "enable_structural_invalidation_exit", False)
                        and current_underlying is not None
                        and locked.structural_invalidation_level is not None):
                    _breached = (
                        current_underlying <= locked.structural_invalidation_level
                        if locked.direction == "CE" else
                        current_underlying >= locked.structural_invalidation_level
                    )
                    if _breached:
                        if current_premium is not None:
                            locked.last_premium = current_premium
                        locked.last_seen_at = _now_iso()
                        locked.status = DoreOptionsPlanStatus.CLOSED
                        locked.closed_at = _now_iso()
                        locked.closed_reason = (
                            f"Structural thesis invalidated — underlying {current_underlying:.2f} "
                            f"crossed OB distal {locked.structural_invalidation_level:.2f}"
                        )
                        locked.closed_reason_code = CLOSE_REASON_STRUCTURAL_INVALIDATION
                        updated_plans.append(locked)
                        _record_dore_final_outcome(locked)
                        enriched_rows.append(p.to_dict())
                        continue

                # [2026-08-20, DORE flow review §3] Frozen EMA thesis exit.
                # Checked after structural invalidation (which has higher
                # exit priority), but before the premium SL. Once the
                # underlying loses the Stage-1 EMA9 thesis, the option
                # position is no longer allowed to wait for a potentially
                # much wider premium stop.
                thesis_breached, thesis_reason = _ema_thesis_breached(row, current_underlying)
                if thesis_breached and locked.thesis_exit_enabled:
                    if current_premium is not None:
                        locked.last_premium = current_premium
                    locked.last_seen_at = _now_iso()
                    locked.status = DoreOptionsPlanStatus.CLOSED
                    locked.closed_at = _now_iso()
                    locked.closed_reason = thesis_reason
                    locked.closed_reason_code = "THESIS_INVALIDATION"
                    updated_plans.append(locked)
                    _record_dore_final_outcome(locked)
                    enriched_rows.append(p.to_dict())
                    continue

                # [2026-08-05, SG request] Detect T1 the moment it's
                # reached and freeze it — sticky, never cleared even if
                # premium later falls back below target1_locked. This is
                # what _blocking_open_plan() checks before allowing a new
                # contract to mint on the same symbol. Only meaningful
                # once ACTIVE — a pre-active plan's target1_locked is
                # still a moving (dynamic) number, not a real target yet.
                if (not locked.t1_hit_at and current_premium is not None
                        and locked.target1_locked is not None
                        and current_premium >= locked.target1_locked):
                    locked.t1_hit_at = _now_iso()
                    # [2026-09-24 win-rate fix] See ENABLE_BREAKEVEN_STOP_
                    # ON_T1_HIT's module-level docstring for why this
                    # exists. Only raises sl_locked (never lowers it —
                    # `max()` protects a plan whose dynamic SL was
                    # already better than breakeven when it locked), and
                    # only fires this one tick, right alongside t1_hit_at
                    # itself going from unset to set — never re-touched
                    # on later cycles, matching sl_locked's normal
                    # frozen-at-mint-then-static lifecycle everywhere
                    # else in this function.
                    if (ENABLE_BREAKEVEN_STOP_ON_T1_HIT
                            and locked.entry_locked is not None
                            and locked.sl_locked is not None):
                        locked.sl_locked = max(locked.sl_locked, locked.entry_locked)

                # [2026-08-11, SG request] Stop-loss auto-close — checked
                # ahead of Target 2 / age-based close below, so a
                # stopped-out plan is reported as "Stop-loss hit" rather
                # than possibly also qualifying for another reason on the
                # same cycle.
                if (current_premium is not None and locked.sl_locked is not None
                        and current_premium <= locked.sl_locked):
                    locked.last_premium = current_premium
                    locked.last_seen_at = _now_iso()
                    locked.status = DoreOptionsPlanStatus.CLOSED
                    locked.closed_at = _now_iso()
                    locked.closed_reason = "Stop-loss hit"
                    locked.closed_reason_code = CLOSE_REASON_STOP_LOSS
                    updated_plans.append(locked)
                    _record_dore_final_outcome(locked)
                    enriched_rows.append(p.to_dict())   # still shown this cycle as a fresh recommendation, just no longer a tracked Active Plan
                    continue

                # [2026-08-12] Target 2 auto-close — T1 stays a sticky
                # milestone (t1_hit_at) rather than closing the plan, per
                # the TARGET ARCHITECTURE; T2 is the actual close event.
                if (current_premium is not None and locked.target2_locked is not None
                        and current_premium >= locked.target2_locked):
                    locked.last_premium = current_premium
                    locked.last_seen_at = _now_iso()
                    locked.status = DoreOptionsPlanStatus.CLOSED
                    locked.closed_at = _now_iso()
                    locked.closed_reason = "Target 2 hit"
                    locked.closed_reason_code = CLOSE_REASON_TARGET_2
                    updated_plans.append(locked)
                    _record_dore_final_outcome(locked)
                    enriched_rows.append(p.to_dict())
                    continue

                # [2026-08-04, SG request] Age-based auto-close — checked
                # here (not only in the not-reproduced cleanup pass below)
                # because a contract Stage 1 keeps recommending every
                # cycle never shows up as "not reproduced", so it would
                # otherwise never reach that pass and could stay ACTIVE
                # indefinitely. Only applies once ACTIVE — the age clock
                # is about a live position decaying, not about how long a
                # candidate has merely been watched.
                # [Timeout fix, 2026-08-12] Anchored to entry_triggered_at
                # (via _lifecycle_age_start), NOT created_date — an ACTIVE
                # trade's holding-period clock starts at the real entry
                # trigger, not at whenever this candidate first became
                # TRACKED. See _lifecycle_age_start()'s docstring for the
                # Day-0-tracked/Day-2-triggered scenario this fixes.
                # [Expiry fix, 2026-09-23] This branch used to check ONLY
                # _is_stale_by_age (the MAX_DORE_OPTIONS_PLAN_AGE_DAYS
                # cap) — calendar expiry was checked ONLY in the not-
                # reproduced cleanup pass below, which a still-reproduced
                # contract (Stage 1 keeps recommending it every cycle,
                # same reasoning as the age-out comment above) never
                # reaches. Net effect before this fix: a 0/1-DTE contract
                # that Stage 1 kept reproducing every cycle could stay
                # ACTIVE straight through its own expiry day. Now checks
                # both, same as the cleanup pass, so whichever fires
                # first closes the plan.
                _age_date, _ = _lifecycle_age_start(locked)
                _expired = _is_expired(locked.expiry, today)
                if not just_minted and (_expired or _is_stale_by_age(_age_date, today)):
                    if current_premium is not None:
                        locked.last_premium = current_premium
                    locked.last_seen_at = _now_iso()
                    locked.status = DoreOptionsPlanStatus.CLOSED
                    locked.closed_at = _now_iso()
                    locked.closed_reason = (
                        "Expired" if _expired else
                        f"Max holding period ({MAX_DORE_OPTIONS_PLAN_AGE_DAYS} sessions)"
                    )
                    locked.closed_reason_code = CLOSE_REASON_EXPIRY if _expired else CLOSE_REASON_TIMEOUT
                    updated_plans.append(locked)
                    _record_dore_final_outcome(locked)
                    enriched_rows.append(p.to_dict())   # still shown this cycle as a fresh recommendation, just no longer a tracked Active Plan
                    continue

            # Refresh the "last known" premium every cycle this contract
            # is actually reproduced — and persist regardless of
            # just_minted, so the Active Plans tab stays current even on
            # cycles that only reused (not re-minted) the locked entry.
            # Drift itself is derived, not stored (see class docstring).
            # [2026-08-06 bugfix] This used to be an unconditional
            # `locked.last_premium = current_premium`, which meant ANY
            # cycle where this tick's fetch came back empty (a
            # transient API miss, or — before utils/dore_live_state.py's
            # 2026-08-06 fix — every index-based plan, since the old
            # fetch path could never resolve an index's exact strike)
            # blanked out a perfectly good previous reading. The Active
            # Plans tab's whole point is showing a last-KNOWN premium
            # even between fresh sightings (see this function's own
            # docstring above) — so only overwrite when this tick
            # actually produced one; keep the prior value otherwise.
            if current_premium is not None:
                locked.last_premium = current_premium
            _track_pre_entry_path(locked, current_premium)     # [2026-11-20] no-op once entered
            locked.last_seen_at = _now_iso()
            updated_plans.append(locked)

            row["entry_locked"]      = locked.entry_locked or None
            row["saved_entry_underlying"] = locked.entry_underlying
            row["saved_stop_loss"]   = locked.sl_locked
            row["saved_target1"]     = locked.target1_locked
            row["saved_target2"]     = locked.target2_locked
            row["drift_pct"]         = drift
            row["t1_hit_at"]         = locked.t1_hit_at or None
            row["plan_created_at"]   = locked.created_at
            row["plan_created_date"] = locked.created_date
            # [Timeout fix, 2026-08-12] "Age" shown for an ACTIVE plan is
            # time since it actually entered (entry_triggered_at), not
            # time since it was first TRACKED — see
            # _lifecycle_age_start()'s docstring. Pre-active statuses are
            # unaffected (still created_date/created_at, as before).
            _age_date, _age_at = _lifecycle_age_start(locked)
            row["plan_age_days"]     = _compute_days_active(_age_date)
            row["status"]             = _sval(locked.status)
            row["plan_status_label"] = _lifecycle_label(
                _sval(locked.status), row["plan_age_days"],
                _to_ist_display(_age_at) or _age_date,
            )

            # [2026-08-10, DORE_LIVE_SCANNER_AUDIT P0 #1] Plan-bearing row
            # — validate before this contract's DoreOptionsPlan is
            # allowed into the batch that upsert_dore_options_plans_batch()
            # persists. A row that fails stays in `enriched_rows` (still
            # visible in the Live Scan table, tagged _quarantined) but its
            # `locked` plan is dropped from `updated_plans` this cycle
            # rather than being upserted with NaN/inf silently nulled —
            # see utils.plan_validation's module docstring for why
            # json_sanitize alone isn't an acceptable gate here.
            #
            # [2026-08-12] A plan that hasn't triggered yet (TRACKED /
            # WAITING_FOR_ENTRY / ENTRY_READY / IN_ENTRY_ZONE) is only
            # held to the Level 1 structural bar (DORE_PLAN_TRACK_
            # REQUIRED_FIELDS) — it legitimately has no entry_locked/
            # drift_pct/premium_change_pct yet (see that constant's
            # docstring). Only an ACTIVE plan is held to the full
            # entry-bearing field list, same as the old model. A
            # carried-forward row (`p` wraps a synthesized dict — see
            # utils.dore_live_state's "_carried_forward" merge)
            # structurally lacks risk_reward_ratio; validating it against
            # the same field list as a freshly-minted OptionTradePlan-
            # based row would silently stop persisting the premium/drift
            # refresh for every genuinely active carried-forward position.
            if not locked.is_active():
                _required = DORE_PLAN_TRACK_REQUIRED_FIELDS
            else:
                _required = (DORE_PLAN_MINT_CARRIED_FORWARD_REQUIRED_FIELDS if row.get("_carried_forward")
                             else DORE_PLAN_MINT_REQUIRED_FIELDS)
            if not validate_single_plan(row, _required,
                                         source="dore_options_persistence", symbol_field="symbol"):
                if just_minted:
                    open_now.pop(key, None)
                if locked in updated_plans:
                    updated_plans.remove(locked)
                enriched_rows.append(row)
                continue

            if just_activated:
                # [2026-08-12] Snapshot captures the state AT ENTRY, not
                # at tracking — gated on the real Level-2 trigger event
                # (just_activated), not on just_minted (which now only
                # means "just became a Level 1 candidate" and may have
                # no locked entry at all).
                try:
                    snapshot = build_dore_entry_snapshot(row, locked.plan_id, symbol)
                    save_dore_entry_snapshot(snapshot)
                except Exception:
                    logger.exception("[dore_options_persistence] entry-snapshot capture failed for plan_id=%s "
                                      "(non-fatal — plan itself is still active/persisted)", locked.plan_id)

            enriched_rows.append(row)
        except Exception:
            logger.exception("[dore_options_persistence] enrichment failed for one row — "
                              "row kept without persistence fields (fail-soft)")
            enriched_rows.append(p.to_dict())

    # Auto-close any OPEN locked entry whose own expiry has passed, OR
    # that's hit the age cap ([2026-08-04] MAX_DORE_OPTIONS_PLAN_AGE_
    # DAYS) — mirrors fo_setup_persistence's age-out, but keyed off the
    # contract's real expiry date (always known here) for the expiry
    # case. Only entries not already refreshed above (i.e. not in
    # seen_keys this cycle) need this pass — a still-reproduced
    # contract's age is checked inline in the loop above instead.
    for key, plan in existing_plans.items():
        if key in seen_keys or not plan.is_open():
            continue
        if _is_expired(plan.expiry, today):
            plan.status = DoreOptionsPlanStatus.CLOSED
            plan.closed_at = _now_iso()
            plan.closed_reason = "Expired"
            plan.closed_reason_code = CLOSE_REASON_EXPIRY
            updated_plans.append(plan)
            _record_dore_final_outcome(plan)
        elif not plan.is_active() and _in_rollover_window(plan.symbol, plan.expiry):
            # [2026-11-18, SG request] A never-entered plan (TRACKED / WAITING / ENTRY) on a stock
            # contract that has rolled into the broker's no-buy window can never be entered; retire
            # it so only the next-month recommendation remains. Entered plans (ACTIVE / T1_HIT)
            # are NOT touched -- they keep their exits. STALE_NO_ENTRY and NO outcome record:
            # it never traded, so it must not count as a non-win.
            plan.status = DoreOptionsPlanStatus.CLOSED
            plan.closed_at = _now_iso()
            plan.closed_reason = ("Rolled — nearest expiry entered the broker's no-buy window "
                                  "(from the trading day before expiry); next-month contract recommended instead")
            plan.closed_reason_code = CLOSE_REASON_STALE_NO_ENTRY
            updated_plans.append(plan)
        elif _is_stale_by_age(_lifecycle_age_start(plan)[0], today):
            # [Timeout fix, 2026-08-12] Same entry_triggered_at-anchored
            # clock as the in-loop ACTIVE age-out above — a plan that
            # wasn't reproduced this cycle still shouldn't be timed out
            # off its TRACKED mint date if it's actually ACTIVE.
            plan.status = DoreOptionsPlanStatus.CLOSED
            plan.closed_at = _now_iso()
            plan.closed_reason = f"Max holding period ({MAX_DORE_OPTIONS_PLAN_AGE_DAYS} sessions)"
            plan.closed_reason_code = CLOSE_REASON_TIMEOUT
            updated_plans.append(plan)
            _record_dore_final_outcome(plan)

    # [2026-11-26, SG request] One strike per stock -- see _one_strike_per_stock(). Last, so it
    # sees this cycle's mints and activations. Fail-soft: it must never lose the cycle's rows.
    try:
        _one_strike_per_stock(open_now, updated_plans, seen_keys)
    except Exception:
        logger.exception("[dore_options_persistence] one-strike-per-stock pass failed (non-fatal)")
    try:
        _close_ineligible_pre_entry(open_now, updated_plans)
    except Exception:
        logger.exception("[dore_options_persistence] ineligible pre-entry sweep failed (non-fatal)")

    return enriched_rows, updated_plans


# ══════════════════════════════════════════════════════════════════
#  ACTIVE PLANS TAB — every currently-open (non-CLOSED) plan at ANY
#  lifecycle stage, independent of whether this cycle's live scan
#  reproduced it. 2026-08-01; renamed in spirit (not in code) 2026-08-12
#  to cover the full TRACKED..ACTIVE range, not just locked entries —
#  see _lifecycle_group() below for the UI's TRACKED-vs-ENTERED split.
# ══════════════════════════════════════════════════════════════════

def _lifecycle_group(status: str) -> str:
    """[2026-08-12, ACTIVE PLAN UI] Coarse grouping for the Active Plans
    tab so a merely-TRACKED/WAITING/ENTRY_READY candidate is never mixed
    into the same visual bucket as an actually-ENTERED (ACTIVE) trade —
    "TRACKED ≠ ENTERED" per the target architecture. Returns one of
    "TRACKED" (Level 1 candidate, not yet executable), "MONITORING"
    (Level 2, watching for entry), "ACTIVE" (entered), or the status
    itself for CLOSED/unknown values."""
    if status == DoreOptionsPlanStatus.TRACKED.value:
        return "TRACKED"
    if status in (DoreOptionsPlanStatus.WAITING_FOR_ENTRY.value,
                  DoreOptionsPlanStatus.ENTRY_READY.value,
                  DoreOptionsPlanStatus.IN_ENTRY_ZONE.value):
        return "MONITORING"
    if status in (DoreOptionsPlanStatus.ACTIVE.value, DoreOptionsPlanStatus.OPEN.value):
        return "ACTIVE"
    return status


INACTIVE_REASON_EXPIRED     = "Expired"
INACTIVE_REASON_MAX_HOLDING = "Max holding expiry"


def plan_inactive_reason(expiry: str, age_date: str, today: str) -> str:
    """[2026-10-08, SG request] Read-time "should this open plan already be
    Inactive?" check for the Active Plans table. Same two rules, in the same
    order, as the auto-close sweep in enrich_trade_plans_with_persistence():
    contract expired first, then _is_stale_by_age() from the lifecycle clock.

    Why this exists: the sweep only runs when the scan worker cycles, so a
    plan that has passed its max holding period (or its expiry) overnight /
    over a weekend / while the worker is down is still non-CLOSED in the DB
    and used to read "🟢 Active (3d ...)" until the next cycle closed it.
    Returns "" when the plan is still within its window. Persistence is not
    touched — the sweep remains the only thing that actually closes a plan.

    Thesis (EMA9) invalidation is deliberately NOT evaluated here: it needs
    the live underlying, which an open plan row doesn't carry. Those are
    closed by the live cycle and appear in Recently Retired / Closed as
    Inactive."""
    if _is_expired(expiry, today):
        return INACTIVE_REASON_EXPIRED
    if _is_stale_by_age(age_date, today):
        return INACTIVE_REASON_MAX_HOLDING
    return ""


def close_inactive_plans(open_plans: dict, contract_keys, today: Optional[str] = None) -> list:
    """[2026-10-08, SG request] "Remove" action for the Active Plans table's
    Inactive rows. Closes each named plan exactly the way the worker's sweep
    would (same closed_reason text, closed_reason_code and final-outcome
    record), so the plan leaves the Active table and lands in Recently
    Retired / Closed as Inactive — nothing is deleted.

    Safety: each plan is RE-CHECKED with plan_inactive_reason() against the
    freshly loaded `open_plans` at click time. A key that is unknown, already
    closed, or no longer past its limit is skipped, so a stale page, a double
    click, or a race with the worker can never close a live plan.

    Mutates the matching plans and returns only those it closed; the caller
    persists them (upsert_dore_options_plans_batch) and invalidates the
    open-plans cache."""
    today = today or _today_str()
    closed: list = []
    for key in contract_keys or []:
        plan = (open_plans or {}).get(key)
        if plan is None or not plan.is_open():
            continue
        reason = plan_inactive_reason(plan.expiry, _lifecycle_age_start(plan)[0], today)
        if not reason:
            continue
        plan.status = DoreOptionsPlanStatus.CLOSED
        plan.closed_at = _now_iso()
        if reason == INACTIVE_REASON_EXPIRED:
            plan.closed_reason = "Expired"
            plan.closed_reason_code = CLOSE_REASON_EXPIRY
        else:
            plan.closed_reason = f"Max holding period ({MAX_DORE_OPTIONS_PLAN_AGE_DAYS} sessions)"
            plan.closed_reason_code = CLOSE_REASON_TIMEOUT
        _record_dore_final_outcome(plan)
        closed.append(plan)
    return closed


CLEARED_WAITING_REASON = "Cleared by user \u2014 waiting, never entered"


def close_waiting_plans(open_plans: dict, contract_keys=None) -> list:
    """[2026-11-17, SG request] "Clear all WAITING" action for the Pre-entry plans panel.
    Closes WAITING_FOR_ENTRY plans (valid, premium outside the entry zone) so they leave the
    panel and land in Recently Retired / Closed under "Never entered" -- nothing is deleted.

    `contract_keys=None` clears every WAITING plan in `open_plans`; otherwise only the named ones.

    Safety, re-checked per plan against the freshly loaded `open_plans` at click time: only a
    plan that is STILL WAITING_FOR_ENTRY and has NEVER entered (no locked entry, no entry time)
    is closed. ACTIVE, ENTRY_READY / IN_ENTRY_ZONE and TRACKED plans -- and anything unknown or
    already closed -- are skipped, so a stale page, a double click or a race with the worker
    (which may have just triggered entry) can never close a live or about-to-enter trade.

    Closed with CLOSE_REASON_STALE_NO_ENTRY and deliberately NO final-outcome record: a plan
    that never traded has no win/loss to record, and writing one would count it as a non-win in
    any outcome_final-based win rate (same rule as the worker's own never-entered closes).

    Mutates the matching plans and returns only those it closed; the caller persists them
    (upsert_dore_options_plans_batch) and invalidates the open-plans cache."""
    keys = list(open_plans) if contract_keys is None else list(contract_keys or [])
    closed: list = []
    for key in keys:
        plan = (open_plans or {}).get(key)
        if plan is None or not plan.is_open():
            continue
        if _sval(plan.status) != DoreOptionsPlanStatus.WAITING_FOR_ENTRY.value:
            continue
        if plan.entry_locked is not None or plan.entry_triggered_at:
            continue
        plan.status = DoreOptionsPlanStatus.CLOSED
        plan.closed_at = _now_iso()
        plan.closed_reason = CLEARED_WAITING_REASON
        plan.closed_reason_code = CLOSE_REASON_STALE_NO_ENTRY
        closed.append(plan)
    return closed


def _active_plan_status_label(status: str, days_active: int, created_date: str, created_at: str = "") -> str:
    # [2026-08-12] Now reflects the plan's REAL lifecycle status
    # (TRACKED/WAITING_FOR_ENTRY/ENTRY_READY/IN_ENTRY_ZONE/ACTIVE)
    # instead of always claiming "Active" — see _lifecycle_label() for
    # the icon map shared with the Live Scan table's badge.
    since = _to_ist_display(created_at) if created_at else created_date
    return _lifecycle_label(status, days_active, since)


def active_plan_rows(open_plans: dict) -> list[dict]:
    """Builds one row per currently-open (non-CLOSED) DoreOptionsPlan,
    for the Active Plans tab (pages/scanner.py's _active_plans_table_html).
    `open_plans` is {contract_key: DoreOptionsPlan}, as returned by
    utils.supabase_client.load_open_dore_options_plans() — call that
    fresh each render, this function does no I/O of its own.

    [2026-08-12] Covers the FULL lifecycle now — TRACKED and
    WAITING_FOR_ENTRY/ENTRY_READY/IN_ENTRY_ZONE candidates are included
    alongside ACTIVE (entered) plans, each tagged with `lifecycle_group`
    (TRACKED / MONITORING / ACTIVE) so the UI can group/filter them
    distinctly rather than rendering every row as though it were an
    entered trade. `entry_locked`/`last_drift_pct` are naturally None
    for anything not yet ACTIVE — that's the correct, honest reading
    (there IS no entry yet), not a data gap.

    Every field here comes from the persisted plan itself — current
    premium is "last known" (as of last_seen_at), not re-fetched live,
    since that would mean an extra option-chain fetch per open plan
    outside DORE's own shortlisted scan cycle (see
    utils.dore_options_scan._shortlist_for_option_chain's docstring for
    why that fetch is budgeted, not unlimited). A plan whose last_seen_at
    is old simply shows its own age — never fabricated as fresher than
    it is. `last_drift_pct` in the returned row is computed here from
    last_premium/entry_locked, not read off a stored column — see
    DoreOptionsPlan's docstring for why that's derived, not persisted.
    """
    rows: list[dict] = []
    for plan in open_plans.values():
        try:
            # [Timeout fix, 2026-08-12] ACTIVE plans show age since actual
            # entry (entry_triggered_at), not since TRACKED mint — see
            # _lifecycle_age_start()'s docstring. Pre-active statuses are
            # unaffected.
            _age_date, _age_at = _lifecycle_age_start(plan)
            days_active = _compute_days_active(_age_date)
            status = _sval(plan.status)
            _since = _to_ist_display(_age_at) if _age_at else _age_date
            _inactive = plan_inactive_reason(plan.expiry, _age_date, _today_str())
            if _inactive:
                _label = f"⚪ Inactive · {_inactive} ({days_active}d · since {_since})"
            else:
                _label = _active_plan_status_label(status, days_active, _age_date, _age_at)
            rows.append({
                "symbol": plan.symbol,
                "direction": plan.direction,
                "source": plan.source or "",
                "strike": plan.strike,
                "expiry": plan.expiry,
                "status": status,
                "lifecycle_group": _lifecycle_group(status),
                "confidence_at_entry": plan.confidence_at_entry,
                "activation_blocked_reason": plan.activation_blocked_reason or "",
                "entry_triggered_at": plan.entry_triggered_at or "",
                "entry_locked": plan.entry_locked or None,
                "saved_stop_loss": plan.sl_locked,
                "saved_target1": plan.target1_locked,
                "saved_target2": plan.target2_locked,
                "last_premium": plan.last_premium,
                "last_drift_pct": _drift_pct(plan.last_premium, plan.entry_locked),
                # [MFE/MAE tracking] mfe_pct/mae_pct derived here at read
                # time from the persisted extremes, same pattern as
                # last_drift_pct above — see _mfe_mae_pct()'s docstring.
                # Naturally None for anything not yet ACTIVE, same as
                # entry_locked/last_drift_pct (no entry yet to measure
                # an excursion from).
                "mfe_premium": plan.mfe_premium,
                "mfe_pct": _mfe_mae_pct(plan.mfe_premium, plan.entry_locked),
                "mae_premium": plan.mae_premium,
                "mae_pct": _mfe_mae_pct(plan.mae_premium, plan.entry_locked),
                # [2026-09-16, SG request: add IV to Active Plans]
                # Frozen-at-mint reading, same fields dore_options_
                # persistence already persists for exactly this reason
                # (see DoreOptionsPlan's ce_iv_at_mint/pe_iv_at_mint
                # field comments) — this is "what IV was when DORE
                # minted this plan," not a live re-fetch, matching
                # last_premium's own "last known, not live" convention
                # a few lines above (an extra live IV fetch per open
                # plan has the same fetch-budget concern
                # active_plan_rows' own docstring already raises for
                # current_premium).
                "ce_iv_at_mint": plan.ce_iv_at_mint,
                "pe_iv_at_mint": plan.pe_iv_at_mint,
                "iv_skew_at_mint": plan.iv_skew_at_mint,
                "gamma_blast_level_at_mint": plan.gamma_blast_level_at_mint,
                "gamma_blast_score_at_mint": plan.gamma_blast_score_at_mint,
                "gamma_blast_risk_at_mint": plan.gamma_blast_risk_at_mint,
                "pcr_at_mint": plan.pcr_at_mint,
                "zone_pcr_at_mint": plan.zone_pcr_at_mint,
                "expected_move_at_mint": plan.expected_move_at_mint,
                "expected_move_pct_at_mint": plan.expected_move_pct_at_mint,
                "greeks_theta_at_mint": plan.greeks_theta_at_mint,
                "greeks_gamma_at_mint": plan.greeks_gamma_at_mint,
                "greeks_fav_pct_at_mint": plan.greeks_fav_pct_at_mint,
                "greeks_method_at_mint": plan.greeks_method_at_mint,
                "greeks_reliable_at_mint": plan.greeks_reliable_at_mint,
                "greeks_theta_verified_at_mint": plan.greeks_theta_verified_at_mint,
                "expected_price_at_mint": plan.expected_price_at_mint,
                "delta_at_entry": plan.delta_at_entry,
                "gamma_at_entry": plan.gamma_at_entry,
                "theta_at_entry": plan.theta_at_entry,
                "vega_at_entry": plan.vega_at_entry,
                "iv_at_entry": plan.iv_at_entry,
                "greeks_entry_at": plan.greeks_entry_at or "",
                "greeks_entry_check": plan.greeks_entry_check or "",
                "greeks_delta_at_mint": plan.greeks_delta_at_mint,
                "greeks_vega_at_mint": plan.greeks_vega_at_mint,
                "greeks_iv_at_mint": plan.greeks_iv_at_mint,
                "live_delta": plan.live_delta,
                "live_gamma": plan.live_gamma,
                "live_theta": plan.live_theta,
                "live_vega": plan.live_vega,
                "live_iv": plan.live_iv,
                "live_greeks_at": plan.live_greeks_at,
                "last_seen_at": plan.last_seen_at,
                "created_date": plan.created_date,
                "plan_age_days": days_active,
                "plan_status_label": _label,
                "plan_id": plan.plan_id,
                "contract_key": plan.contract_key,
                "is_inactive": bool(_inactive),
                "inactive_reason": _inactive,
            })
        except Exception:
            logger.exception("[dore_options_persistence] active_plan_rows failed for one plan — skipped")
    # Newest-locked first.
    rows.sort(key=lambda r: r.get("created_date") or "", reverse=True)
    return rows
