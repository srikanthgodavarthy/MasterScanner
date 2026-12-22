#!/usr/bin/env python3
"""
scripts/compare_dore_greeks_regression.py -- did the DORE Greeks refinement change how MasterScanner decides?

Runs the SAME deterministic fixtures through two checkouts of this repository, a BASELINE (before the live-Greeks
work) and a CURRENT one, and compares everything the production path produces. Differences are sorted into

  EXPECTED   diagnostics: the Greeks payload and what is derived from it (see EXPECTED_DIAGNOSTIC below)
  OPT-IN     paths that are off by default (Greeks gate): reported in full, not a failure unless --strict-optin
  UNEXPECTED anything else. Any one of these fails the run.

Nothing is ignored silently: every difference is counted and written to the JSON report (--out); the console
prints every UNEXPECTED / OPT-IN difference, and the EXPECTED ones per rule (all of them with --verbose).

Usage (from the repo root; needs git and the repo's Python requirements, no network, no Upstox, no database):

    python scripts/compare_dore_greeks_regression.py                  # baseline = parent of the first Greeks commit,
                                                                      # current  = HEAD
    python scripts/compare_dore_greeks_regression.py --current WORKTREE   # compare uncommitted edits
    python scripts/compare_dore_greeks_regression.py --baseline <ref> --current <ref> --out report.json -v

Exit status: 0 = no unexpected differences, 1 = unexpected differences, 2 = harness error (bad ref, a driver
crashed, or the fixtures were not deterministic).

How to read the output
  Baseline / current   the two commits compared (full hash in --out). For this repository the default baseline is
                       the parent of the commit whose subject contains "live Greeks validation, freshness monitor"
                       (the first Greeks commit); the script verifies that against `git log` and refuses to guess.
  comparisons          every flattened field of every fixture result that was compared (plans, strikes, exits,
                       confidence, stages, eligibility, rankings, CV4 scores, settings defaults, ...).
  Paths exercised      counters for what the fixtures reached in each tree. A PASS only vouches for non-zero rows;
                       a required row at zero stops the run (exit 2) unless --allow-coverage-gaps.
  UNEXPECTED           a difference outside the diagnostic rules above: a production decision, a default, a ranking,
                       or a field this script has not been told about. Each one fails the run; investigate it, and
                       only if it is a deliberate, reviewed change add a rule with its reason.
  OPT-IN               a difference that only appears with a non-default setting (the Greeks gate).
  EXPECTED             Greeks payload keys and the stored observation columns. They are counted per rule; -v prints
                       every one, --out writes every one. Added keys are new diagnostics; changed values are listed.
  RESULT: PASS         no UNEXPECTED difference and every required path exercised.

How it stays reproducible
  * Each tree is exported with `git archive` (or used in place for WORKTREE) and run in its own subprocess, so
    the two versions never share imports.
  * Inputs are synthetic and seeded (SEED); option chains are priced with Black-Scholes (r = 0) so premiums and
    Greeks are mutually consistent; a handful of deliberately bad chains cover the rejection paths.
  * The clock is frozen (FROZEN_NOW) in the modules that read it; expiries are absolute dates derived from it.
  * Sockets are blocked in the driver: an accidental network call fails the run instead of hiding.
  * The CURRENT driver is run twice and the two outputs must be identical, otherwise the run aborts (exit 2).
  * The settings are the code defaults of each tree (and two named non-default variants, below); the default
    values of every setting both trees have are compared too.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import enum
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SEED = 20261221
FROZEN_NOW = _dt.datetime(2026, 12, 21, 4, 30, tzinfo=_dt.timezone.utc)      # 10:00 IST on a Monday
FIRST_GREEKS_COMMIT_SUBJECT = "live Greeks validation, freshness monitor"     # f143bf9: first commit of the Greeks work


# ══════════════════════════════════════════════════════════════════════════════
#  1. FIXTURES (pure; imported by the driver inside each tree, so only stdlib here)
# ══════════════════════════════════════════════════════════════════════════════
def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def bs_row(S, K, T, vol, cp):
    """price, delta, gamma, theta per calendar day, vega per vol point (r = 0)."""
    d1 = (math.log(S / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    price = S * _norm_cdf(d1) - K * _norm_cdf(d2) if cp == "C" else K * _norm_cdf(-d2) - S * _norm_cdf(-d1)
    delta = _norm_cdf(d1) if cp == "C" else _norm_cdf(d1) - 1
    gamma = _norm_pdf(d1) / (S * vol * math.sqrt(T))
    theta = -(S * _norm_pdf(d1) * vol) / (2 * math.sqrt(T)) / 365.0
    vega = S * _norm_pdf(d1) * math.sqrt(T) / 100.0
    return price, delta, gamma, theta, vega


GREEKS_MODES = ("valid", "valid", "valid", "none", "bad_theta", "bad_delta", "partial", "nan_gamma", "wrong_units")


def build_cases(n: int = 54):
    rng = random.Random(SEED)
    cases = []
    for i in range(n):
        price = rng.choice([180.0, 850.0, 2450.0, 4000.0])
        cases.append({
            "id": f"c{i:02d}", "symbol": rng.choice(["TESTCO", "ALPHA", "BETA", "GAMMA"]) + str(i % 7),
            "bullish": i % 2 == 0, "price": price, "dte": rng.choice([1, 3, 5, 8, 14, 25]),
            "iv": rng.choice([0.18, 0.24, 0.32, 0.45]), "greeks_mode": GREEKS_MODES[i % len(GREEKS_MODES)],
            "conviction": rng.choice([92, 85, 70, 40]), "entry_quality": rng.choice([90, 78, 55]),
            "liquid": rng.random() > 0.12, "adx": rng.choice([18, 27, 35, 48]),
            "drift": rng.choice([0.004, 0.008, 0.012]), "regime": rng.choice(["bullish", "bearish", "neutral"]),
            "iv_rank": rng.choice([None, 20.0, 60.0, 93.0]),
        })
    return cases


def build_inputs(case, frozen_date):
    """(scan_row, closes, option_data, expiry) for one case. Pure and seeded by the case itself."""
    price, dte, iv, mode = case["price"], case["dte"], case["iv"], case["greeks_mode"]
    rng = random.Random(f"{SEED}-{case['id']}")
    drift = case["drift"] * (1 if case["bullish"] else -1)
    closes = [100.0 * (1 + drift) ** k * (1 + rng.uniform(-0.002, 0.002)) for k in range(60)]
    scale = price / closes[-1]
    closes = [c * scale for c in closes]
    spot = closes[-1]
    expiry = (frozen_date + _dt.timedelta(days=dte)).isoformat()
    interval = 5.0 if spot < 500 else 10.0 if spot < 1500 else 50.0 if spot < 3000 else 100.0
    base = round(spot / interval) * interval
    T = max(dte, 1) / 365.0
    strikes = {}
    for k in range(-14, 15):
        K = float(base + k * interval)
        if K <= 0:
            continue
        cp_, dc, gc, tc, vc = bs_row(spot, K, T, iv, "C")
        pp_, dp, gp, tp, vp = bs_row(spot, K, T, iv, "P")
        oi = 600_000 if case["liquid"] else 40
        row = {"ce_premium": round(max(cp_, 0.05), 2), "pe_premium": round(max(pp_, 0.05), 2),
               "ce_oi": oi, "pe_oi": oi, "ce_close": round(max(cp_, 0.05), 2), "pe_close": round(max(pp_, 0.05), 2)}
        if mode != "none":
            g = {"ce_delta": dc, "ce_gamma": gc, "ce_theta": tc, "ce_vega": vc, "ce_iv": iv * 100,
                 "pe_delta": dp, "pe_gamma": gp, "pe_theta": tp, "pe_vega": vp, "pe_iv": iv * 100 + 1.0}
            if mode == "bad_theta":
                g["ce_theta"], g["pe_theta"] = abs(tc), abs(tp)
            elif mode == "bad_delta":
                g["ce_delta"], g["pe_delta"] = -dc, -dp
            elif mode == "partial":
                g.pop("ce_gamma"), g.pop("pe_vega")
            elif mode == "nan_gamma":
                g["ce_gamma"] = g["pe_gamma"] = float("nan")
            elif mode == "wrong_units":
                g["ce_theta"], g["pe_theta"] = tc * 365.0, tp * 365.0
            row.update(g)
        strikes[K] = row
    option_data = {"expiry": expiry, "strike_interval": interval, "strike_premiums": strikes,
                   "total_ce_oi": 9_000_000, "total_pe_oi": 9_000_000, "pcr": 1.1,
                   "ce_wall_strike": base + 8 * interval, "pe_wall_strike": base - 8 * interval}
    bull = case["bullish"]
    scan_row = {"Stock": case["symbol"], "CV1_Conviction": case["conviction"], "CV1_EntryQuality": case["entry_quality"],
                "EntryRef": spot, "T2": spot * (1.08 if bull else 0.92), "ATR": spot * 0.02, "TrendPhase": "ESTABLISHED",
                "_rsi": 66 if bull else 34, "_vol_ratio": 1.9, "_trend_up": bull, "_trend_down": not bull,
                "_ema_alignment": True, "_above_cloud": bull, "_trend_structure": True, "PivotDist": 1.0,
                "EMA20Dist": 3.0, "MoveSince": 2.0, "BarsSince": 2, "TrendAge": 25,
                "EMA Slope": 0.8 if bull else -0.8, "RScomp": 12.0 if bull else -12.0, "ADX": case["adx"]}
    return scan_row, closes, option_data, expiry


# ══════════════════════════════════════════════════════════════════════════════
#  2. DRIVER (runs inside ONE tree; prints a JSON document on stdout)
# ══════════════════════════════════════════════════════════════════════════════
def jsonable(x, _depth=0):
    if _depth > 12:
        return "<depth>"
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return "NaN" if x != x else ("Infinity" if x == math.inf else "-Infinity" if x == -math.inf else x)
    if isinstance(x, enum.Enum):
        return jsonable(x.value, _depth + 1)
    if isinstance(x, (_dt.datetime, _dt.date)):
        return x.isoformat()
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: jsonable(getattr(x, f.name), _depth + 1) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): jsonable(v, _depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, _depth + 1) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(jsonable(v, _depth + 1) for v in x)
    if hasattr(x, "item"):                       # numpy scalar
        try:
            return jsonable(x.item(), _depth + 1)
        except Exception:
            pass
    return f"<{type(x).__name__}>"


def run_driver() -> dict:
    import socket
    import inspect

    def _blocked(*a, **k):
        raise RuntimeError("network access is blocked in the regression driver")

    socket.socket.connect = _blocked                                  # type: ignore[assignment]
    socket.create_connection = _blocked                               # type: ignore[assignment]
    for var in list(os.environ):
        if var.startswith(("UPSTOX", "NEON", "SUPABASE", "DATABASE")):
            os.environ.pop(var)
    sys.path.insert(0, os.getcwd())

    import warnings
    warnings.filterwarnings("ignore")
    import importlib
    for mod in ("utils.nse_calendar", "utils.time_utils", "utils.dore_options_engine", "utils.dore_options_persistence",
                "utils.conviction_score_v1", "utils.scoring_core", "utils.greeks_monitor"):
        try:
            importlib.import_module(mod)
        except ImportError:
            pass                                                      # a module the older tree does not have
    import utils.dore_options_engine as E
    import utils.dore_options_persistence as P

    # Frozen clock: every utils module that holds the real datetime / date class gets a frozen one, so activation
    # (late-entry cutoff, rollover window, 'today') cannot depend on when the harness is run.
    class _FrozenDT(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return FROZEN_NOW.astimezone(tz) if tz is not None else FROZEN_NOW.replace(tzinfo=None)

        @classmethod
        def utcnow(cls):
            return FROZEN_NOW.replace(tzinfo=None)

    class _FrozenDate(_dt.date):
        @classmethod
        def today(cls):
            return FROZEN_NOW.date()

    for name, m in list(sys.modules.items()):
        if name.startswith("utils.") and m is not None:
            if getattr(m, "datetime", None) is _dt.datetime:
                m.datetime = _FrozenDT
            if getattr(m, "date", None) is _dt.date:
                m.date = _FrozenDate
    P._today_str = lambda: "2026-12-21"
    frozen_date = _dt.date(2026, 12, 21)

    out = {"meta": {"python": sys.version.split()[0], "tree": os.getcwd()}}

    # ── settings: defaults of every field, plus the two named variants ──
    fields = {f.name for f in dataclasses.fields(E.DoreOptionsSettings)}
    out["settings_defaults"] = jsonable(dataclasses.asdict(E.DoreOptionsSettings()))
    variants = {"default": {}}
    # Non-default settings, identical in both trees. The *_loose / *_strict thresholds are chosen so that the
    # opt-in paths actually bite on the fixtures; the coverage section reports whether they did.
    if "enable_delta_scaled_exits" in fields:
        variants["delta_exits_on"] = {"enable_delta_scaled_exits": True}
        variants["delta_exits_loose"] = {"enable_delta_scaled_exits": True, "delta_exit_min_abs_delta": 0.2,
                                         "delta_exit_reference_leverage": 60.0}
    if "enable_greeks_gate" in fields:
        variants["greeks_gate_on"] = {"enable_greeks_gate": True}
        variants["greeks_gate_strict"] = {"enable_greeks_gate": True, "greeks_gate_max_be_sigma": 0.45,
                                          "greeks_gate_max_t1_sigma": 1.0}
    out["meta"]["variants"] = {k: v for k, v in variants.items()}

    cases = build_cases()
    sig = inspect.signature(E.compute_dore_trade_plan).parameters
    out["meta"]["plan_kwargs_used"] = sorted(k for k in ("settings", "symbol", "market_regime", "iv", "calendar_dte", "dte") if k in sig)

    # ── CV4 scores and ranking (same inputs in both trees) ──
    out["cv4"] = _cv4_block(cases)

    # ── trade plans, per settings variant ──
    plans_out, plan_objs = {}, {}
    for vname, kw in variants.items():
        settings = E.DoreOptionsSettings(**kw)
        recs, objs = {}, []
        for c in cases:
            scan_row, closes, option_data, expiry = build_inputs(c, frozen_date)
            args = dict(settings=settings, symbol=c["symbol"], market_regime=c["regime"])
            if "calendar_dte" in sig:
                args["calendar_dte"] = c["dte"]
            if c["iv_rank"] is not None and "iv" in sig:
                args["iv"] = E.IVContext(iv_rank=c["iv_rank"], iv_percentile=c["iv_rank"])
            try:
                res = E.compute_dore_trade_plan(scan_row, closes, option_data, c["dte"], **args)
            except Exception as exc:                                    # an exception IS a result
                recs[c["id"]] = {"type": "exception", "error": f"{type(exc).__name__}: {exc}"}
                continue
            if isinstance(res, E.DoreRejection):
                recs[c["id"]] = {"type": "rejection", "rejection": jsonable(res)}
            elif res is None:
                recs[c["id"]] = {"type": "none"}
            else:
                recs[c["id"]] = {"type": "plan", "plan": jsonable(res.to_dict())}
                objs.append((c, res))
        plans_out[vname] = recs
        plan_objs[vname] = objs
    out["plans"] = plans_out

    # ── ranking of the plans that were produced ──
    out["ranking"] = {}
    for vname, objs in plan_objs.items():
        try:
            ranked = E.rank_recommendations([p for _, p in objs])
            out["ranking"][vname] = [f"{p.symbol}|{p.direction}|{getattr(p.primary, 'strike', None)}" for p in ranked]
        except Exception as exc:
            out["ranking"][vname] = f"exception: {type(exc).__name__}: {exc}"

    # ── plan stages / activation: three persistence cycles over the default variant's plans ──
    out["stages"] = _stage_block(P, [p for _, p in plan_objs["default"]], frozen_date)

    # ── activation eligibility grid ──
    grid = {}
    for sym in ("TCS", "RELIANCE", "NIFTY", "BANKNIFTY"):
        for conf in (None, float("nan"), 60.0, 74.9, 75.0, 90.0):
            for structure in (None, "DEBIT_SPREAD"):
                grid[f"{sym}|{conf}|{structure}"] = jsonable(P.activation_eligibility(sym, conf, structure=structure))
    out["activation_eligibility"] = grid

    # ── delta-scaled exit factor ──
    de = {}
    for enabled in (False, True):
        s = E.DoreOptionsSettings(**({"enable_delta_scaled_exits": enabled} if "enable_delta_scaled_exits" in fields else {}))
        for prem in (None, 0.0, 12.0, 45.0, 160.0):
            for spot in (0.0, 850.0, 4000.0):
                for dlt in (None, 0.05, 0.2, 0.35, 0.5, 0.8):
                    de[f"{enabled}|{prem}|{spot}|{dlt}"] = jsonable(E._delta_exit_scale(prem, spot, dlt, s))
    out["delta_exit_scale"] = de

    # ── live-Greeks read as stored on the plan row (the persistence reader) ──
    out["live_read"] = _live_read_block(P)

    # ── Greeks evaluator / validity check on curated quotes ──
    out["greeks_check"] = _greeks_check_block(E)

    # ── current-only reachability helpers (absent in the baseline: reported, not compared) ──
    out["reach_current_only"] = _reach_block(E)
    out["exercised"] = _exercised(out)
    return out


def _exercised(out) -> dict:
    """Counters showing which paths the fixtures actually reached in this tree (so a PASS cannot be vacuous)."""
    P = out["plans"]
    dflt = P["default"]
    plans = [k for k, v in dflt.items() if v["type"] == "plan"]
    greeks = lambda k: dflt[k]["plan"].get("greeks") or {}
    ex = {"plans_built": len(plans), "rejections": sum(1 for v in dflt.values() if v["type"] == "rejection"),
          "plans_with_ok_greeks": sum(1 for k in plans if greeks(k).get("ok") is True),
          "plans_with_rejected_greeks": sum(1 for k in plans if greeks(k).get("ok") is False),
          "plans_without_greeks": sum(1 for k in plans if not greeks(k))}
    for vname, recs in P.items():
        if vname.startswith("delta_exits"):
            ex[f"{vname}: plans whose exits changed vs default"] = sum(
                1 for k in plans if recs.get(k, {}).get("type") == "plan"
                and any(recs[k]["plan"].get(f) != dflt[k]["plan"].get(f) for f in ("stop_loss", "target1", "target2")))
        if vname.startswith("greeks_gate"):
            ex[f"{vname}: plans rejected by the gate"] = sum(1 for k in plans if recs.get(k, {}).get("type") == "rejection")
    statuses = {}
    for cyc, v in out["stages"].items():
        for u in v.get("updated", []) if isinstance(v, dict) else []:
            statuses[u.get("status")] = statuses.get(u.get("status"), 0) + 1
    ex["stage statuses reached"] = dict(sorted(statuses.items(), key=lambda kv: str(kv[0])))
    ex["plans activated (entry_locked set)"] = sum(
        1 for v in out["stages"].values() if isinstance(v, dict) for u in v.get("updated", []) if u.get("entry_locked"))
    ex["plans closed by the stop"] = sum(
        1 for v in out["stages"].values() if isinstance(v, dict) for u in v.get("updated", []) if u.get("status") == "CLOSED")
    lr = out["live_read"]
    ex["live reads accepted / rejected"] = [sum(1 for v in lr.values() if isinstance(v, dict) and not v.get("check")),
                                            sum(1 for v in lr.values() if isinstance(v, dict) and v.get("check"))]
    ex["cv4 cases"] = len(out["cv4"]["scores"])
    ex["ranked plans"] = len(out["ranking"].get("default", []))
    return ex


def _cv4_block(cases):
    from utils.conviction_score_v1 import compute_conviction_v4
    from utils.scoring_core import BarResult
    rng = random.Random(SEED + 1)
    recs, composites = {}, []
    for i in range(80):
        r = BarResult()
        for k, v in dict(trend_up=rng.random() > 0.4, trend_down=rng.random() > 0.7, t4_downtrend=rng.random() > 0.8,
                         ema_alignment=rng.random() > 0.3, above_cloud=rng.random() > 0.4,
                         price_above_ema50=rng.random() > 0.4, ema50_slope_accel=rng.uniform(-2, 2),
                         adx_rising=rng.random() > 0.5, adx_val=rng.uniform(10, 50), mom3=rng.uniform(-10, 12),
                         mom6=rng.uniform(-15, 20), rs_momentum=rng.uniform(-0.05, 0.08), rs_composite=rng.uniform(-0.15, 0.2),
                         rs_consistency=rng.uniform(0, 1), vol_ratio=rng.uniform(0.5, 3), ema9_bullish=rng.random() > 0.4,
                         price_above_ema9=rng.random() > 0.4, cci_momentum_break=rng.random() > 0.7,
                         trend_age_bars=rng.randint(3, 60)).items():
            if hasattr(r, k):
                setattr(r, k, v)
        for th in ("BULLISH", "BEARISH"):
            c = compute_conviction_v4(r, thesis_direction=th)
            recs[f"b{i:02d}|{th}"] = jsonable(c)
            if th == "BULLISH":
                composites.append((f"b{i:02d}", c.composite))
    ranking = [k for k, _ in sorted(composites, key=lambda kv: (-kv[1], kv[0]))]
    return {"scores": recs, "ranking": ranking}


def _stage_block(P, plans, frozen_date):
    """Four persistence cycles over the default variant's plans: mint, premium in the entry zone with the underlying
    confirming its EMA9 (activation), the same plan still active at a higher premium, and a premium below the
    stop. Each active cycle also carries a live Greeks read, some of them deliberately bad."""
    GOOD = {"delta": 0.45, "gamma": 0.004, "theta": -0.8, "vega": 0.9, "iv": 26.0}
    BAD = [None, {}, dict(GOOD, delta=-0.45), dict(GOOD, vega=float("nan")), dict(GOOD, iv=None), dict(GOOD, gamma="abc")]

    class View:
        """What dore_live_state hands the persistence layer: the plan plus a live quote and a live Greeks read."""
        def __init__(self, plan, premium, spot, greeks):
            object.__setattr__(self, "_p", plan)
            object.__setattr__(self, "current_premium", premium)
            object.__setattr__(self, "_spot", spot)
            object.__setattr__(self, "_g", greeks)

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_p"), name)

        def to_dict(self):
            d = object.__getattribute__(self, "_p").to_dict()
            d["current_premium"] = self.current_premium
            d["live_underlying_price"] = object.__getattribute__(self, "_spot")
            g = object.__getattribute__(self, "_g")
            if g is not None:
                d["live_greeks"] = g
            return d

    def zone_mid(p):
        z = getattr(p, "entry_zone", None)
        try:
            return (z[0] + z[1]) / 2.0
        except Exception:
            return getattr(p, "current_premium", None)

    def confirming_spot(p, factor):
        d = p.to_dict()
        ema9 = d.get("activation_ema9")
        if ema9 is None:
            return d.get("current_price")
        return ema9 * (1.0 + factor if d.get("direction") == "CE" else 1.0 - factor)

    result, existing = {}, {}
    plan_cycles = (("mint", 0.0, 1.0, False), ("activate", 0.012, 1.0, True), ("hold", 0.02, 1.25, True),
                   ("stop_out", 0.012, 0.35, True))
    for cycle, spot_factor, prem_mult, with_live in plan_cycles:
        views = []
        for i, p in enumerate(plans):
            pr = zone_mid(p)
            g = None
            if with_live:
                g = BAD[(i - 1) % len(BAD)] if i % 3 == 1 else dict(GOOD, delta=GOOD["delta"] * (1 if getattr(p, "direction", "CE") == "CE" else -1))
            views.append(View(p, (pr * prem_mult) if pr else pr, confirming_spot(p, spot_factor), g))
        try:
            rows, updated = P.enrich_trade_plans_with_persistence(views, existing)
        except Exception as exc:
            result[cycle] = {"exception": f"{type(exc).__name__}: {exc}"}
            continue
        result[cycle] = {"rows": [jsonable(r) for r in rows], "updated": [jsonable(u.to_db_dict()) for u in updated]}
        existing = {u.contract_key: u for u in updated if u.is_open()}
    return result


def _live_read_block(P):
    good = {"delta": 0.45, "gamma": 0.004, "theta": -3.2, "vega": 1.9, "iv": 24.0}
    variants = {
        "good": good, "missing": None, "empty": {}, "delta_none": dict(good, delta=None),
        "gamma_str": dict(good, gamma="abc"), "vega_nan": dict(good, vega=float("nan")),
        "vega_inf": dict(good, vega=float("inf")), "iv_none": dict(good, iv=None), "iv_out_of_range": dict(good, iv=250.0),
        "iv_zero": dict(good, iv=0.0), "wrong_sign": dict(good, delta=-0.45), "theta_pos": dict(good, theta=0.5),
        "theta_over_premium": dict(good, theta=-90.0), "gamma_neg": dict(good, gamma=-0.1), "delta_tiny": dict(good, delta=0.004),
        "bool_vega": dict(good, vega=True),
    }
    out = {}
    for name, g in variants.items():
        for direction, premium in (("CE", 40.0), ("PE", 40.0), ("CE", None)):
            r = g if g is None else (dict(g, delta=-abs(g["delta"])) if direction == "PE" and g.get("delta") not in (None,) and isinstance(g.get("delta"), float) and name == "good" else g)
            try:
                out[f"{name}|{direction}|{premium}"] = jsonable(P._read_live_greeks({"live_greeks": r}, direction, premium))
            except Exception as exc:
                out[f"{name}|{direction}|{premium}"] = f"exception: {type(exc).__name__}"
    return out


def _greeks_check_block(E):
    out = {}
    cases = [
        ("ok_ce", E.GreeksQuote(0.4, 0.02, -0.8, 0.5, 30.0), "CE", 5.0), ("ok_pe", E.GreeksQuote(-0.4, 0.02, -0.8, 0.5, 30.0), "PE", 5.0),
        ("wrong_sign", E.GreeksQuote(-0.4, 0.02, -0.8, 0.5), "CE", 5.0), ("delta_range", E.GreeksQuote(1.4, 0.02, -0.8, 0.5), "CE", 5.0),
        ("incomplete", E.GreeksQuote(None, 0.02, -0.8, 0.5), "CE", 5.0), ("theta_pos", E.GreeksQuote(0.4, 0.02, 0.8, 0.5), "CE", 5.0),
        ("theta_big", E.GreeksQuote(0.4, 0.02, -9.0, 0.5), "CE", 5.0), ("gamma_neg", E.GreeksQuote(0.4, -0.02, -0.8, 0.5), "CE", 5.0),
        ("nan", E.GreeksQuote(float("nan"), 0.02, -0.8, 0.5), "CE", 5.0),
    ]
    for name, q, d, prem in cases:
        out[name] = {"check": jsonable(q.check(d, prem)), "has_any": q.has_any}
    return out


def _reach_block(E):
    """Current-only: IV-adjusted reachability. Absent in the baseline, so this is information, not a comparison."""
    if not hasattr(E, "iv_sensitivity"):
        return {"available": False}
    res = {"available": True}
    for dte, iv in ((5, 0.24), (14, 0.32)):
        S, K = 4000.0, 4080.0
        p, d, g, th, v = bs_row(S, K, dte / 365.0, iv, "C")
        q = E.GreeksQuote(delta=d, gamma=g, theta=th, vega=v, iv=iv * 100)
        try:
            res[f"dte{dte}"] = jsonable(E.iv_sensitivity(p, q, strike=K, spot=S, dir_="CE", sigma_daily=S * 0.015, hold_days=2.0,
                                                           t1=K * 1.02, t2=K * 1.04, settings=E.DoreOptionsSettings()))
        except Exception as exc:
            res[f"dte{dte}"] = f"not evaluated here: {type(exc).__name__}: {exc}"
    return res


# ══════════════════════════════════════════════════════════════════════════════
#  3. TREE MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════
def git(*args, cwd=REPO, check=True) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def resolve_ref(ref: str) -> tuple[str, str]:
    full = git("rev-parse", "--verify", f"{ref}^{{commit}}")
    return full, git("log", "-1", "--format=%s", full)


def default_baseline() -> tuple[str, str]:
    """Parent of the first commit whose subject names the Greeks work. Verified against the repository history;
    refuses to guess if the commit cannot be found."""
    hit = git("log", "--reverse", "--format=%H", f"--grep={FIRST_GREEKS_COMMIT_SUBJECT}", "HEAD", check=False).splitlines()
    if not hit:
        raise RuntimeError(f"no commit with {FIRST_GREEKS_COMMIT_SUBJECT!r} in its subject was found in this history; pass --baseline <ref>")
    parent = git("rev-parse", "--verify", f"{hit[0]}^")
    return resolve_ref(parent)


def export_tree(ref: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    arc = subprocess.run(["git", "archive", ref, "--", ".", ":(exclude)backtests"], cwd=REPO, capture_output=True)
    if arc.returncode != 0:
        raise RuntimeError(f"git archive {ref} failed: {arc.stderr.decode().strip()}")
    t = subprocess.run(["tar", "-x", "-C", str(dest)], input=arc.stdout, capture_output=True)
    if t.returncode != 0:
        raise RuntimeError(f"tar failed: {t.stderr.decode().strip()}")
    return dest


def run_tree(tree: Path, label: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UPSTOX", "NEON", "SUPABASE", "DATABASE"))}
    env.update(PYTHONHASHSEED="0", TZ="UTC", PYTHONPATH=str(tree), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "compare_dore_greeks_regression.py"), "--driver"],
                       cwd=tree, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"driver failed for {label}:\n{r.stderr[-2500:]}")
    try:
        return json.loads(r.stdout[r.stdout.index("\n@@JSON@@") + 9:])
    except Exception as exc:
        raise RuntimeError(f"driver output for {label} was not readable ({exc}):\n{r.stdout[-800:]}")


# ══════════════════════════════════════════════════════════════════════════════
#  4. COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
# A difference is EXPECTED only if its path matches a rule here, and every rule says why. Anything else is a
# difference in a production decision field, or a field this harness has never been told about: UNEXPECTED.
EXPECTED_DIAGNOSTIC = [
    (r"^plans/[^/]+/[^/]+/plan/greeks(/|$)", "plan-level Greeks read (observation only)"),
    (r"^plans/[^/]+/[^/]+/plan/(primary|conservative|aggressive)/greeks(/|$)", "per-candidate Greeks read (observation only)"),
    (r"^plans/[^/]+/[^/]+/plan/gamma_blast(/|$)", "gamma-blast read, derived from the Greeks read"),
    (r"^stages/[^/]+/(rows|updated)/\d+/(greeks|gamma_blast)(/|$)", "Greeks payload carried on the plan row"),
    (r"^stages/[^/]+/rows/\d+/(primary|conservative|aggressive)/greeks(/|$)", "per-candidate Greeks on the plan row"),
    (r"^stages/[^/]+/updated/\d+/(live_delta|live_gamma|live_theta|live_vega|live_iv|live_greeks_at|delta_at_entry|gamma_at_entry|theta_at_entry|vega_at_entry|iv_at_entry|greeks_entry_at|greeks_entry_check)$",
     "stored live / entry Greeks columns (observation only)"),
    (r"^live_read/", "live-Greeks reader validation (stored observation columns only; never read by a decision)"),
    (r"^greeks_check/", "Greeks validity check on curated quotes"),
]
# New settings fields that are diagnostics-only by name. A new field outside this list is reported UNEXPECTED
# so that a new production default cannot arrive unnoticed.
EXPECTED_NEW_SETTINGS = re.compile(r"greeks|delta_exit_(?!min_abs_delta|reference|min_scale)|reach|stale|fresh|monitor|diagnostic", re.I)
OPT_IN = [
    (r"^plans/greeks_gate_[a-z]+/", "Greeks reachability gate (enable_greeks_gate, default False): opt-in path"),
    (r"^ranking/greeks_gate_[a-z]+", "ranking under the opt-in Greeks gate"),
]
# plan 'reasons' lines that are diagnostics narration (matched on text, after the path rules)
DIAGNOSTIC_REASON = re.compile(r"^(Gamma blast|Greeks\b|Greeks:|Reachability)", re.I)


def flatten(x, path="", out=None):
    out = {} if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            flatten(v, f"{path}/{k}" if path else str(k), out)
        if not x:
            out[path] = {}
    elif isinstance(x, list):
        if path.endswith("/reasons") and all(isinstance(i, str) for i in x):
            out[path + "[production]"] = [i for i in x if not DIAGNOSTIC_REASON.match(i)]
            out[path + "[diagnostic]"] = [i for i in x if DIAGNOSTIC_REASON.match(i)]
        else:
            for i, v in enumerate(x):
                flatten(v, f"{path}/{i}", out)
            if not x:
                out[path] = []
    else:
        out[path] = x
    return out


_MISSING = "<absent>"


def classify(path: str, base_present: bool, cur_present: bool) -> tuple[str, str]:
    # Diagnostic fields first, with the settings-variant name normalised, so that under an opt-in variant only
    # genuine decision differences (a plan accepted vs rejected, a changed exit) land in the OPT-IN bucket.
    norm = re.sub(r"^plans/[a-z_]+/", "plans/<variant>/", path)
    if path.endswith("[diagnostic]"):
        return "EXPECTED", "plan reasons narrating the Greeks read"
    for rx, why in EXPECTED_DIAGNOSTIC:
        if re.search(rx, norm):
            return "EXPECTED", why
    for rx, why in OPT_IN:
        if re.search(rx, path):
            return "OPT-IN", why
    return "UNEXPECTED", "production decision field (or one this harness has not been told about)"


def compare(base: dict, cur: dict) -> dict:
    diffs, compared = [], 0
    bf, cf = flatten({k: v for k, v in base.items() if k not in ("meta", "reach_current_only", "exercised")}), \
        flatten({k: v for k, v in cur.items() if k not in ("meta", "reach_current_only", "exercised")})
    for path in sorted(set(bf) | set(cf)):
        if path.startswith("settings_defaults/"):
            continue
        b, c = bf.get(path, _MISSING), cf.get(path, _MISSING)
        compared += 1
        if b == c:
            continue
        cls, why = classify(path, path in bf, path in cf)
        diffs.append({"path": path, "baseline": b, "current": c, "class": cls, "why": why})
    # settings: every field both trees have must keep its default; new fields must look like diagnostics
    bs, cs = base["settings_defaults"], cur["settings_defaults"]
    for name in sorted(set(bs) | set(cs)):
        compared += 1
        if name in bs and name in cs:
            if bs[name] != cs[name]:
                diffs.append({"path": f"settings_defaults/{name}", "baseline": bs[name], "current": cs[name],
                              "class": "UNEXPECTED", "why": "a production default changed"})
        elif name in cs:
            ok = bool(EXPECTED_NEW_SETTINGS.search(name))
            diffs.append({"path": f"settings_defaults/{name}", "baseline": _MISSING, "current": cs[name],
                          "class": "EXPECTED" if ok else "UNEXPECTED",
                          "why": "new diagnostics setting" if ok else "a new setting outside the diagnostics naming rule"})
        else:
            diffs.append({"path": f"settings_defaults/{name}", "baseline": bs[name], "current": _MISSING,
                          "class": "UNEXPECTED", "why": "a setting was removed"})
    return {"compared": compared, "diffs": diffs}


# ══════════════════════════════════════════════════════════════════════════════
#  5. REPORT
# ══════════════════════════════════════════════════════════════════════════════
def _short(v, n=110):
    s = json.dumps(v, sort_keys=True, default=str)
    return s if len(s) <= n else s[: n - 1] + "…"


def summarise(base, cur, result):
    n_cases = len(build_cases())
    plans = cur["plans"]["default"]
    kinds = {}
    for r in plans.values():
        kinds[r["type"]] = kinds.get(r["type"], 0) + 1
    return {"input_cases": n_cases, "variants": sorted(cur["plans"]), "default_outcomes_current": kinds,
            "default_outcomes_baseline": _count_types(base["plans"]["default"])}


def _count_types(recs):
    out = {}
    for r in recs.values():
        out[r["type"]] = out.get(r["type"], 0) + 1
    return out


REQUIRED_COVERAGE = ("plans_with_ok_greeks", "plans_with_rejected_greeks", "plans activated (entry_locked set)",
                     "plans closed by the stop", "cv4 cases", "ranked plans",
                     "delta_exits_loose: plans whose exits changed vs default", "greeks_gate_strict: plans rejected by the gate")


def coverage_gaps(cur_ex: dict) -> list[str]:
    return [k for k in REQUIRED_COVERAGE if not cur_ex.get(k)]


def render(meta, summary, result, verbose, strict_optin, exercised=None) -> tuple[str, int]:
    by = {"EXPECTED": [], "OPT-IN": [], "UNEXPECTED": []}
    for d in result["diffs"]:
        by[d["class"]].append(d)
    lines = [
        "DORE Greeks regression comparison",
        f"  baseline : {meta['baseline'][0][:12]}  {meta['baseline'][1]}",
        f"  current  : {meta['current'][0]}  {meta['current'][1]}",
        f"  input cases: {summary['input_cases']} x settings variants {summary['variants']}  |  comparisons: {result['compared']}",
        f"  plan outcomes (default settings): baseline {summary['default_outcomes_baseline']}  current {summary['default_outcomes_current']}",
        f"  differences: UNEXPECTED {len(by['UNEXPECTED'])} | OPT-IN {len(by['OPT-IN'])} | EXPECTED {len(by['EXPECTED'])}",
        "",
    ]
    if exercised:
        b, c = exercised
        lines.append("Paths the fixtures exercised (baseline | current) -- a PASS only covers what is non-zero here:")
        for k in sorted(set(b) | set(c)):
            lines.append(f"  {k}: {b.get(k, 'n/a')} | {c.get(k, 'n/a')}")
        gaps = coverage_gaps(c)
        if gaps:
            lines.append("  COVERAGE GAPS (current tree never reached): " + "; ".join(gaps))
        lines.append("")
    if by["UNEXPECTED"]:
        lines.append("UNEXPECTED differences (each one fails the run):")
        for d in by["UNEXPECTED"]:
            lines.append(f"  {d['path']}\n      baseline: {_short(d['baseline'], 160)}\n      current : {_short(d['current'], 160)}\n      ({d['why']})")
        lines.append("")
    if by["OPT-IN"]:
        lines.append(f"OPT-IN path differences ({len(by['OPT-IN'])}; off by default, {'FAIL' if strict_optin else 'not a failure'} unless --strict-optin):")
        for d in by["OPT-IN"][: (None if verbose else 12)]:
            lines.append(f"  {d['path']}: {_short(d['baseline'])} -> {_short(d['current'])}")
        if not verbose and len(by["OPT-IN"]) > 12:
            lines.append(f"  ... {len(by['OPT-IN']) - 12} more (use -v or --out)")
        lines.append("")
    if by["EXPECTED"]:
        groups = {}
        for d in by["EXPECTED"]:
            groups.setdefault(d["why"], []).append(d)
        lines.append("EXPECTED diagnostic differences, by rule:")
        for why, ds in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"  {len(ds):5d}  {why}")
            for d in ds[: (None if verbose else 2)]:
                lines.append(f"           e.g. {d['path']}: {_short(d['baseline'], 70)} -> {_short(d['current'], 70)}")
        lines.append("")
    failed = bool(by["UNEXPECTED"]) or (strict_optin and bool(by["OPT-IN"]))
    lines.append("RESULT: " + ("FAIL -- unexpected differences in production decisions or defaults" if failed
                               else "PASS -- no production decision, default or ranking differs; "
                                    f"{len(by['EXPECTED'])} diagnostic and {len(by['OPT-IN'])} opt-in difference(s) listed above"))
    return "\n".join(lines), (1 if failed else 0)


# ══════════════════════════════════════════════════════════════════════════════
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", help="git ref of the pre-Greeks code (default: parent of the first Greeks commit)")
    ap.add_argument("--current", default="HEAD", help="git ref, or WORKTREE for the checkout as it is on disk (default HEAD)")
    ap.add_argument("--out", help="write the full structured report (every difference) to this JSON file")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every EXPECTED / OPT-IN difference")
    ap.add_argument("--allow-coverage-gaps", action="store_true", help="do not fail when a required path was never exercised")
    ap.add_argument("--strict-optin", action="store_true", help="treat opt-in path differences as failures too")
    ap.add_argument("--driver", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a.driver:
        doc = run_driver()
        sys.stdout.write("\n@@JSON@@" + json.dumps(doc, sort_keys=True, default=str))
        return 0

    tmp = Path(tempfile.mkdtemp(prefix="dore_greeks_regress_"))
    try:
        base_ref = resolve_ref(a.baseline) if a.baseline else default_baseline()
        if a.current == "WORKTREE":
            cur_tree, cur_meta = REPO, ("WORKTREE", "uncommitted working tree at " + git("rev-parse", "--short", "HEAD") + "+")
        else:
            cur_meta = resolve_ref(a.current)
            cur_tree = export_tree(cur_meta[0], tmp / "current")
        base_tree = export_tree(base_ref[0], tmp / "baseline")
        base = run_tree(base_tree, "baseline")
        cur = run_tree(cur_tree, "current")
        again = run_tree(cur_tree, "current (repeat)")
        if again != cur:
            fp = [p for p, (x, y) in ((p, (flatten(cur).get(p), flatten(again).get(p))) for p in set(flatten(cur)) | set(flatten(again))) if x != y][:5]
            print("HARNESS ERROR: two runs of the current tree differ, so the fixtures are not deterministic:", fp, file=sys.stderr)
            return 2
        result = compare(base, cur)
        summary = summarise(base, cur, result)
        meta = {"baseline": base_ref, "current": cur_meta}
        text, code = render(meta, summary, result, a.verbose, a.strict_optin, (base.get("exercised", {}), cur.get("exercised", {})))
        gaps = coverage_gaps(cur.get("exercised", {}))
        if gaps and code == 0 and not a.allow_coverage_gaps:
            text += "\nHARNESS ERROR: the fixtures did not reach: " + ", ".join(gaps) + " (pass --allow-coverage-gaps to accept)"
            code = 2
        print(text)
        if a.out:
            Path(a.out).write_text(json.dumps({"baseline": base_ref, "current": cur_meta, "summary": summary,
                                               "compared": result["compared"], "differences": result["diffs"],
                                               "reach_current_only": cur.get("reach_current_only"),
                                               "exercised": {"baseline": base.get("exercised"), "current": cur.get("exercised")}, "exit_code": code},
                                              indent=1, sort_keys=True, default=str))
            print(f"\nfull report: {a.out}")
        return code
    except RuntimeError as exc:
        print(f"HARNESS ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
