"""
scripts/greeks_reachability_validation.py -- how far is the LINEAR Delta/Gamma/Theta/Vega estimate from FULL
Black-Scholes repricing, and where does the constant-vega assumption stop being safe?

Offline research tool; nothing in the app imports it. Run:  python scripts/greeks_reachability_validation.py

Two measurements over a grid of calls and puts (0-15% ITM/OTM, 2-30 DTE, IV 15-70%, 1-3 day holds, stock
moves -1..+2 hold-window sigmas, IV shifts -5/-2/+2/+5 points):
  1. premium error   |Taylor premium - Black-Scholes premium| as % of entry premium
  2. vega error      |vega*shift - true change in BS premium from the shift| as % of entry premium, at the
                     post-move, post-time state (isolates the constant-vega assumption)
and the reliability flag the app attaches (utils.dore_options_engine.vega_reliability) is scored against (2).
Black-Scholes, r = 0, matching dore_options_engine._bs_price. Reachability distances are in hold-window
sigmas: a distance, never a probability.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.dore_options_engine import CE, PE, GreeksQuote, _bs_price, attribute_scenario, vega_reliability  # noqa: E402


def _bs_greeks(S, K, T, vol, cp):
    """Price, delta, gamma, theta/day (calendar), vega per vol point -- r = 0."""
    d1 = (math.log(S / K) + 0.5 * vol * vol * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    n = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    if cp == "C":
        price, delta = S * N(d1) - K * N(d2), N(d1)
    else:
        price, delta = K * N(-d2) - S * N(-d1), N(d1) - 1
    return price, GreeksQuote(delta=delta, gamma=n / (S * vol * math.sqrt(T)),
                              theta=-S * n * vol / (2 * math.sqrt(T)) / 365.0, vega=S * n * math.sqrt(T) / 100.0,
                              iv=vol * 100)


def vega_error_grid(moneyness=(-0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15), dtes=(2, 3, 5, 7, 10, 14, 21, 30),
                    vols=(0.15, 0.25, 0.40, 0.70), holds=(1.0, 2.0, 3.0), moves=(-1.0, 0.0, 1.0, 2.0),
                    shifts=(-5.0, -2.0, 2.0, 5.0), S=100.0) -> list:
    rows = []
    for cp, dir_ in (("C", CE), ("P", PE)):
        sgn = 1.0 if dir_ == CE else -1.0
        for m in moneyness:
            K = S * (1 + m) if cp == "C" else S * (1 - m)
            for dte in dtes:
                for vol in vols:
                    P, g = _bs_greeks(S, K, dte / 365.0, vol, cp)
                    if P < 0.05:
                        continue
                    for hold in holds:
                        if hold >= dte:
                            continue
                        sig = S * vol * math.sqrt(hold / 365.0)
                        for ms in moves:
                            S1, T1 = S + sgn * ms * sig, (dte - hold) / 365.0
                            for sh in shifts:
                                v1 = vol + sh / 100.0
                                if v1 <= 0.01:
                                    continue
                                true_eff = _bs_price(S1, K, T1, v1, dir_) - _bs_price(S1, K, T1, vol, dir_)
                                mny = abs(math.log(K / S)) / (vol * math.sqrt(dte / 365.0))
                                lvl, _ = vega_reliability(sh, vol * 100, mny, hold / dte, ms)
                                a = attribute_scenario(P, g, S1 - S, hold, sh, strike=K, spot=S, dir_=dir_,
                                                       vol_pct=vol * 100, years_after_hold=T1)
                                rows.append({"cp": cp, "dte": dte, "vol": vol, "hold": hold, "ms": ms, "shift": sh,
                                             "mny": mny, "level": lvl, "premium": P,
                                             "vega_err_pct": abs(g.vega * sh - true_eff) / P * 100.0,
                                             "premium_err_pct": abs(a["pre_floor_premium"] - a["bs_reprice"]["premium"]) / P * 100.0})
    return rows


def summarise(rows: list, tol_ok: float = 10.0, tol_bad: float = 25.0) -> dict:
    def share(sel, cond):
        return (sum(1 for r in sel if cond(r)) / len(sel) * 100.0) if sel else float("nan")
    out = {"n": len(rows)}
    for lvl in ("ok", "warning", "unreliable"):
        sel = [r for r in rows if r["level"] == lvl]
        out[lvl] = {"n": len(sel), "share_of_all": len(sel) / len(rows) * 100.0 if rows else float("nan"),
                    "within_tol_ok": share(sel, lambda r: r["vega_err_pct"] <= tol_ok),
                    "worse_than_tol_bad": share(sel, lambda r: r["vega_err_pct"] > tol_bad)}
    return out


def main() -> None:
    rows = vega_error_grid()
    s = summarise(rows)
    print(f"{s['n']} scenarios\n")
    print("constant-vega reliability flag vs full Black-Scholes (error = % of entry premium)")
    for lvl in ("ok", "warning", "unreliable"):
        d = s[lvl]
        print(f"  {lvl:<11} n={d['n']:>6} ({d['share_of_all']:4.1f}% of grid)  within 10%: {d['within_tol_ok']:5.1f}%   worse than 25%: {d['worse_than_tol_bad']:5.2f}%")
    errs = sorted(r["premium_err_pct"] for r in rows)
    q = lambda p: errs[int(p * (len(errs) - 1))]
    print(f"\nwhole-premium Taylor vs BS error (all scenarios): median {q(.5):.1f}%  p90 {q(.9):.1f}%  p99 {q(.99):.1f}%")


if __name__ == "__main__":
    main()
