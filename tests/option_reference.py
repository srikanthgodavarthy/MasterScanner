"""Independent reference implementations for validating utils/option_analytics.py. NOT used by production code.

* black76            Black-76 price / Greeks from statistics.NormalDist (no shared code with the module under test)
* exit_probs         exact P(up first <= T), P(down first <= T) for the log-forward martingale between two absorbing barriers,
                     from the eigenfunction series in tail form (the slowly convergent 1/n part is summed in closed form)
* monte_carlo        path simulation of the same process with the Brownian-bridge barrier-crossing correction on every step,
                     returning probabilities, the EV of a value function, and standard errors. A validation reference, not
                     ground truth: it has sampling error (reported) and a small residual time-discretisation error.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

N = NormalDist()


def black76(f, k, t, vol, call=True):
    sd = vol * math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    price = f * N.cdf(d1) - k * N.cdf(d2) if call else k * N.cdf(-d2) - f * N.cdf(-d1)
    pdf = N.pdf(d1)
    return {"price": price, "delta": N.cdf(d1) if call else N.cdf(d1) - 1.0, "gamma": pdf / (f * sd),
            "vega_per_pt": f * pdf * math.sqrt(t) / 100.0, "theta_per_year": -f * pdf * vol / (2 * math.sqrt(t))}


def black76_price_array(f, k, t, vol, call=True):
    """Black-76 price for arrays of forwards f and times-to-expiry t (clipped to intrinsic at t <= 0)."""
    f, t = np.asarray(f, float), np.asarray(t, float)
    out = np.empty_like(f)
    for i in range(f.size):
        out.flat[i] = (max(f.flat[i] - k, 0.0) if call else max(k - f.flat[i], 0.0)) if t.flat[i] <= 0 else black76(f.flat[i], k, t.flat[i], vol, call)["price"]
    return out


def exit_probs(F, up, down, s, T, nmax=20000):
    b, a = math.log1p(up / F), math.log1p(-down / F)
    L, mu = b - a, -0.5 * s * s
    k = mu * mu / (2 * s * s)

    def eventual(y, m):
        return y / L if abs(m) < 1e-14 else (1 - math.exp(-2 * m * y / (s * s))) / (1 - math.exp(-2 * m * L / (s * s)))

    def one(y, m, dist_top):
        tail = 0.0
        for n in range(1, nmax):
            lam = s * s * n * n * math.pi ** 2 / (2 * L * L)
            c = (s * s * n * math.pi / (L * L)) * (-1) ** (n + 1) * math.sin(n * math.pi * y / L)
            e = math.exp(-(lam + k) * T)
            tail += c * e / (lam + k)
            if n > 20 and e < 1e-18:
                break
        return eventual(y, m) - math.exp(m * dist_top / (s * s)) * tail

    y = -a
    return one(y, mu, b), one(L - y, -mu, -a)


def monte_carlo(F, up, down, s, T, value=None, paths=60_000, steps=300, seed=7):
    rng = np.random.default_rng(seed)
    b, a = math.log1p(up / F), math.log1p(-down / F)
    dt, mu = T / steps, -0.5 * s * s
    x = np.zeros(paths)
    alive = np.ones(paths, bool)
    side = np.zeros(paths, np.int8)
    when = np.zeros(paths)
    for k in range(steps):
        xn = x + mu * dt + s * math.sqrt(dt) * rng.standard_normal(paths)
        d0u, d1u, d0d, d1d = b - x, b - xn, x - a, xn - a
        pu = np.where((d0u > 0) & (d1u > 0), np.exp(-2.0 * d0u * d1u / (s * s * dt)), 1.0)
        pd = np.where((d0d > 0) & (d1d > 0), np.exp(-2.0 * d0d * d1d / (s * s * dt)), 1.0)
        hu = alive & ((xn >= b) | (rng.random(paths) < pu))
        hd = alive & ((xn <= a) | (rng.random(paths) < pd))
        both = hu & hd
        hu_f = hu & (~hd | (both & (d0u < d0d)))
        hd_f = hd & ~hu_f
        side[hu_f], side[hd_f] = 1, -1
        when[hu_f | hd_f] = (k + 0.5) * dt
        alive &= ~(hu_f | hd_f)
        x = np.where(alive, xn, x)
    n_up, n_dn, n_nei = int((side == 1).sum()), int((side == -1).sum()), int(alive.sum())
    out = {"up": n_up / paths, "down": n_dn / paths, "neither": n_nei / paths, "paths": paths}
    out["se_up"], out["se_down"] = (math.sqrt(max(p * (1 - p), 1e-12) / paths) for p in (out["up"], out["down"]))
    if value is not None:
        edge = np.where(side == 1, F * math.exp(b), F * math.exp(a))
        v = np.where(side != 0, value(edge, when), value(F * np.exp(x), np.full(paths, T)))
        out["ev"], out["se_ev"] = float(v.mean()), float(v.std(ddof=1) / math.sqrt(paths))
        out["ev_neither"] = float(v[alive].mean()) if n_nei else None
        out["terminal_log"] = x[alive]
    return out
