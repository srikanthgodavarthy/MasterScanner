"""Sector ROTATION signal for DORE: where a sector is moving, not how strong it is overall.

Daily RRG trail (same maths as the Sectors page / utils.sector_weekly.daily_sector_trail) over the
whole-universe equal-weight sector baskets. The last POINTS completed bars are classified into one
signal in [-1, +1] (+ = supports CE, - = supports PE). Today's bar is excluded (still forming).

The weights are starting judgements, NOT backtested.
"""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

POINTS = 4          # trail points examined (a 3-step window)
_UNMAPPED = {"", "Diversified", "Others", "Other", "Unknown"}


def trail_direction(rr: list, rm: list) -> int:
    """+1 / -1 / 0 over ALL trail points. A step is positive when it moves toward Leading
    (change in RS-Ratio + change in RS-Momentum > 0). The trail is positive only if the net move
    and the latest step are positive and most steps agree; negative is the mirror; else mixed."""
    steps = [(rr[i] - rr[i - 1]) + (rm[i] - rm[i - 1]) for i in range(1, len(rr))]
    for sign in (1, -1):
        agree = sum(sign * x > 0 for x in steps)
        if sign * sum(steps) > 0 and sign * steps[-1] > 0 and agree * 2 > len(steps):
            return sign
    return 0


def classify_trail(rr: list, rm: list) -> tuple[str, float]:
    """(label, signal) from RS-Ratio / RS-Momentum points, oldest -> newest. A transition is judged
    from the LAST quadrant the sector was in before the current one, and needs the trail direction
    to agree with it."""
    from utils.sector_rotation import _rrg_quadrant
    if len(rr) < 2 or len(rr) != len(rm):
        return "", 0.0
    quads = [_rrg_quadrant(a, b) for a, b in zip(rr, rm)]
    now = quads[-1]
    came_from = next((q for q in reversed(quads[:-1]) if q != now), None)
    direction = trail_direction(rr, rm)
    if direction > 0:
        if now == "Improving":
            return ("Lagging -> Improving", 1.0) if came_from == "Lagging" else ("Improving, rising", 0.5)
        if now == "Leading" and came_from == "Improving":
            return "Improving -> Leading", 0.6
    elif direction < 0:
        if now == "Weakening" and came_from == "Leading":
            return "Leading -> Weakening", -1.0
        if now == "Lagging":
            return ("Weakening -> Lagging", -0.6) if came_from == "Weakening" else ("Lagging, falling", -0.5)
    return f"{now}, no signal", 0.0


def compute_sector_rotation_map(frames: dict, nifty: pd.Series, today=None) -> dict:
    """{sector: {"label", "signal", "stocks"}} from {sector: DataFrame of peer closes} and Nifty closes."""
    from utils.sector_rotation import _normalize_date_index
    from utils.sector_weekly import daily_sector_trail
    if not frames or nifty is None or len(nifty) == 0:
        return {}
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="Asia/Kolkata")
    today = today.tz_localize(None).normalize() if today.tzinfo else today.normalize()
    bench = _normalize_date_index(pd.Series(nifty))
    bench = bench[bench.index < today]
    out: dict = {}
    for sector, frame in frames.items():
        if sector in _UNMAPPED or frame is None or frame.empty:
            continue
        index = (1.0 + frame.pct_change().mean(axis=1).fillna(0.0)).cumprod() * 100.0
        index = _normalize_date_index(index)
        common = index.index.intersection(bench.index)
        trail = daily_sector_trail(index.loc[common], bench.loc[common])
        if trail is None:
            continue
        pts = trail[["rr", "rm"]].dropna().tail(POINTS)
        if len(pts) < POINTS:
            continue
        label, signal = classify_trail(pts["rr"].tolist(), pts["rm"].tolist())
        out[sector] = {"label": label, "signal": signal, "stocks": int(frame.shape[1])}
    return out


def attach_sector_rotation(live_pool: dict, rotation: Optional[dict] = None) -> int:
    """Annotate live_pool rows in place with Sector, SectorRotation, SectorRotationSignal, SectorStocks.
    Fail-soft: on any problem DORE simply runs without the signal."""
    if not live_pool:
        return 0
    try:
        from utils.sector_map import get_sector
        if all(get_sector(str(s)) in _UNMAPPED for s in live_pool):
            return 0        # e.g. an index-only scan: don't load 500 histories for nothing
        if rotation is None:
            from utils.scanner_engine import NIFTY500_SYMBOLS, fetch_nifty
            from utils.sector_universe import cached_source, universe_sector_frames
            # Reuse whichever source the scanner already loaded, so no second history cache is built.
            source = cached_source() or "upstox"
            rotation = compute_sector_rotation_map(
                universe_sector_frames(NIFTY500_SYMBOLS, source=source), fetch_nifty("1y", source=source))
        n = 0
        for sym, row in live_pool.items():
            if not isinstance(row, dict):
                continue
            sector = get_sector(str(sym))
            info = rotation.get(sector)
            if info is None:
                continue
            row.update(Sector=sector, SectorRotation=info["label"],
                       SectorRotationSignal=info["signal"], SectorStocks=info["stocks"])
            n += 1
        return n
    except Exception:
        logger.exception("sector rotation annotation failed (non-fatal)")
        return 0
