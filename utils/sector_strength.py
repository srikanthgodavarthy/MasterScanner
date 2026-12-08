"""Sector strength for DORE (and anything else that wants one number per sector).

[2026-12-08] Reuses the Sectors page's own definition so DORE and the page agree: RotationStrength
(0-100, ~60% sector breadth + ~40% price momentum) and Direction (Rotating In / Out / Stable) from
utils.sector_rotation.compute_rotation_metrics(). Built from the same scan rows DORE already receives
(live_pool), so there is no extra network call; persisted sector history (if loadable) only sharpens the
momentum leg. Everything is fail-soft: any problem returns {} and DORE behaves exactly as before.
"""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from utils.sector_map import get_sector

logger = logging.getLogger(__name__)

NEUTRAL = 50.0
_UNMAPPED = {"", "Diversified", "Others", "Other", "Unknown"}


def compute_sector_strength_map(df: pd.DataFrame, history: Optional[pd.DataFrame] = None,
                                symbol_col: str = "Stock") -> dict:
    """{sector: {"strength": 0-100, "direction": str, "breadth": float|None, "rank": 1..N, "stocks": n}}."""
    try:
        if df is None or df.empty or symbol_col not in df.columns:
            return {}
        from utils.sector_map import build_sector_stats
        from utils.sector_rotation import compute_rotation_metrics, compute_sector_breadth
        stats = build_sector_stats(df, symbol_col=symbol_col)
        if stats is None or stats.empty:
            return {}
        try:
            breadth = compute_sector_breadth(df, symbol_col=symbol_col)
        except Exception:
            logger.debug("sector breadth unavailable; strength falls back to momentum", exc_info=True)
            breadth = None
        metrics = compute_rotation_metrics(history if history is not None else pd.DataFrame(), stats, breadth)
        if metrics is None or metrics.empty:
            return {}
        counts = stats.set_index("Sector")["StockCount"].to_dict()
        ranked = metrics.sort_values("RotationStrength", ascending=False).reset_index(drop=True)
        out = {}
        for i, r in ranked.iterrows():
            b = r.get("BreadthScore")
            out[str(r["Sector"])] = {
                "strength": float(r["RotationStrength"]),
                "direction": str(r.get("Direction") or ""),
                "breadth": None if b is None or pd.isna(b) else float(b),
                "rank": int(i) + 1,
                "stocks": int(counts.get(r["Sector"], 0)),
            }
        return out
    except Exception:
        logger.exception("compute_sector_strength_map failed (non-fatal; DORE runs without sector strength)")
        return {}


def attach_sector_strength(live_pool: dict, history: Optional[pd.DataFrame] = None) -> int:
    """Annotate each row of `live_pool` (symbol -> scan-row dict) in place with Sector, SectorStrength,
    SectorDirection, SectorRank, SectorStocks. Returns how many rows were annotated."""
    if not live_pool:
        return 0
    df = pd.DataFrame([{**row, "Stock": sym} for sym, row in live_pool.items() if isinstance(row, dict)])
    smap = compute_sector_strength_map(df, history)
    if not smap:
        return 0
    n = 0
    for sym, row in live_pool.items():
        if not isinstance(row, dict):
            continue
        sector = get_sector(str(sym))
        info = smap.get(sector)
        row["Sector"] = sector
        if info is None or sector in _UNMAPPED:
            continue
        row["SectorStrength"] = info["strength"]
        row["SectorDirection"] = info["direction"]
        row["SectorRank"] = info["rank"]
        row["SectorStocks"] = info["stocks"]
        n += 1
    return n


def sector_tilt(strength: Optional[float], bullish: bool, max_adj: float,
                neutral: float = NEUTRAL, stocks: int = 99, min_stocks: int = 3) -> float:
    """Confidence points to add: linear in (strength - neutral), capped at +/-max_adj, sign-flipped for
    bearish plans (a weak sector supports a PE; a strong one supports a CE). 0 at neutral, so the average
    confidence of a balanced book does not move and the 75 bar keeps its calibration."""
    if strength is None or max_adj <= 0 or stocks < min_stocks:
        return 0.0
    span = max(1.0, 100.0 - neutral) if strength >= neutral else max(1.0, neutral)
    t = max(-1.0, min(1.0, (float(strength) - neutral) / span))
    return round(max_adj * (t if bullish else -t), 1)
