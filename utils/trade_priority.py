"""
Trade Priority Score: ranks ELIGIBLE candidates only.

    0.40 * Conviction + 0.35 * Entry Quality + 0.25 * Leadership

Eligibility is decided first and the score never overrides it:
  * today's Recommendation is Actionable / Execute / Elite (keeps SMC and
    other downgrades in force), and
  * the CV4 Actionable floors pass (all three pillar floors, plus the
    composite minimum that is part of that tier).

The weights are a proposal that has NOT been backtest-validated.
"""
from __future__ import annotations

import math

from utils.conviction_score_v1 import v4_tier_passes

W_CONVICTION, W_ENTRY_QUALITY, W_LEADERSHIP = 0.40, 0.35, 0.25
ELIGIBLE_RECOMMENDATIONS = ("Actionable", "Execute", "Elite")


def trade_priority(row, settings: dict | None = None) -> tuple[float | None, str]:
    """(score, "") for an eligible scan row, else (None, reason)."""
    if row is None:
        return None, "Not in today's scan"
    try:
        ls, cv, eq = (float(row.get(k)) for k in
                      ("CV1_Leadership", "CV1_Conviction", "CV1_EntryQuality"))
    except (TypeError, ValueError):
        return None, "Pillar scores missing"
    if not all(math.isfinite(v) for v in (ls, cv, eq)):
        return None, "Pillar scores missing"
    pillars = f"L {ls:.0f} / C {cv:.0f} / EQ {eq:.0f}"
    if not v4_tier_passes("actionable", ls, cv, eq, settings):
        return None, f"Below Actionable floors ({pillars})"
    rec = str(row.get("Recommendation", ""))
    if rec not in ELIGIBLE_RECOMMENDATIONS:
        return None, f"Today's recommendation is {rec or 'missing'} ({pillars})"
    return round(W_CONVICTION * cv + W_ENTRY_QUALITY * eq + W_LEADERSHIP * ls, 1), ""
