from decimal import Decimal

import pytest

from utils import outcome_tracking as ot


@pytest.mark.parametrize("stored,current", [(Decimal("NaN"), 101.0), (Decimal("3"), float("nan")),
                                            (None, float("nan")), (Decimal("3"), 101.0)])
def test_nan_never_raises_or_persists(monkeypatch, stored, current):
    written = []
    monkeypatch.setattr(ot.db, "is_available", lambda: True)
    monkeypatch.setattr(ot, "_load_running", lambda *a: {"mfe_pct": stored, "mae_pct": stored})
    monkeypatch.setattr(ot.db, "upsert_rows", lambda table, rows, **k: written.extend(rows))
    ot.update_forward_outcome(plan_key="p", source="LIVE_SCANNER", symbol="ABC",
                              entry_timestamp="2026-12-30T04:00:00+00:00", entry_underlying=Decimal("100"),
                              entry_premium=None, current_underlying=current, current_premium=None)
    assert written
    for row in written:
        for key in ("mfe_pct", "mae_pct", "underlying_return_pct"):
            assert row[key] is None or row[key] == row[key]
