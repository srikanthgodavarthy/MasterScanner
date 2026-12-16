"""Index fetches in the DORE scan run at CRITICAL Upstox priority (2026-12-14).

Indices are processed after the ~157-stock batch, which consumes the bulk budget; without this
they were the first calls refused ("budget full" -> None -> no index plan, silently)."""
import pandas as pd

import utils.dore_options_scan as scan
import utils.upstox_budget as ub
import utils.scanner_engine as se
import utils.upstox_client as uc


def _frame():
    n = 70
    return pd.DataFrame({"open": [100.0] * n, "high": [101.0] * n, "low": [99.0] * n,
                         "close": [100.0 + i * 0.1 for i in range(n)], "volume": [0] * n})


def test_every_index_fetch_runs_at_critical_priority(monkeypatch):
    seen = {}

    def rec(name, ret):
        def f(*a, **k):
            seen[name] = ub.current_priority()
            return ret
        return f

    monkeypatch.setattr(se, "fetch_nifty_ohlcv", rec("ohlcv", _frame()))
    monkeypatch.setattr(uc, "fetch_oi_resistance", rec("chain", {"expiry": "2026-12-22"}))
    monkeypatch.setattr(uc, "fetch_futures_ohlcv_upstox", rec("futures", _frame()))
    monkeypatch.setattr(uc, "fetch_batch_futures_ohlcv_upstox", lambda *a, **k: {})
    monkeypatch.setattr(scan, "compute_dore_trade_plan",
                        lambda *a, **k: (seen.setdefault("process", ub.current_priority()), scan.DoreRejection(
                            k.get("symbol", "NIFTY"), "Test", "stub"))[1])
    monkeypatch.setattr(uc, "fetch_batch_stock_atm_options_upstox", lambda *a, **k: {})
    monkeypatch.setattr(se, "fetch_batch_ohlcv", lambda *a, **k: {})

    assert ub.current_priority() == "bulk"
    scan.top_dore_trade_plans({"NIFTY": {"symbol": "NIFTY", "confidence_score": 80}})

    assert seen.get("ohlcv") == "critical"
    assert seen.get("futures") == "critical"
    assert seen.get("chain") == "critical"
    assert seen.get("process") == "critical"
    assert ub.current_priority() == "bulk"      # context restored; stock traffic stays bulk
