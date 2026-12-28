from types import SimpleNamespace

from utils import upstox_client as uc
from utils.dore_options_engine import CE, DORE_OPTIONS_DEFAULTS, strike_oi_context


def _chain():
    return [{"strike_price": k, "call_options": {"market_data": {"oi": 1000 + k}},
             "put_options": {"market_data": {"oi": max(0, 1100 - k) * 10}}}
            for k in range(950, 1175, 25)]


def test_live_zone_pcr_matches_engine():
    snap = SimpleNamespace(
        strike_interval=25.0, ce_wall_strike=None, pe_wall_strike=None,
        strike_premiums={r["strike_price"]: {"ce_oi": r["call_options"]["market_data"]["oi"],
                                             "pe_oi": r["put_options"]["market_data"]["oi"]}
                         for r in _chain()})
    want = strike_oi_context(1050, CE, snap, 1002.0, DORE_OPTIONS_DEFAULTS)["zone_pcr"]
    assert uc._zone_pcr_from_chain(_chain(), 1050, 1002.0) == want


def test_live_zone_pcr_missing_data():
    assert uc._zone_pcr_from_chain([], 1050, 1002.0) is None


def test_table_prefers_live_over_mint(monkeypatch):
    from datetime import datetime, timezone

    import pandas as pd

    from pages import scanner
    from utils import scan_state

    rec = {"symbol": "SONACOMS", "direction": "CE", "primary": {"strike": 1050}, "expiry": "2027-01-25",
           "live_zone_pcr": 0.42, "last_refresh_timestamp": datetime.now(timezone.utc).isoformat()}
    monkeypatch.setattr(scan_state, "load_snapshot_payload_cached",
                        lambda s: {"payload": {"live_state": [rec]}})
    monkeypatch.setattr(scanner, "_dore_underlying_quotes", lambda syms: {})
    df = pd.DataFrame([{"symbol": "SONACOMS", "direction": "CE", "strike": 1050.0, "expiry": "2027-01-25",
                        "zone_pcr_at_mint": 0.10}])
    html = scanner._dore_options_active_plans_table_html(df)
    assert "0.42" in html and "0.10 at mint" in html
    rec["last_refresh_timestamp"] = "2020-01-01T00:00:00+00:00"
    assert "at mint (no live reading)" in scanner._dore_options_active_plans_table_html(df)
