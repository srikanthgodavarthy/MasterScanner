"""Active Plans table: live CMP + day change, and distance to the strike (2026-12-14)."""
import re

import pandas as pd
import pytest

import pages.scanner as scanner


def _plan(symbol, direction, strike, **kw):
    r = {"symbol": symbol, "direction": direction, "strike": strike, "expiry": "2026-12-29",
         "status": "ACTIVE", "plan_age_days": 0, "entry_locked": 2.4, "last_premium": 3.35}
    r.update(kw)
    return r


def _html(rows, quotes):
    scanner._dore_underlying_quotes.clear()
    orig = scanner._dore_underlying_quotes
    scanner._dore_underlying_quotes = lambda syms: quotes
    try:
        return scanner._dore_options_active_plans_table_html(pd.DataFrame(rows))
    finally:
        scanner._dore_underlying_quotes = orig


def _cells(html):
    return re.findall(r"<td[^>]*>(.*?)</td>", html, flags=re.S)


def test_headers_and_order():
    h = _html([_plan("BIOCON", "CE", 445)], {})
    heads = re.findall(r"<th(?:\s[^>]*)?>(.*?)</th>", h)
    assert heads[:5] == ["Symbol", "CMP", "Expected Stock Move", "Strike", "To Strike"]
    assert "Direction" not in heads


def test_strike_cell_carries_the_direction():
    c = _cells(_html([_plan("BIOCON", "CE", 445), _plan("INFY", "PE", 1500)], {}))
    n = len(c) // 2
    assert ">445</a>" in c[3] and ">CE</span>" in c[3] and "#3fb950" in c[3]
    assert ">1500</a>" in c[n + 3] and ">PE</span>" in c[n + 3] and "#f85149" in c[n + 3]


def _cmp_and_dist(rows, quotes):
    c = _cells(_html(rows, quotes))
    return c[1], c[4]          # CMP cell, To Strike cell


def test_cmp_shows_price_and_signed_day_change():
    cmp_c, _ = _cmp_and_dist([_plan("BIOCON", "CE", 445)], {"BIOCON": {"cmp": 421.5, "pct_chg": 1.25}})
    assert "₹421.50" in cmp_c and "+1.25%" in cmp_c and "#3fb950" in cmp_c
    cmp_c, _ = _cmp_and_dist([_plan("BIOCON", "CE", 445)], {"BIOCON": {"cmp": 421.5, "pct_chg": -0.8}})
    assert "-0.80%" in cmp_c and "#f85149" in cmp_c


def test_ce_otm_distance_is_strike_minus_cmp():
    _, d = _cmp_and_dist([_plan("BIOCON", "CE", 445)], {"BIOCON": {"cmp": 421.5, "pct_chg": 1.0}})
    assert "₹23.50 (5.6%)" in d and "OTM" in d and "ITM" not in d


def test_pe_otm_distance_is_cmp_minus_strike():
    _, d = _cmp_and_dist([_plan("INFY", "PE", 1500)], {"INFY": {"cmp": 1560.0, "pct_chg": -1.0}})
    assert "₹60.00 (3.8%)" in d and "OTM" in d


@pytest.mark.parametrize("direction,strike", [("CE", 400), ("PE", 440)])
def test_itm_is_labelled(direction, strike):
    _, d = _cmp_and_dist([_plan("BIOCON", direction, strike)], {"BIOCON": {"cmp": 421.5, "pct_chg": 0.1}})
    assert "ITM" in d and "OTM" not in d


def test_no_quote_shows_dashes_never_a_guess():
    cmp_c, d = _cmp_and_dist([_plan("BIOCON", "CE", 445)], {})
    assert "—" in cmp_c and "Live quote unavailable" in cmp_c
    assert "OTM" not in d and "ITM" not in d and "—" in d


def test_missing_day_change_still_shows_price():
    cmp_c, _ = _cmp_and_dist([_plan("BIOCON", "CE", 445)], {"BIOCON": {"cmp": 421.5, "pct_chg": None}})
    assert "₹421.50" in cmp_c and "%" not in cmp_c


def test_quote_helper_is_fail_soft_without_a_token(monkeypatch):
    import utils.upstox_client as uc
    monkeypatch.setattr(uc, "_auth_headers", lambda: None)
    scanner._dore_underlying_quotes.clear()
    assert scanner._dore_underlying_quotes(("TCS", "NIFTY")) == {}
