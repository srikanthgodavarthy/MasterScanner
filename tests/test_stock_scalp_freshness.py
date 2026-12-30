"""Entry-quote freshness, the last_trade_time fallback and shared-budget telemetry."""
from datetime import timedelta

import pytest

from test_stock_scalp import NOW, S, quote, run_eval
from utils import stock_scalp as ss
from utils.upstox_budget import UpstoxBudget


def ms(t):
    """Naive IST -> epoch milliseconds string, the shape Upstox sends for last_trade_time."""
    return str(int((t - timedelta(hours=5, minutes=30) - type(t)(1970, 1, 1)).total_seconds() * 1000))


def undated(last_trade=None):
    q = quote(1000.0)
    del q["timestamp"]
    if last_trade is not None:
        q["last_trade_time"] = ms(last_trade)
    return q


@pytest.mark.parametrize("age,fresh", [(30, True), (61, False), (600, False)])
def test_fallback_is_limited_to_60s(age, fresh):
    assert ss.quote_is_fresh(undated(NOW - timedelta(seconds=age)), NOW, S.quote_max_age_secs) is fresh


def test_fallback_is_not_used_when_timestamp_is_unreadable_or_stale():
    q = quote(1000.0, last_trade_time=ms(NOW))
    for bad in ("garbage", (NOW - timedelta(seconds=181)).isoformat()):
        q["timestamp"] = bad
        assert not ss.quote_is_fresh(q, NOW, S.quote_max_age_secs)


@pytest.mark.parametrize("q,reason", [
    (None, "stale or undated underlying quote"),
    (undated(), "stale or undated underlying quote"),
    (quote(1010.8, now=NOW - timedelta(seconds=61)), "stale or undated underlying quote"),
    (quote(1010.8, last_trade_time=ms(NOW - timedelta(seconds=120))), "stale underlying last trade"),
    (quote(1010.8, last_trade_time="garbage"), "stale underlying last trade"),
])
def test_entry_rejects_old_underlying_quotes(q, reason):
    assert ss.underlying_entry_error(q, NOW, S) == reason


def test_evaluate_stock_rejects_a_stale_quote_before_anything_else():
    assert run_eval(q=quote(1010.8, now=NOW - timedelta(seconds=90))) == (None, "stale or undated underlying quote")


def test_confirm_entry_repeats_the_checks_at_entry_time():
    c, why = run_eval()
    assert c, why
    px = c["ref"]
    assert ss.confirm_entry(c, quote(px), NOW, S) is None
    later = NOW + timedelta(seconds=90)
    assert ss.confirm_entry(c, quote(px), later, S) == "stale or undated underlying quote"
    assert ss.confirm_entry(c, quote(px * 1.03, now=later), later, S) == "price moved away from the signal bar"
    assert ss.confirm_entry(c, quote(px), c["time_stop"], S) == "entry window passed"


def test_budget_tracker_counts_grants_refusals_and_429s():
    b = UpstoxBudget()
    b.caps = {1: 2, 60: 100, 1800: 100}
    b.bulk_fraction = 1.0
    with b.track() as t:
        assert b.acquire("candle") and b.acquire("candle")
        assert not b.acquire("quote_batch", max_wait=0)
        b.note_429("candle")
        b.note_retry("option_chain")
    b.acquire("outside", priority="critical", max_wait=0)
    assert {k: dict(v) for k, v in t.items()} == {
        "granted": {"candle": 2}, "refused": {"quote_batch": 1},
        "rate_limited": {"candle": 1}, "retries": {"option_chain": 1}}
