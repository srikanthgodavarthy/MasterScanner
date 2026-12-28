"""Index scalp lane (2026-12-22, review pass 2026-12-23)."""
import copy
import math
from datetime import datetime, time, timedelta

import pandas as pd
import pytest

from utils import index_scalp as sc

D0 = datetime(2026, 12, 22)          # Tuesday
BAR = timedelta(minutes=5)


def _bars(day, start_px, per_bar, n, noise=0.0, vol=1000, first=time(9, 15)):
    ts0 = datetime.combine(day.date(), first)
    rows, px = [], start_px
    for i in range(n):
        o = px
        c = start_px + per_bar * (i + 1) + noise * math.sin(i * 1.7)
        h, l = max(o, c) + abs(noise) * 0.6 + 2.0, min(o, c) - abs(noise) * 0.6 - 2.0
        rows.append((ts0 + timedelta(minutes=5 * i), o, h, l, c, vol))
        px = c
    return pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume"]).set_index("t")


def _history(end_px=25600.0):
    prior = []
    for k, day in ((2, D0 - timedelta(days=2)), (1, D0 - timedelta(days=1))):
        prior.append(_bars(day, end_px - 5 * k, 0.0, 75, noise=6.0))
    return pd.concat(prior)


def _series(today_bars):
    return pd.concat([_history(), today_bars]).sort_index()


def _day(per_bar, n, noise=12.0, start=25600.0):
    return _bars(D0, start, per_bar, n, noise=noise)


def _close(td, extra_min=0):
    """`now` = the moment the last bar of td completes (+ extra_min)."""
    return td.index[-1].to_pydatetime() + BAR + timedelta(minutes=extra_min)


def _after(td, extra_min=0):
    return _close(td, extra_min)


def _now(h, m):
    return datetime.combine(D0.date(), time(h, m))


# ── P1: point in time ─────────────────────────────────────────────
def _key(r):
    return {k: r[k] for k in ("direction", "blocked", "score", "votes", "since", "age_bars", "time_stop",
                              "reversals", "streaks", "atr", "close", "orb_high", "orb_low", "vwap", "open")}


def test_no_bar_can_see_later_data_truncation_invariance():
    full = _day(-4.0, 60)
    for n in (4, 5, 8, 14, 30, 45, 60):
        now = _close(full.iloc[:n])
        a = sc.evaluate_direction(_series(full), _series(full), now)              # frames contain the FUTURE
        b = sc.evaluate_direction(_series(full.iloc[:n]), _series(full.iloc[:n]), now)   # truncated at now
        assert _key(a) == _key(b), n


def test_mutating_future_bars_changes_nothing():
    full = _day(-4.0, 50)
    now = _close(full.iloc[:30])
    base = sc.evaluate_direction(_series(full), _series(full), now)
    wild = full.copy()
    wild.iloc[30:, wild.columns.get_indexer(["open", "high", "low", "close"])] *= 1.5
    assert _key(sc.evaluate_direction(_series(wild), _series(wild), now)) == _key(base)


def test_opening_range_is_the_first_three_bars_only_and_unset_until_formed():
    td = _day(-4.0, 40)
    r = sc.evaluate_direction(_series(td), _series(td), _close(td.iloc[:10]))
    assert r["orb_high"] == pytest.approx(float(td["high"].iloc[:3].max()))
    assert r["orb_low"] == pytest.approx(float(td["low"].iloc[:3].min()))
    early = sc.evaluate_direction(_series(td), _series(td), _close(td.iloc[:2]))      # OR not formed yet
    assert early["votes"].get("ORB", 0) == 0


def test_forming_bar_is_ignored():
    td = _day(-4.0, 36)
    at_close = sc.evaluate_direction(_series(td), _series(td), _close(td.iloc[:30]))
    mid_bar = sc.evaluate_direction(_series(td), _series(td), _close(td.iloc[:30]) + timedelta(minutes=2))
    assert _key(at_close)["since"] == _key(mid_bar)["since"] and at_close["close"] == mid_bar["close"]
    assert at_close["last_bar"] == td.index[29]


def test_feed_not_starting_at_0915_disables_orb_vote():
    td = _bars(D0, 25600.0, -4.0, 40, noise=12.0, first=time(9, 20))
    r = sc.evaluate_direction(_series(td), _series(td), _close(td))
    assert r["votes"]["ORB"] == 0 and any("09:15" in n for n in r["feed_notes"])


# ── P1: state machine ─────────────────────────────────────────────
def test_single_opposite_bar_neither_flips_nor_exits():
    states, segs, rev = sc.track_state([None, "CE", "CE", "PE", "CE", "CE"], 2, 2)
    assert states[3] == "CE" and [s[0] for s in segs] == ["CE"] and rev == 0


def test_two_opposite_bars_reverse_and_since_is_first_of_them():
    states, segs, rev = sc.track_state(["CE", "CE", "PE", "PE", "PE"], 2, 2)
    assert [s[0] for s in segs] == ["CE", "PE"] and segs[1][1] == 2 and rev == 1
    assert states[2] == "CE" and states[3] == "PE"          # confirmed on the second opposite bar


def test_exit_needs_consecutive_non_support_and_re_entry_is_a_new_streak_not_a_reversal():
    states, segs, rev = sc.track_state(["CE", "CE", None, "CE", None, None, "CE"], 2, 2)
    assert len(segs) == 2 and rev == 0                      # one quiet bar tolerated; two exit; re-entry same way
    assert segs[0][2] == 3                                  # ends at the last supporting bar


def test_reversal_through_a_quiet_gap_still_counts():
    _, segs, rev = sc.track_state(["CE", "CE", None, None, "PE", "PE"], 2, 2)
    assert [s[0] for s in segs] == ["CE", "PE"] and rev == 1


def test_since_and_age_are_stable_across_refreshes():
    td = _day(-4.0, 40)
    base = _close(td)
    reads = [sc.evaluate_direction(_series(td), _series(td), base + timedelta(minutes=m)) for m in (0, 1, 2, 3, 4)]
    assert all(r["direction"] == sc.PE for r in reads)
    assert len({r["since"] for r in reads}) == 1 and len({r["age_bars"] for r in reads}) == 1


# ── P1: entry windows and the time stop ───────────────────────────
def test_time_stop_is_anchored_to_since_and_not_moved_by_refresh():
    td = _day(-4.0, 40)
    base = _close(td)
    stops = {sc.evaluate_direction(_series(td), _series(td), base + timedelta(minutes=m))["time_stop"]
             for m in range(0, 5)}
    r = sc.evaluate_direction(_series(td), _series(td), base)
    assert len(stops) == 1
    assert r["time_stop"] == r["since"] + timedelta(minutes=60)


def test_window_that_ran_out_without_a_pullback_is_not_offered_as_fresh():
    td = _bars(D0, 25600.0, -9.0, 60, noise=0.0)               # smooth fall, price never retraces to EMA9
    s = sc.ScalpSettings(max_extension_atr=99.0)
    r = sc.evaluate_direction(_series(td), _series(td), _close(td), s)
    assert r["direction"] is None and "has run out" in r["blocked"]
    assert r["since"] >= r["trend_since"] and r["since"].time() <= time(9, 45)      # no pullback: never re-armed


def test_pullback_and_resumption_opens_a_fresh_window_with_its_own_stable_deadline():
    td = _day(-4.0, 60)
    reads = [sc.evaluate_direction(_series(td), _series(td), _close(td) + timedelta(minutes=m)) for m in (0, 2, 4)]
    r = reads[0]
    assert r["direction"] == sc.PE and r["since"] > r["trend_since"]       # re-armed inside the running trend
    assert len({x["time_stop"] for x in reads}) == 1 and r["time_stop"] == r["since"] + timedelta(minutes=60)
    assert sc.evaluate_direction(_series(td), _series(td), _close(td), sc.ScalpSettings(rearm_min_bars=10_000))["blocked"]


def test_time_stop_capped_at_hard_exit():
    s = sc.ScalpSettings(time_stop_bars=200, last_entry=time(15, 20))
    td = _day(-4.0, 70)                                         # to ~15:05
    r = sc.evaluate_direction(_series(td), _series(td), _close(td), s)
    if r["direction"]:
        assert r["time_stop"] <= datetime.combine(D0.date(), s.hard_exit)


# ── direction basics ──────────────────────────────────────────────
def test_falling_day_gives_pe_rising_gives_ce():
    td = _day(-4.0, 36)
    r = sc.evaluate_direction(_series(td), _series(td), _close(td))
    assert r["direction"] == sc.PE and r["votes"]["VWAP"] == -1 and r["since"].time() >= time(9, 30)
    td = _day(+4.0, 36)
    assert sc.evaluate_direction(_series(td), _series(td), _close(td))["direction"] == sc.CE


def test_flat_chop_has_no_signal_with_reason():
    td = _day(0.0, 30, noise=10.0)
    r = sc.evaluate_direction(_series(td), _series(td), _close(td))
    assert r["direction"] is None and "No agreement" in r["blocked"]


def test_before_opening_range_after_window_stale_and_few_bars():
    td = _day(-4.0, 2)
    assert "opening range" in sc.evaluate_direction(_series(td), _series(td), _close(td))["blocked"]
    td = _day(-4.0, 66)
    assert "Entry window closed" in sc.evaluate_direction(_series(td), _series(td), _now(14, 50))["blocked"]
    td = _day(-4.0, 20)
    assert "Stale" in sc.evaluate_direction(_series(td), _series(td), _now(11, 30))["blocked"]
    td = _day(-4.0, 5)
    assert sc.evaluate_direction(td, td, _close(td))["blocked"] == "Not enough intraday bars yet"


def test_empty_feed_message_mentions_refusal():
    r = sc.evaluate_direction(pd.DataFrame(), None, _now(11, 0))
    assert "refused" in r["blocked"]


def test_expiry_day_cutoff_is_earlier():
    td = _day(-4.0, 63)                                           # last bar opens 14:25 -> closes 14:30
    now = _close(td)
    ok = sc.evaluate_direction(_series(td), _series(td), now, last_entry=time(14, 45))
    assert not (ok["blocked"] or "").startswith("Entry window closed")
    exp = sc.evaluate_direction(_series(td), _series(td), now, last_entry=sc.DEFAULT_SETTINGS.last_entry_expiry_day)
    assert exp["direction"] is None and "Entry window closed" in exp["blocked"]


def test_extension_blocks_chasing():
    td = _day(-4.0, 20)
    parts = pd.concat([td, _bars(D0, float(td["close"].iloc[-1]), -80.0, 4, noise=1.0, first=time(10, 55))])
    r = sc.evaluate_direction(_series(parts), _series(parts), _close(parts),
                              settings=sc.ScalpSettings(max_extension_atr=1.0))
    assert r["direction"] is None and "Extended" in r["blocked"]


def test_choppy_day_guard_uses_reversals():
    td = _day(-4.0, 36)
    s = sc.ScalpSettings(max_reversals_per_day=-1)                # any signal is "too many reversals"
    assert "Choppy" in sc.evaluate_direction(_series(td), _series(td), _close(td), s)["blocked"]


# ── P2: futures / VWAP freshness and validation ───────────────────
def test_missing_futures_means_no_vwap_vote_but_signal_still_possible():
    td = _day(-4.0, 36)
    r = sc.evaluate_direction(_series(td), None, _close(td))
    assert r["vwap_available"] is False and r["votes"]["VWAP"] == 0 and r["direction"] == sc.PE
    assert any("futures feed unavailable" in n for n in r["feed_notes"])


def test_stale_futures_feed_cannot_cast_a_vote():
    td = _day(-4.0, 40)
    fut = _series(td.iloc[:20])                                    # futures stopped 100 minutes ago
    r = sc.evaluate_direction(_series(td), fut, _close(td))
    assert r["vwap_available"] is False and r["votes"]["VWAP"] == 0
    assert any("stale" in n for n in r["feed_notes"])


def test_misaligned_futures_timestamps_are_rejected():
    td = _day(-4.0, 36)
    fut = td.copy()
    fut.index = fut.index + timedelta(minutes=2)                    # a different timestamp convention
    r = sc.evaluate_direction(_series(td), _series(fut), _close(td))
    assert r["vwap_available"] is False and any("timestamp convention" in n for n in r["feed_notes"])


def test_futures_far_from_index_means_wrong_contract():
    td = _day(-4.0, 36)
    fut = td.copy()
    fut[["open", "high", "low", "close"]] *= 1.06
    r = sc.evaluate_direction(_series(td), _series(fut), _close(td))
    assert r["vwap_available"] is False and any("wrong contract" in n for n in r["feed_notes"])


def test_zero_volume_futures_gives_no_vwap():
    td = _day(-4.0, 36)
    fut = td.copy()
    fut["volume"] = 0
    r = sc.evaluate_direction(_series(td), _series(fut), _close(td))
    assert r["vwap_available"] is False


# ── contract: freshness + liquidity ───────────────────────────────
def _leg(ltp, bid, ask, delta, oi=200000, vol=5000, key="K"):
    return {"instrument_key": key, "market_data": {"ltp": ltp, "bid_price": bid, "ask_price": ask,
                                                    "oi": oi, "volume": vol},
            "option_greeks": {"delta": delta, "gamma": 0.001}}


def _chain(spot=25500, step=50, chain_spot=None):
    rows = []
    for k in range(-5, 6):
        strike = spot + k * step
        dce = max(0.05, min(0.95, 0.5 - k * 0.08))
        rows.append({"strike_price": strike, "underlying_spot_price": chain_spot or spot,
                     "call_options": _leg(max(5, 120 - k * 40), 118 - k * 40, 121 - k * 40, dce, key=f"C{strike}"),
                     "put_options": _leg(max(5, 120 + k * 40), 118 + k * 40, 121 + k * 40, -(1 - dce), key=f"P{strike}")})
    return rows


def test_contract_targets_delta_and_uses_correct_leg():
    c, why = sc.pick_contract(_chain(), sc.CE, 25500, "NIFTY")
    assert c and why == "" and abs(c["delta"] - 0.55) <= 0.06 and c["instrument_key"].startswith("C")
    p, _ = sc.pick_contract(_chain(), sc.PE, 25500, "NIFTY")
    assert p["instrument_key"].startswith("P") and 0.40 <= p["delta"] <= 0.70


def test_chain_underlying_disagreeing_with_index_means_stale_quotes():
    c, why = sc.pick_contract(_chain(chain_spot=25560), sc.CE, 25500, "NIFTY")
    assert c is None and "stale or mis-priced" in why
    assert sc.pick_contract(_chain(chain_spot=25510), sc.CE, 25500, "NIFTY")[0] is not None


def test_stale_last_trade_is_rejected():
    rows = _chain()
    for r in rows:
        r["call_options"]["market_data"]["ltp"] *= 1.3
    c, why = sc.pick_contract(rows, sc.CE, 25500, "NIFTY")
    assert c is None and "stale last trade" in why


def test_illiquid_wide_missing_and_cheap_rejections():
    rows = _chain()
    for r in rows:
        r["call_options"]["market_data"]["oi"] = 10
    assert "low OI" in sc.pick_contract(rows, sc.CE, 25500, "NIFTY")[1]
    rows = _chain()
    for r in rows:
        r["call_options"]["market_data"]["bid_price"] = 1
    assert sc.pick_contract(rows, sc.CE, 25500, "NIFTY")[0] is None
    rows = _chain()
    for r in rows:
        r["call_options"]["market_data"]["bid_price"] = 0
    assert "no bid/ask" in sc.pick_contract(rows, sc.CE, 25500, "NIFTY")[1]
    rows = _chain()
    for r in rows:
        r["call_options"]["market_data"].update(ltp=3.0, bid_price=2.95, ask_price=3.05)
    assert "premium too low" in sc.pick_contract(rows, sc.CE, 25500, "NIFTY")[1]
    assert sc.pick_contract([], sc.CE, 25500, "NIFTY")[0] is None


def test_missing_greeks_falls_back_to_atm_with_flag():
    rows = _chain()
    for r in rows:
        r["call_options"].pop("option_greeks")
    c, _ = sc.pick_contract(rows, sc.CE, 25500, "NIFTY")
    assert c["strike"] == 25500 and c["delta_known"] is False


# ── P1: levels, estimates and execution ───────────────────────────
def _contract(entry=120.0, delta=0.55, spread=1.0):
    return {"ask": entry, "bid": entry - spread, "ltp": entry - spread / 2, "delta": delta, "delta_known": True}


def test_index_levels_are_exact_and_separate_from_premium_estimates():
    lv, _ = sc.build_levels(sc.CE, 25500, 20.0, _contract(), index="NIFTY")
    assert set(lv) >= {"index", "premium", "rr_gross", "rr_net", "costs"}
    assert lv["index"]["stop"] == 25480 and lv["index"]["t1"] == 25530 and lv["index"]["t2"] == 25560
    pe, _ = sc.build_levels(sc.PE, 25500, 20.0, _contract(), index="NIFTY")
    assert pe["index"]["stop"] == 25520 and pe["index"]["t1"] == 25470 and pe["index"]["t2"] == 25440
    p = lv["premium"]
    assert "delta-only" in p["method"] and p["entry"] == 120.0                 # entry is the observed ask
    for k in ("stop_est", "t1_est", "t2_est"):
        assert round(p[k] / 0.5) * 0.5 == p[k]                                 # no false precision


def test_gross_vs_net_rr_and_costs_reduce_it():
    lv, _ = sc.build_levels(sc.CE, 25500, 20.0, _contract(spread=3.0), index="NIFTY")
    assert lv["rr_net"] < lv["rr_gross"]
    wider, _ = sc.build_levels(sc.CE, 25500, 20.0, _contract(spread=3.0),
                               sc.ScalpSettings(slippage_pct=1.5, min_net_rr=0.0), index="NIFTY")
    assert wider["rr_net"] < lv["rr_net"]


def test_brokerage_included_only_when_lot_size_configured():
    base, _ = sc.build_levels(sc.CE, 25500, 20.0, _contract(), index="NIFTY")
    withlot, _ = sc.build_levels(sc.CE, 25500, 20.0, _contract(),
                                 sc.ScalpSettings(lot_size={"NIFTY": 75}, min_net_rr=0.0), "NIFTY")
    assert base["costs"]["brokerage_included"] is False and withlot["costs"]["brokerage_included"] is True
    assert withlot["rr_net"] < base["rr_net"]


def test_net_rr_gate_blocks_a_trade_that_only_works_gross():
    lv, why = sc.build_levels(sc.CE, 25500, 20.0, _contract(spread=8.0), sc.ScalpSettings(min_net_rr=1.0), "NIFTY")
    assert lv is None and "Net R:R" in why and "gross" in why


def test_gross_rr_gate_and_loss_cap():
    lv, why = sc.build_levels(sc.CE, 25500, 20.0, _contract(), sc.ScalpSettings(min_rr=5.0), "NIFTY")
    assert lv is None and "Gross R:R" in why
    lv, _ = sc.build_levels(sc.CE, 25500, 400.0, _contract(entry=50.0, delta=0.6, spread=0.2), index="NIFTY")
    assert lv["premium"]["loss_capped"] is True and lv["premium"]["stop_est"] == pytest.approx(32.5, abs=0.5)


# ── orchestration (pure) ──────────────────────────────────────────
def _chain_for(td):
    spot = float(td["close"].iloc[-1])
    return _chain(spot=int(round(spot / 50) * 50), chain_spot=spot)


def _loader(dte=2, calls=None, td=None):
    def f():
        if calls is not None:
            calls.append(1)
        return (_chain_for(td) if td is not None else _chain()), "2026-12-24", dte
    return f


def test_signal_end_to_end_and_deadline_matches_direction_read():
    td = _day(-4.0, 36)
    calls = []
    now = _close(td)
    r = sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(calls=calls, td=td), now)
    assert r["status"] == "SIGNAL" and r["direction"] == sc.PE and calls == [1]
    assert r["contract"]["instrument_key"].startswith("P")
    assert r["time_stop"] == r["since"] + timedelta(minutes=60)
    later = sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(td=td), now + timedelta(minutes=3))
    assert later["time_stop"] == r["time_stop"]                      # refresh does not extend the deadline


def test_quiet_index_makes_no_chain_call():
    td = _day(0.0, 30, noise=10.0)
    calls = []
    r = sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(calls=calls), _close(td))
    assert r["status"] == "NO_SIGNAL" and calls == []


def test_expiry_day_late_signal_is_cut():
    td = _day(-4.0, 63)
    s = sc.ScalpSettings(time_stop_bars=200)          # long window so the expiry-day cut-off is what decides
    r = sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(dte=0, td=td), _close(td), s)
    assert r["status"] == "NO_SIGNAL" and "Entry window closed" in r["reason"]
    r2 = sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(dte=2, td=td), _close(td), s)
    assert r2["status"] == "SIGNAL"


def test_chain_failure_and_stale_chain_are_fail_soft_with_reasons():
    td = _day(-4.0, 36)

    def boom():
        raise RuntimeError("429")
    r = sc.evaluate_index("NIFTY", _series(td), _series(td), boom, _close(td))
    assert r["status"] == "NO_SIGNAL" and "chain unavailable" in r["reason"]
    spot = float(td["close"].iloc[-1])
    r = sc.evaluate_index("NIFTY", _series(td), _series(td),
                          lambda: (_chain(spot=int(spot), chain_spot=spot * 1.01), "2026-12-24", 2), _close(td))
    assert r["status"] == "NO_SIGNAL" and "stale or mis-priced" in r["reason"] and r["direction"] == sc.PE


# ── P2: API budget ────────────────────────────────────────────────
@pytest.fixture
def fake_upstox(monkeypatch):
    import utils.upstox_client as uc
    calls = {"today": 0, "chain": 0, "expiry": 0, "warm": 0}
    td = _day(-4.0, 36)
    full = _series(td)

    monkeypatch.setattr(uc, "_INDEX_INSTRUMENT_KEYS", {"NIFTY": "N", "BANKNIFTY": "B", "SENSEX": "S"})
    monkeypatch.setattr(uc, "resolve_futures_instrument_key", lambda i: "F" + i)

    def intraday(key, unit="minutes", interval="5"):
        calls["today"] += 1
        return full[pd.DatetimeIndex(full.index).date == D0.date()]
    monkeypatch.setattr(uc, "_fetch_intraday_candles", intraday)

    def warm(key):
        calls["warm"] += 1
        return full[pd.DatetimeIndex(full.index).date != D0.date()]
    monkeypatch.setattr(sc, "_warmup_bars", warm)

    def expiry(i):
        calls["expiry"] += 1
        return "2026-12-24"
    monkeypatch.setattr(uc, "fetch_nearest_expiry", expiry)
    monkeypatch.setattr(sc, "_expiry_cached", expiry)

    def chain(key, exp):
        calls["chain"] += 1
        return _chain(spot=int(round(float(td["close"].iloc[-1]) / 50) * 50), chain_spot=float(td["close"].iloc[-1]))
    monkeypatch.setattr(uc, "_get_option_chain_with_retry", chain)
    return calls, _close(td)


def test_refresh_stays_within_nine_upstox_calls(fake_upstox):
    calls, now = fake_upstox
    out = sc.compute_index_scalps(now=now)
    assert set(out) == {"NIFTY", "BANKNIFTY", "SENSEX"}
    assert calls["today"] == 6                          # 2 per index (index + futures)
    assert calls["chain"] <= 3
    assert calls["today"] + calls["chain"] + calls["expiry"] <= 12     # 6 + 3 chains (+ uncached expiry in this stub)


def test_one_failing_index_does_not_affect_the_others(fake_upstox, monkeypatch):
    import utils.upstox_client as uc
    calls, now = fake_upstox
    real = uc._fetch_intraday_candles

    def flaky(key, unit="minutes", interval="5"):
        if key == "B":
            raise RuntimeError("boom")
        return real(key, unit, interval)
    monkeypatch.setattr(uc, "_fetch_intraday_candles", flaky)
    out = sc.compute_index_scalps(now=now)
    assert out["BANKNIFTY"]["status"] == "NO_SIGNAL" and out["NIFTY"]["status"] == "SIGNAL"


# ── 2026-12-28: window anchor and day change ──────────────────────
def test_window_never_starts_before_the_first_actionable_bar():
    td = _day(-4.0, 5)                                           # trend from the very first bar; now 09:40
    r = sc.evaluate_direction(_series(td), _series(td), _close(td))
    assert r["direction"] == sc.PE
    assert r["trend_since"] <= r["since"] and r["since"].time() >= time(9, 25)      # not 09:15
    assert r["time_stop"] == r["since"] + timedelta(minutes=60)
    assert r["time_stop"].time() >= time(10, 25)                                    # a full window is left


def test_day_change_is_versus_previous_session_close():
    td = _day(-4.0, 36)
    r = sc.evaluate_direction(_series(td), _series(td), _close(td))
    prev = float(_history()["close"].iloc[-1])
    assert r["prev_close"] == pytest.approx(prev)
    assert r["day_chg_pct"] == pytest.approx(round((r["close"] / prev - 1) * 100, 2))
    assert r["day_chg_pct"] < 0


# ── window anchor, CMP basis, delta gate, agreement, entry anchor ─
def test_no_window_until_a_bar_closes_at_or_after_the_gate():
    s = sc.ScalpSettings(max_extension_atr=99.0, min_bars=1)
    td = _day(-20.0, 2)                                           # latest bar closes 09:25, clock 09:31
    r = sc.evaluate_direction(_series(td), _series(td), _now(9, 31), s)
    assert r["direction"] is None and "Waiting for the first completed bar" in r["blocked"]
    assert r["since"] is None and r["time_stop"] is None and r["trend_since"] is not None
    td3 = _day(-20.0, 3)                                          # 09:25 bar closes 09:30
    q = sc.evaluate_direction(_series(td3), _series(td3), _close(td3), s)
    assert q["since"] == td3.index[-1] and q["trend_since"] == r["trend_since"]


@pytest.mark.parametrize("prev", [None, 0, -1, float("nan"), float("inf"), "x"])
def test_day_change_rejects_invalid_prior_close(prev):
    assert sc.day_change_pct(100.0, prev) is None


def test_nan_prior_close_gives_none_and_blocked_reads_still_have_cmp():
    td = _day(-4.0, 36)
    s = _series(td)
    s.loc[_history().index[-1], "close"] = float("nan")
    r = sc.evaluate_direction(s, None, _close(td))
    assert r["prev_close"] is None and r["day_chg_pct"] is None
    stale = sc.evaluate_direction(_series(td), None, _close(td, 30))
    assert "Stale" in stale["blocked"] and stale["close"] == float(td["close"].iloc[-1])


def test_assumed_delta_cannot_qualify_a_trade():
    c = dict(_contract(), delta=None, delta_known=False)
    lv, why = sc.build_levels(sc.CE, 25500, 20.0, c, index="NIFTY")
    assert lv is None and "No delta" in why


def test_agreement_counts_votes_on_the_selected_side():
    votes = {"a": 1, "b": 1, "c": 1, "d": -1}
    assert sc.agreement(votes, sc.CE) == (3, sc.CE) and sc.agreement(votes, sc.PE) == (1, sc.PE)
    assert sc.agreement(votes) == (3, sc.CE) and sc.agreement({"a": 1, "b": -1}) == (1, None)


def test_entry_is_locked_for_the_window_and_marked_at_the_bid():
    td = _day(-4.0, 36)
    rows = _chain_for(td)
    r = sc.evaluate_index("NIFTY", _series(td), _series(td), _loader(td=td), _close(td))
    anchors: dict = {}
    first = sc.anchor_entry(copy.deepcopy(r), rows, _close(td), anchors)
    moved = copy.deepcopy(r)
    moved["contract"]["strike"] += 100
    moved["levels"]["premium"]["entry"] += 9
    later = sc.anchor_entry(moved, rows, _close(td, 3), anchors)
    assert later["contract"] == first["contract"] and later["levels"] == first["levels"]
    assert later["entry_seen_at"] == _close(td)
    assert later["pnl"] == round(later["current_premium"] - first["levels"]["premium"]["entry"], 2)
    assert sc.anchor_entry(copy.deepcopy(r), [], _close(td), anchors)["pnl"] is None


# ── opposing fair value gap ───────────────────────────────────────
def _ohlc(rows):
    t0 = datetime.combine(D0.date(), time(9, 15))
    return pd.DataFrame(rows, columns=["high", "low"], index=[t0 + i * BAR for i in range(len(rows))])


def test_opposing_fvg_found_shrunk_and_filled():
    gap = [(130, 120), (121, 105), (108, 100)]                    # bearish gap 108-120
    g = sc.opposing_fvg(_ohlc(gap), sc.CE, 104.0, 10.0, sc.DEFAULT_SETTINGS)
    assert (g["low"], g["high"], g["pts"]) == (108, 120, 4)
    assert sc.opposing_fvg(_ohlc(gap), sc.PE, 104.0, 10.0, sc.DEFAULT_SETTINGS) is None
    part = sc.opposing_fvg(_ohlc(gap + [(112, 101)]), sc.CE, 104.0, 10.0, sc.DEFAULT_SETTINGS)
    assert part["low"] == 112
    assert sc.opposing_fvg(_ohlc(gap + [(120, 101)]), sc.CE, 104.0, 10.0, sc.DEFAULT_SETTINGS) is None


def test_bullish_gap_opposes_a_pe():
    g = sc.opposing_fvg(_ohlc([(100, 90), (116, 99), (125, 112)]), sc.PE, 118.0, 10.0, sc.DEFAULT_SETTINGS)
    assert (g["low"], g["high"], g["pts"]) == (100, 112, 6)


def test_fvg_caps_targets_and_rejects_when_there_is_no_room():
    def gap(pts):
        return {"low": 25500 + pts, "high": 25510 + pts, "pts": pts, "formed": None}
    lv, _ = sc.build_levels(sc.CE, 25500, 20.0, _contract(), index="NIFTY", fvg=gap(40))
    assert lv["index"]["t1"] == 25530 and lv["index"]["t2"] == 25540 and lv["index"]["fvg"]
    for pts in (0, 10):
        lv, why = sc.build_levels(sc.CE, 25500, 20.0, _contract(), index="NIFTY", fvg=gap(pts))
        assert lv is None and "FVG" in why
    lv, _ = sc.build_levels(sc.CE, 25500, 20.0, _contract(), index="NIFTY", fvg=gap(100))
    assert lv["index"]["t2"] == 25560 and lv["index"]["fvg"] is None
