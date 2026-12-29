"""Fast reversal path: a steady fall followed by a sharp recovery, and its mirror image."""
from datetime import datetime, timedelta

import pandas as pd
import pytest

from utils import index_scalp_reversal as rev

OPEN = datetime(2026, 12, 29, 9, 15)


def _bars(sign=1, burst=(12, 14, 14, 12, 8, 8), volume=5000, fall=3.0):
    closes, px = [], 1000.0
    for i in range(45):                       # steady fall with small noise
        px -= fall if i % 4 else -1.0
        closes.append(px)
    for step in burst:
        px += step
        closes.append(px)
    closes = [1000 + sign * (c - 1000) for c in closes]
    opens = [closes[0]] + closes[:-1]
    idx = pd.DatetimeIndex([OPEN + timedelta(minutes=i) for i in range(len(closes))])
    df = pd.DataFrame({"open": opens, "close": closes}, index=idx)
    df["high"], df["low"] = df[["open", "close"]].max(axis=1) + 1, df[["open", "close"]].min(axis=1) - 1
    df["volume"] = [1000] * 45 + [volume] * len(burst)
    return df


def _scan(df, fut=None):
    """Signals seen minute by minute."""
    fut = df if fut is None else fut
    found = []
    for i in range(20, len(df) + 1):
        out = rev.scan(df.iloc[:i], fut.iloc[:i], (df.index[i - 1] + rev.MINUTE).to_pydatetime())
        found.append(out)
    return found


@pytest.mark.parametrize("sign,direction,watch,regime", [
    (1, "CE", "BEARISH_TO_BULLISH_WATCH", "BULLISH"), (-1, "PE", "BULLISH_TO_BEARISH_WATCH", "BEARISH")])
def test_reversal_is_watched_then_confirmed_symmetrically(sign, direction, watch, regime):
    reads = _scan(_bars(sign))
    regimes = [r["regime"] for r in reads]
    signals = [r["signal"] for r in reads if r["signal"]]
    assert signals and {s["direction"] for s in signals} == {direction}
    assert regimes.index(watch) < next(i for i, r in enumerate(reads) if r["signal"])
    assert reads[-1]["regime"] == regime


@pytest.mark.parametrize("kw", [{"volume": 1000}, {"burst": (3, 3, 3, 3)}, {"burst": (12, 14, -20, -20)}])
def test_no_signal_without_volume_displacement_or_follow_through(kw):
    df = _bars(**kw)
    assert not any(r["signal"] for r in _scan(df.iloc[:49] if "volume" in kw else df))


def test_no_signal_without_futures():
    df = _bars()
    assert rev.scan(df, None, (df.index[-1] + rev.MINUTE).to_pydatetime())["signal"] is None


def _read(df, **dr):
    from utils import index_scalp as sc
    base = {"direction": None, "blocked": "No agreement", "atr": 20.0, "feed_notes": [], **dr}
    S = sc.ScalpSettings(fvg_filter=False)
    reads = [rev.apply(base, lambda futures, i=i: df.iloc[:i], df, (df.index[i - 1] + rev.MINUTE).to_pydatetime(), S)
             for i in range(30, len(df) + 1)]
    return reads


def test_overlay_issues_ce_without_trend_votes_and_holds_back_the_old_direction():
    hit = [r for r in _read(_bars()) if r.get("path") == "reversal"]
    assert hit and hit[0]["direction"] == "CE" and hit[0]["blocked"] is None
    old = _read(_bars(), direction="PE", blocked=None)[-1]
    assert old["direction"] != "PE"


# ── suppression, incremental engine, caching ──────────────────────
def _at(df, i):
    return (df.index[i - 1] + rev.MINUTE).to_pydatetime()


def _watch_points(df):
    return [i for i in range(30, len(df) + 1) if rev.scan(df.iloc[:i], df.iloc[:i], _at(df, i))["watch"]]


@pytest.mark.parametrize("sign,new,old", [(1, "CE", "PE"), (-1, "PE", "CE")])
def test_watch_suppresses_the_old_direction_and_issues_nothing_new(sign, new, old):
    from utils import index_scalp as sc
    df, S = _bars(sign), sc.ScalpSettings(fvg_filter=False)
    watching = _watch_points(df)
    assert watching
    base = {"blocked": None, "atr": 20.0, "feed_notes": []}
    for i in watching:
        load = lambda futures, i=i: df.iloc[:i]
        held = rev.apply(dict(base, direction=old), load, df, _at(df, i), S)
        assert held["direction"] is None and "reversal watch" in held["blocked"] and held["suppressed"] == old
        quiet = rev.apply(dict(base, direction=None), load, df, _at(df, i), S)
        assert quiet["direction"] is None and quiet.get("path") is None          # never an automatic opposite
        assert rev.apply(dict(base, direction=new), load, df, _at(df, i), S)["direction"] == new
    off = rev.ReversalSettings(suppress_on_watch=False)
    i = watching[0]
    assert rev.apply(dict(base, direction=old), lambda futures: df.iloc[:i], df, _at(df, i), S, off)["direction"] == old


def test_failed_candidate_restores_normal_qualification():
    from utils import index_scalp as sc
    df = _bars(burst=(12, 14, 14, 12, -40, -10, -5))
    watching = _watch_points(df)
    assert watching and max(watching) < len(df)
    S = sc.ScalpSettings(fvg_filter=False)
    after = rev.apply({"direction": "PE", "blocked": None, "atr": 20.0, "feed_notes": []},
                      lambda futures: df, df, _at(df, len(df)), S)
    assert after["direction"] == "PE" and after["suppressed"] is None


def test_confirmed_direction_is_frozen_while_the_opposite_is_watched():
    R = rev.DEFAULT
    s = rev.Session(R)
    for i in range(30):
        s._append(OPEN + timedelta(minutes=i), 101.0, 99.0, 100.0 + i)        # closes above EMA9
    s.held, s.pending, s._done = (-1, 500.0), (1, 28, 20), 29                 # held bearish, watching bullish
    s._step(29, lambda: None, OPEN + timedelta(hours=2), [False])
    assert s.held == (-1, 500.0) and s.wrong == 0


def _random_day(seed, n=300):
    import numpy as np
    r = np.random.default_rng(seed)
    step = r.normal(0, 4, n) + np.repeat(r.choice([-4, -2, 2, 4], n // 20), 20)
    step[r.choice(n, 12, replace=False)] *= 8
    close = 25000 + step.cumsum()
    idx = pd.DatetimeIndex([OPEN + timedelta(minutes=i) for i in range(n)])
    df = pd.DataFrame({"open": np.r_[close[0], close[:-1]], "close": close}, index=idx)
    df["high"] = df[["open", "close"]].max(axis=1) + r.random(n) * 3
    df["low"] = df[["open", "close"]].min(axis=1) - r.random(n) * 3
    df["volume"] = r.integers(500, 3000, n) * np.where(r.random(n) < 0.15, 5, 1)
    return df


@pytest.mark.parametrize("seed", range(6))
def test_incremental_state_equals_a_read_from_scratch(seed):
    df, session = _random_day(seed), rev.Session()
    for i in range(20, len(df) + 1):
        now = _at(df, i)
        got = session.update(df.iloc[:i], lambda: df.iloc[:i], now)
        if i % 7 == 0 or got["signal"] or got["watch"]:
            assert got == rev.scan(df.iloc[:i], df.iloc[:i], now)


def test_revised_bar_rebuilds_the_state():
    df, session = _random_day(1), rev.Session()
    session.update(df.iloc[:200], lambda: df, _at(df, 200))
    fixed = df.copy()
    fixed.iloc[199, fixed.columns.get_loc("close")] += 25
    assert session.update(fixed.iloc[:201], lambda: fixed.iloc[:201], _at(df, 201)) == \
        rev.scan(fixed.iloc[:201], fixed.iloc[:201], _at(df, 201))


def test_futures_are_requested_only_for_bars_that_need_them():
    df, session, asked = _bars(), rev.Session(), []
    for i in range(20, len(df) + 1):
        session.update(df.iloc[:i], lambda i=i: asked.append(i) or df.iloc[:i], _at(df, i))
    assert asked and min(asked) > 45 and len(asked) <= 6          # none in the fall, a few in the burst
    n = len(asked)
    calm = df.copy()
    for k in range(10):                                           # flat bars after the burst
        ts, px = calm.index[-1] + rev.MINUTE, calm["close"].iloc[-1]
        calm.loc[ts] = {"open": px, "close": px, "high": px + 1, "low": px - 1, "volume": 1000}
        session.update(calm, lambda: asked.append(0) or calm, _at(calm, len(calm)))
    assert len(asked) == n


def test_one_minute_bars_are_fetched_once_per_completed_candle(monkeypatch):
    rev.reset_caches()
    df, calls, clock = _bars(), [], [1000.0]
    monkeypatch.setattr(rev._time, "monotonic", lambda: clock[0])
    fetch = lambda: calls.append(1) or df.iloc[:40]
    now = _at(df, 40)
    for seconds in (10, 10, 29):
        clock[0] += seconds
        rev.cached_bars("K", now + timedelta(seconds=seconds), fetch)
    assert len(calls) == 1
    rev.cached_bars("K", now + rev.MINUTE + timedelta(seconds=10), fetch)                 # a new candle is due
    rev.cached_bars("K", now + rev.MINUTE + timedelta(seconds=10), fetch)                 # not published yet: throttled
    assert len(calls) == 2
    clock[0] += 11
    assert len(rev.cached_bars("K", now + rev.MINUTE + timedelta(seconds=10), lambda: pd.DataFrame())) == 40    # failure keeps last good
    rev.reset_caches()


def test_tally_counts_only_granted_requests_in_this_thread():
    from utils.upstox_budget import UpstoxBudget, tally
    b = UpstoxBudget()
    with tally() as counts:
        b.acquire("intraday")
        b.acquire("intraday")
        b.acquire("option_chain")
    b.acquire("intraday")
    assert counts == {"intraday": 2, "option_chain": 1}


# ── data-integrity safeguards ─────────────────────────────────────
def _has_signal(df, fut):
    return any(r["signal"] for r in _scan(df, fut))


def test_futures_from_the_wrong_contract_are_refused():
    df = _bars()
    wrong = df.copy()
    wrong[["open", "high", "low", "close"]] *= 1.10
    assert not _has_signal(df, wrong)


def test_futures_stamped_off_the_index_bars_are_refused():
    df = _bars()
    shifted = df.copy()
    shifted.index = shifted.index + timedelta(seconds=30)
    assert not _has_signal(df, shifted)


@pytest.mark.parametrize("missing", [slice(20, 44), slice(46, 48), slice(5, 20)])
def test_volume_and_vwap_need_complete_enough_futures(missing):
    df = _bars()
    assert _has_signal(df, df)
    assert not _has_signal(df, df.drop(df.index[missing]))


def test_zero_volume_in_the_burst_is_not_averaged_away():
    df = _bars()
    fut = df.copy()
    fut.loc[fut.index[45:], "volume"] = [50000, 0, 50000, 0, 50000, 0]
    assert not _has_signal(df, fut)


@pytest.mark.parametrize("gap", ["empty", "stale", "error"])
def test_watch_survives_unusable_data_until_it_expires(gap):
    from utils import index_scalp as sc
    rev.reset_caches()
    df, S = _bars(), sc.ScalpSettings(fvg_filter=False)
    i = _watch_points(df)[0]
    state = {"frame": df.iloc[:i]}

    def load(futures):
        if isinstance(state["frame"], Exception):
            raise state["frame"]
        return state["frame"]
    load.key = "gap-" + gap
    base = {"direction": "PE", "blocked": None, "atr": 20.0, "feed_notes": []}
    assert rev.apply(dict(base), load, df, _at(df, i), S)["direction"] is None
    state["frame"] = {"empty": pd.DataFrame(), "stale": df.iloc[:20], "error": RuntimeError("feed")}[gap]
    during = rev.apply(dict(base), load, df, _at(df, i) + timedelta(seconds=40), S)
    assert during["direction"] is None and during["suppressed"] == "PE"
    assert rev.apply(dict(base), load, df, _at(df, i) + timedelta(minutes=6), S)["direction"] == "PE"
    rev.reset_caches()


@pytest.mark.parametrize("change", ["revised", "backfilled"])
def test_revised_or_backfilled_futures_replay_the_day(change, monkeypatch):
    replays = []
    reset = rev.Session.reset
    monkeypatch.setattr(rev.Session, "reset", lambda self: (replays.append(1), reset(self)))
    df = _bars()
    before = df.copy()
    if change == "revised":
        before["volume"] = 1000                               # burst volume not yet reported
    else:
        before = before.drop(before.index[10:13])              # a hole in the middle, filled later
    session, requests = rev.Session(), []

    def feed(i):                                              # wrong on the first request, corrected afterwards
        requests.append(i)
        return (before if len(requests) == 1 else df).loc[:df.index[i - 1]]
    for i in range(20, len(df) + 1):
        got = session.update(df.iloc[:i], lambda i=i: feed(i), _at(df, i))
    assert len(requests) >= 2 and len(replays) >= 2             # construction, then the replay
    fresh = rev.scan(df, df, _at(df, len(df)))
    assert (got["regime"], got["held"], got["signal"]) == (fresh["regime"], fresh["held"], fresh["signal"])


def test_a_forming_candle_is_never_served_as_finished():
    rev.reset_caches()
    df = _bars()
    t = df.index[40]
    forming = df.iloc[:41].copy()
    forming.loc[t, "volume"] = 10
    early = rev.cached_bars("F", (t + timedelta(seconds=20)).to_pydatetime(), lambda: forming)
    assert t not in early.index
    rev._BARS["F"] = (*rev._BARS["F"][:2], float("-inf"))      # past the throttle
    later = rev.cached_bars("F", (t + timedelta(seconds=70)).to_pydatetime(), lambda: df.iloc[:42])
    assert later.loc[t, "volume"] == df.loc[t, "volume"]
    rev.reset_caches()
