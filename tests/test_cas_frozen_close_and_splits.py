"""Follow-ups to the CAS schedule commit: frozen-price handling, auction close
as the daily close, and split/bonus adjustment of portfolio positions."""
from datetime import date, datetime, time

import pandas as pd
import pytest

from utils import auction_close as ac
from utils import corporate_actions as ca
from utils import market_session as ms

UNI = frozenset({"RELIANCE", "TCS"})          # CAS (F&O-list) stocks
DAY = date(2026, 12, 2)                         # Wed, CAS-v1: CTS ends 15:15, auction done 15:35


def _dt(h, m):
    return datetime(2026, 12, 2, h, m)


@pytest.fixture(autouse=True)
def _clean():
    ac._FINAL.clear()
    yield
    ac._FINAL.clear()


# ── frozen symbols ───────────────────────────────────────────────────────────

def test_frozen_symbols_only_cas_stocks_inside_the_auction():
    syms = ["RELIANCE", "TCS", "SMALLCAP"]
    assert ms.frozen_symbols(syms, _dt(15, 20), UNI) == {"RELIANCE", "TCS"}
    assert ms.frozen_symbols(syms, _dt(15, 10), UNI) == frozenset()   # still trading
    assert ms.frozen_symbols(syms, _dt(15, 36), UNI) == frozenset()   # auction done
    assert ms.frozen_symbols(["RELIANCE.NS"], _dt(15, 20), UNI) == {"RELIANCE.NS"}


def test_cas_universe_failure_fails_open(monkeypatch):
    import utils.upstox_client as up
    monkeypatch.setattr(up, "fo_eligible_symbols", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(ms, "_uni_cache", {"t": 0.0, "v": frozenset()})
    assert ms.cas_universe() == frozenset()
    assert ms.frozen_symbols(["RELIANCE"], _dt(15, 20)) == frozenset()


# ── auction close classification ─────────────────────────────────────────────

def test_classify_frozen_and_intraday_are_not_final():
    assert ac.classify_quote({}, _dt(15, 20), True) == (False, "frozen")
    assert ac.classify_quote({}, _dt(11, 0), True) == (False, "intraday")
    assert ac.classify_quote({}, _dt(15, 40), False) == (False, "non_cas")


def test_classify_final_sources():
    assert ac.classify_quote({"ltt": _dt(15, 31)}, _dt(15, 36), True) == (True, "auction")
    assert ac.classify_quote({}, _dt(15, 36), True) == (True, "ltp_post_cas")
    # last trade still pre-auction: wait, then accept after the grace period
    pre = {"ltt": _dt(15, 14)}
    assert ac.classify_quote(pre, _dt(15, 36), True) == (False, "pre_auction_ltp")
    assert ac.classify_quote(pre, _dt(15, 41), True) == (True, "ltp_no_auction")


def test_apply_marks_final_extends_ohlc_and_locks():
    q = {"RELIANCE": {"date": DAY, "open": 100, "high": 105, "low": 99, "close": 107,
                      "volume": 1, "ltt": _dt(15, 31)}}
    out = ac.apply_to_live_quotes(q, _dt(15, 36), UNI)
    r = out["RELIANCE"]
    assert r["close_source"] == "auction" and r["high"] == 107 and r["low"] == 99
    assert q["RELIANCE"]["high"] == 105                      # input not mutated
    assert ac.is_final("RELIANCE", DAY)
    # a later stray quote must not overwrite the auction close
    assert ac.apply_to_live_quotes(q, _dt(15, 40), UNI) == {}


def test_apply_does_not_lock_a_stale_bar():
    q = {"RELIANCE": {"date": date(2026, 12, 1), "close": 100, "high": 101, "low": 99}}
    out = ac.apply_to_live_quotes(q, _dt(15, 36), UNI)
    assert out["RELIANCE"]["close_source"] == "stale_bar"
    assert not ac.is_final("RELIANCE", DAY)


def test_apply_does_not_lock_before_final():
    q = {"TCS": {"date": DAY, "close": 50, "high": 51, "low": 49}}
    ac.apply_to_live_quotes(q, _dt(15, 20), UNI)
    assert not ac.is_final("TCS", DAY)


# ── live refetch selection ───────────────────────────────────────────────────

def _bars(n=3):
    idx = pd.to_datetime([pd.Timestamp(date.today()) - pd.Timedelta(days=i) for i in range(n)][::-1])
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)


def test_missing_today_bar_skips_frozen_symbols_patched_after_the_freeze(monkeypatch):
    import utils.history_store as hs
    from utils import scanner_engine as se
    now = datetime.combine(date.today(), time(15, 25))     # freeze began 15:15 -> 600s ago
    data = {"RELIANCE": _bars(), "TCS": _bars(), "SMALL": _bars()}
    monkeypatch.setattr(ms, "frozen_symbols", lambda syms, dt, u=None: frozenset(s for s in syms if s in UNI))
    monkeypatch.setattr(hs, "get_live_fetch_age", lambda src, syms: {
        "RELIANCE": 120.0,    # patched 15:23, after the freeze  -> skip
        "TCS": 900.0,         # patched 15:10, BEFORE the freeze -> must refetch once
        "SMALL": 300.0,       # not frozen, stale                -> refetch
    })
    got = set(se._missing_today_bar(data, list(data), now=now))
    assert got == {"TCS", "SMALL"}


def test_missing_today_bar_skips_final_symbols(monkeypatch):
    import utils.history_store as hs
    from utils import scanner_engine as se
    now = datetime.combine(date.today(), time(15, 38))
    ac.mark_final("RELIANCE", date.today(), "auction")
    data = {"RELIANCE": _bars(), "SMALL": _bars()}
    monkeypatch.setattr(ms, "frozen_symbols", lambda *a, **k: frozenset())
    monkeypatch.setattr(hs, "get_live_fetch_age", lambda src, syms: {s: 500.0 for s in syms})
    assert set(se._missing_today_bar(data, list(data), now=now)) == {"SMALL"}


# ── scheduler chunk filter ───────────────────────────────────────────────────

def test_scheduler_skips_only_already_scored_frozen_symbols(monkeypatch):
    from scheduler import scan_worker as sw
    monkeypatch.setattr(sw, "now_ist", lambda: _dt(15, 20))
    monkeypatch.setattr(ms, "cas_universe", lambda: UNI)
    merged = {"RELIANCE": {}, "TCS": {}, "SMALL": {}}
    out = sw._cas_filter_chunk(["RELIANCE", "TCS", "SMALL"], merged, {"RELIANCE"}, set())
    assert out == ["TCS", "SMALL"]          # RELIANCE already scored frozen; TCS not yet


def test_scheduler_rescores_when_final_close_not_yet_confirmed(monkeypatch):
    from scheduler import scan_worker as sw
    monkeypatch.setattr(sw, "now_ist", lambda: _dt(15, 38))
    monkeypatch.setattr(ms, "cas_universe", lambda: UNI)
    ac.mark_final("RELIANCE", DAY, "auction")
    merged = {"RELIANCE": {}, "TCS": {}}
    # RELIANCE: final + already scored on it -> skip. TCS: not final -> score.
    assert sw._cas_filter_chunk(["RELIANCE", "TCS"], merged, set(), {"RELIANCE"}) == ["TCS"]


def test_scheduler_note_scored():
    from scheduler import scan_worker as sw
    fz, fin = set(), set()
    sw._cas_note_scored("A", {"PricePhase": "CAS"}, fz, fin)
    sw._cas_note_scored("B", {"PricePhase": "CLOSE_FINAL", "CloseSource": "auction"}, fz, fin)
    sw._cas_note_scored("C", {"PricePhase": "CLOSE_FINAL", "CloseSource": "pre_auction_ltp"}, fz, fin)
    assert fz == {"A"} and fin == {"B"}


# ── Upstox last-trade-time parsing ───────────────────────────────────────────

def test_parse_last_trade_time():
    from utils.upstox_client import _parse_last_trade_time as p
    # 2026-12-02 15:31:00 IST == 10:01:00 UTC
    ms_epoch = int(datetime(2026, 12, 2, 10, 1).replace(tzinfo=__import__("datetime").timezone.utc).timestamp() * 1000)
    assert p(ms_epoch) == _dt(15, 31)
    assert p(str(ms_epoch)) == _dt(15, 31)
    assert p("2026-12-02T15:31:00+05:30") == _dt(15, 31)
    assert p(None) is None and p("garbage") is None and p(0) is None


# ── split / bonus adjustment ─────────────────────────────────────────────────

POS = {"id": 7, "symbol": "abc", "entry_date": date(2026, 6, 1), "qty": 100,
       "entry_price": 1000.0, "initial_stop": 900.0}


def test_bonus_1_to_1_is_a_2_for_1_factor():
    p = ca.plan_adjustment(POS, {date(2026, 11, 20): 2.0}, DAY)
    assert (p["new_qty"], p["new_entry"], p["new_stop"]) == (200.0, 500.0, 450.0)
    assert p["new_qty"] * p["new_entry"] == p["old_qty"] * p["old_entry"]   # cost basis kept
    assert p["symbol"] == "ABC"


def test_events_before_or_on_entry_future_or_applied_are_ignored():
    assert ca.plan_adjustment(POS, {date(2026, 5, 1): 2.0}, DAY) is None          # before entry
    assert ca.plan_adjustment(POS, {date(2026, 6, 1): 2.0}, DAY) is None          # entry == ex-date
    assert ca.plan_adjustment(POS, {date(2026, 12, 9): 2.0}, DAY) is None         # not yet ex
    assert ca.plan_adjustment(POS, {date(2026, 11, 20): 2.0}, DAY, {date(2026, 11, 20)}) is None
    assert ca.plan_adjustment(POS, {date(2026, 11, 20): 1.004}, DAY) is None      # noise


def test_two_events_compound_and_reverse_split():
    p = ca.plan_adjustment(POS, {date(2026, 8, 1): 2.0, date(2026, 11, 1): 5.0}, DAY)
    assert p["factor"] == 10.0 and p["new_qty"] == 1000.0 and p["new_entry"] == 100.0
    r = ca.plan_adjustment(POS, {date(2026, 11, 1): 0.1}, DAY)
    assert r["new_qty"] == 10.0 and r["new_entry"] == 10000.0 and r["new_stop"] == 9000.0


def test_unusable_positions_are_skipped():
    for bad in ({**POS, "entry_date": None}, {**POS, "qty": 0}, {**POS, "entry_price": None}):
        assert ca.plan_adjustment(bad, {date(2026, 11, 20): 2.0}, DAY) is None


def test_missing_stop_stays_none():
    p = ca.plan_adjustment({**POS, "initial_stop": None}, {date(2026, 11, 20): 2.0}, DAY)
    assert p["new_stop"] is None


@pytest.fixture
def _db(monkeypatch):
    monkeypatch.setattr(ca, "_last_sync", None)
    calls = {"applied": []}
    monkeypatch.setattr(ca, "_ensure_table", lambda: None)
    monkeypatch.setattr(ca, "_load_open_positions",
                        lambda: [dict(POS), {**POS, "id": 8, "symbol": "FAIL"}, {**POS, "id": 9, "symbol": "NONE"}])
    monkeypatch.setattr(ca, "_load_applied", lambda: {})
    monkeypatch.setattr(ca, "_apply_plan", lambda plan: calls["applied"].append(plan["position_id"]) or True)
    return calls


def test_sync_applies_and_isolates_failures(_db):
    def fetch(sym):
        if sym == "FAIL":
            raise RuntimeError("yahoo down")
        return {date(2026, 11, 20): 2.0} if sym == "ABC" else {}
    out = ca.sync_portfolio_corporate_actions(today=DAY, fetch=fetch)
    assert [p["position_id"] for p in out] == [7] and _db["applied"] == [7]
    assert ca._last_sync is None            # a lookup failed -> retry later today


def test_sync_runs_once_per_day_when_clean(_db):
    fetch = lambda s: {date(2026, 11, 20): 2.0} if s == "ABC" else {}
    ca.sync_portfolio_corporate_actions(today=DAY, fetch=fetch)
    assert ca._last_sync == DAY
    assert ca.sync_portfolio_corporate_actions(today=DAY, fetch=fetch) == []
    assert len(_db["applied"]) == 1
    assert len(ca.sync_portfolio_corporate_actions(today=DAY, fetch=fetch, force=True)) == 1


def test_sync_never_raises(monkeypatch):
    monkeypatch.setattr(ca, "_last_sync", None)
    monkeypatch.setattr(ca, "_ensure_table", lambda: (_ for _ in ()).throw(RuntimeError("no db")))
    assert ca.sync_portfolio_corporate_actions(today=DAY) == []


# ── _apply_plan transaction behaviour (fake connection) ──────────────────────

class _Cur:
    def __init__(self, log, conflict_on=None):
        self.log, self.conflict_on, self.rowcount = log, conflict_on, 1

    def execute(self, sql, params=()):
        self.log.append((sql.split()[0], params))
        self.rowcount = 0 if (self.conflict_on and self.conflict_on in params) else 1


class _Conn:
    def __init__(self, conflict_on=None):
        self.log, self.rolled_back, self.conflict_on = [], False, conflict_on

    def cursor(self):
        return _Cur(self.log, self.conflict_on)

    def rollback(self):
        self.rolled_back = True


def _fake_db(monkeypatch, conn):
    import contextlib
    from utils import db

    @contextlib.contextmanager
    def _c():
        yield conn
    monkeypatch.setattr(db, "connection", _c)


def test_apply_plan_logs_each_event_then_updates_position(monkeypatch):
    conn = _Conn()
    _fake_db(monkeypatch, conn)
    plan = ca.plan_adjustment(POS, {date(2026, 8, 1): 2.0, date(2026, 11, 1): 5.0}, DAY)
    assert ca._apply_plan(plan) is True
    kinds = [k for k, _ in conn.log]
    assert kinds == ["INSERT", "INSERT", "UPDATE"] and not conn.rolled_back
    upd = conn.log[-1][1]
    assert upd[:3] == (1000.0, 100.0, 90.0) and upd[4] == 7


def test_apply_plan_backs_out_when_already_logged(monkeypatch):
    conn = _Conn(conflict_on=date(2026, 11, 1))
    _fake_db(monkeypatch, conn)
    plan = ca.plan_adjustment(POS, {date(2026, 8, 1): 2.0, date(2026, 11, 1): 5.0}, DAY)
    assert ca._apply_plan(plan) is False and conn.rolled_back
    assert "UPDATE" not in [k for k, _ in conn.log]
