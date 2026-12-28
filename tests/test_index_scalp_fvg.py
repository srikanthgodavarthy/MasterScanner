"""Index Scalp FVG targets: room tiers, buffer, metadata, point-in-time and live/replay parity."""
from dataclasses import replace
from datetime import datetime, time, timedelta

import pandas as pd
import pytest

from test_index_scalp import BAR, D0, _after, _bars, _chain_for, _contract, _day, _history, _series
from utils import index_scalp as sc
from utils import index_scalp_persistence as persist
from utils import index_scalp_replay as rp

S = sc.DEFAULT_SETTINGS
ATR, REF = 20.0, 25500.0        # stop 20, T1 30 (min 24), T2 60 (min 40), buffer 2


def _gap(pts, width=10.0, direction=sc.CE):
    lo = REF + pts if direction == sc.CE else REF - pts - width
    return {"low": lo, "high": lo + width, "pts": pts, "gap_width": width}


@pytest.mark.parametrize("direction,sign", [(sc.CE, 1), (sc.PE, -1)])
@pytest.mark.parametrize("pts,t1,t2", [
    (100, 30, 60), (62, 30, 60),            # room beyond T2 + buffer: both kept
    (61, 30, 59), (50, 30, 48), (42, 30, 40),   # between: T1 kept, T2 capped
    (41, 30, None), (32, 30, None),         # capped T2 would be too close to T1
    (31, 29, None), (26, 24, None),         # T1 capped, T2 unavailable
])
def test_room_tiers(direction, sign, pts, t1, t2):
    lv, why = sc.apply_fvg_target_cap(direction, REF, ATR, _gap(pts, direction=direction), S)
    assert lv, why
    assert lv["t1"] == REF + sign * t1
    assert lv["t2"] == (None if t2 is None else REF + sign * t2)
    assert lv["t2"] != lv["t1"]
    assert lv["t2_status"] == (sc.T2_UNAVAILABLE if t2 is None else None)
    assert (lv["t1_fvg_adjusted"], lv["t2_fvg_adjusted"]) == (t1 < 30, t2 is not None and t2 < 60)


@pytest.mark.parametrize("pts", [25.9, 10, 1, 0])
def test_too_little_room_rejects(pts):
    lv, why = sc.apply_fvg_target_cap(sc.CE, REF, ATR, _gap(pts), S)
    assert lv is None and "FVG" in why


def test_no_gap_and_configurable_buffer():
    lv, _ = sc.apply_fvg_target_cap(sc.CE, REF, ATR, None, S)
    assert (lv["t1"], lv["t2"], lv["fvg_buffer_pts"]) == (REF + 30, REF + 60, 0)
    none = replace(S, fvg_buffer_atr=0.0)
    assert sc.apply_fvg_target_cap(sc.CE, REF, ATR, _gap(50), none)[0]["t2"] == REF + 50
    by_width = replace(S, fvg_buffer_atr=0.0, fvg_buffer_gap_frac=0.5)
    assert sc.apply_fvg_target_cap(sc.CE, REF, ATR, _gap(50, width=8), by_width)[0]["t2"] == REF + 46


def test_live_premiums_have_no_t2_when_unavailable():
    lv, why = sc.build_levels(sc.CE, REF, ATR, _contract(), index="NIFTY", fvg=_gap(32))
    assert lv, why
    assert lv["index"]["t2"] is None and lv["premium"]["t2_est"] is None and lv["premium"]["t1_est"]


# ── detection: metadata and point in time ─────────────────────────
def _ohlc(rows, t0=datetime(2026, 12, 22, 10, 0)):
    return pd.DataFrame(rows, columns=["high", "low"], index=[t0 + i * BAR for i in range(len(rows))])


GAP = [(130, 120), (121, 105), (108, 100)]          # bearish gap 108-120, formed on the third bar


def test_fvg_metadata():
    day1 = _ohlc(GAP + [(111, 101), (107, 100)], datetime(2026, 12, 21, 10, 0))
    day2 = _ohlc([(106, 100)])
    g = sc.opposing_fvg(pd.concat([day1, day2]), sc.CE, 104.0, 10.0, S, datetime(2026, 12, 22, 11, 0))
    assert g["formed"] == day1.index[2]
    assert (g["age_bars"], g["age_sessions"]) == (3, 1)
    assert (g["gap_width"], g["remaining_width"], g["fill_pct"]) == (12, 9, 25.0)
    assert g["distance_atr"] == 0.7


def test_gap_filled_later_is_still_unfilled_at_an_earlier_time():
    bars = _ohlc(GAP + [(107, 101), (125, 103)])      # the last bar fills it
    fill_bar_start = bars.index[-1]
    before = sc.opposing_fvg(bars, sc.CE, 104.0, 10.0, S, fill_bar_start)
    assert (before["low"], before["high"], before["fill_pct"]) == (108, 120, 0.0)
    forming = sc.opposing_fvg(bars, sc.CE, 104.0, 10.0, S, fill_bar_start + timedelta(minutes=4))
    assert forming == before                            # the forming bar is not read
    assert sc.opposing_fvg(bars, sc.CE, 104.0, 10.0, S, fill_bar_start + BAR) is None
    assert sc.opposing_fvg(bars, sc.CE, 104.0, 10.0, S, bars.index[2]) is None      # not formed yet


def test_gaps_older_than_the_live_warmup_are_not_read():
    old = _ohlc(GAP, datetime(2026, 12, 1, 10, 0))
    assert sc.opposing_fvg(old, sc.CE, 104.0, 10.0, S, datetime(2026, 12, 22, 11, 0)) is None


# ── live / replay parity ──────────────────────────────────────────
def _falling_with_support():
    td = _day(-4.0, 70)
    return pd.concat([_history(), td]).sort_index(), td


@pytest.mark.parametrize("room_atr", [None, 5.0, 2.4, 1.8, 1.4])
def test_live_and_replay_give_identical_underlying_levels(monkeypatch, room_atr):
    full, td = _falling_with_support()

    def fake(bars, direction, price, atr, S_, now):        # same input gap for both paths
        if room_atr is None:
            return None
        pts = room_atr * atr
        return {"low": price - pts - 10, "high": price - pts, "pts": pts, "formed": bars.index[0],
                "age_bars": 1, "age_sessions": 0, "gap_width": 10.0, "remaining_width": 10.0,
                "fill_pct": 0.0, "distance_atr": room_atr}
    monkeypatch.setattr(sc, "opposing_fvg", fake)
    trades = rp.replay_day("NIFTY", full, full, D0.date())
    assert trades
    for t in trades:
        now = t["decided_at"]
        live = sc.evaluate_direction(full, full, now)
        lv, why = sc.build_levels(live["direction"], live["close"], live["atr"], _contract(), index="NIFTY",
                                  fvg=live["fvg"])
        assert lv, why
        assert (t["stop"], t["t1"], t["t2"]) == tuple(lv["index"][k] for k in ("stop", "t1", "t2"))


def test_replay_rejects_what_live_rejects(monkeypatch):
    full, _ = _falling_with_support()
    monkeypatch.setattr(sc, "opposing_fvg", lambda bars, d, price, atr, S_, now: {
        "low": price - atr - 10, "high": price - atr, "pts": atr, "gap_width": 10.0, "age_sessions": 0})
    assert rp.replay_day("NIFTY", full, full, D0.date()) == []


def test_replay_measures_from_decision_close_and_handles_missing_t2():
    t0 = datetime(2026, 12, 22, 10, 0)
    bars = pd.DataFrame({"open": [105.0], "high": [116.0], "low": [104.0], "close": [115.0]}, index=[t0])
    r = rp._simulate(bars, 1.0, 105.0, 10.0, 15.0, None, t0 + 5 * BAR, levels=(90.0, 115.0, None))
    assert r["outcome_t1"] == r["outcome_t2"] == "T1" and r["r_t1"] == r["r_t2"] == pytest.approx(1.0)
    past = rp._simulate(bars, 1.0, 120.0, 10.0, 15.0, None, t0 + 5 * BAR, levels=(90.0, 115.0, None))   # opened beyond T1
    assert past["r_t1"] == 0.0


def test_fvg_does_not_change_the_votes():
    full, td = _falling_with_support()
    on = sc.evaluate_direction(full, full, _after(td.iloc[:36]))
    off = sc.evaluate_direction(full, full, _after(td.iloc[:36]), replace(S, fvg_filter=False))
    assert (on["votes"], on["score"]) == (off["votes"], off["score"]) and len(on["votes"]) == 4


# ── persistence and display ───────────────────────────────────────
def _plan(t2):
    return {"seen_at": datetime(2026, 12, 22, 10, 0), "time_stop": datetime(2026, 12, 22, 11, 0),
            "direction": "CE", "t1_hit_at": None,
            "levels": {"index": {"ref": 100.0, "stop": 90.0, "stop_pts": 10.0, "t1": 115.0, "t2": t2}}}


def test_plan_without_t2_closes_at_t1():
    bars = pd.DataFrame({"high": [116.0], "low": [99.0], "close": [110.0]}, index=[datetime(2026, 12, 22, 10, 0)])
    done = persist.advance(_plan(None), bars, datetime(2026, 12, 22, 10, 5))
    assert (done["status"], done["closed_reason"], done["result_r"]) == ("CLOSED", "T1", 1.5)
    assert "status" not in persist.advance(_plan(130.0), bars, datetime(2026, 12, 22, 10, 5))


def test_panel_and_plan_tables_report_t2_unavailable(monkeypatch):
    import pages.scanner as scanner
    monkeypatch.setattr(sc, "opposing_fvg", lambda bars, d, price, atr, S_, now: {
        "low": price - 1.8 * atr - 10, "high": price - 1.8 * atr, "pts": 1.8 * atr, "gap_width": 10.0})
    td = _day(-4.0, 36)
    r = sc.evaluate_index("NIFTY", _series(td), _series(td), lambda: (_chain_for(td), "2026-12-24", 2), _after(td))
    assert r["status"] == "SIGNAL", r["reason"]
    h = scanner._index_scalp_table_html({"NIFTY": r}, _after(td))
    assert sc.T2_UNAVAILABLE in h and h.count("INDEX ") == 2
    plan = {"index_name": "NIFTY", "direction": "PE", "seen_at": _after(td), "time_stop": _after(td),
            "contract": r["contract"], "levels": r["levels"], "t1_hit_at": None}
    assert sc.T2_UNAVAILABLE in scanner._index_scalp_plans_html([plan], closed=False)


def test_replay_before_a_fill_still_sees_the_gap_unfilled():
    """Real detector: a gap formed two sessions ago, filled by today's last bar."""
    full, td = _falling_with_support()
    cols = ["open", "high", "low", "close"]
    first = full.index[0]
    full.loc[first, cols] = [25000.0, 25000.0, 24990.0, 25000.0]
    full.loc[first + BAR, cols] = [25000.0, 25110.0, 25000.0, 25100.0]
    full.loc[first + 2 * BAR, cols] = [25100.0, 25120.0, 25050.0, 25110.0]     # bullish gap 25000-25050
    for k in (3, 4):                     # wide bars back to the normal range, so the jump leaves no second gap
        full.loc[first + k * BAR, cols] = [25200.0, 25610.0, 25100.0, 25595.0]
    fill = td.index[-1]
    full.loc[fill, "low"] = 24900.0
    trades = [t for t in rp.replay_day("NIFTY", full, full, D0.date()) if t["decided_at"] <= fill]
    assert trades
    for t in trades:
        assert (t["fvg_gap_width"], t["fvg_remaining_width"], t["fvg_fill_pct"]) == (50.0, 50.0, 0.0)
        assert t["fvg_age"] == "older"
    close = float(full.at[fill, "close"])
    assert sc.opposing_fvg(full, sc.PE, close, 20.0, S, fill + BAR) is None


# ── next open already beyond a level ──────────────────────────────
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("open_at,t1_out,t2_out", [
    (-11, "STOP", "STOP"), (-10, "STOP", "STOP"),     # beyond / at the stop
    (15, "T1", None), (20, "T1", None),               # at / beyond T1, short of T2
    (30, "T1", "T2"), (35, "T1", "T2"),               # at / beyond T2
])
def test_next_open_beyond_a_level_exits_at_the_fill(sign, open_at, t1_out, t2_out):
    """ref 100, stop 10, T1 15, T2 30, mirrored for PE. The bar then spans every level."""
    t0 = datetime(2026, 12, 22, 10, 0)
    entry = 100 + sign * open_at
    bars = pd.DataFrame({"open": [entry], "high": [150.0], "low": [50.0], "close": [100.0]}, index=[t0])
    levels = (100 - sign * 10, 100 + sign * 15, 100 + sign * 30)
    r = rp._simulate(bars, sign, entry, 10.0, 15.0, 30.0, t0 + 5 * BAR, levels=levels)
    assert (r["outcome_t1"], r["r_t1"]) == (t1_out, 0.0)
    if t2_out:
        assert (r["outcome_t2"], r["r_t2"]) == (t2_out, 0.0)
    else:                                             # the run policy is still on: this bar hits its stop
        assert r["outcome_t2"] == "STOP" and r["r_t2"] == pytest.approx(-(open_at + 10) / 10)
    no_t2 = rp._simulate(bars, sign, entry, 10.0, 15.0, None, t0 + 5 * BAR, levels=(*levels[:2], None))
    assert (no_t2["r_t1"], no_t2["r_t2"]) == (0.0, 0.0)


@pytest.mark.parametrize("jump", [-500.0, 500.0])
def test_replay_day_handles_a_gapped_next_open(jump):
    full, td = _falling_with_support()
    first = rp.replay_day("NIFTY", full, full, D0.date())[0]
    nxt = first["decided_at"]
    px = first["ref"] + jump
    full.loc[nxt, ["open", "high", "low", "close"]] = [px, px + 2, px - 2, px]
    t = rp.replay_day("NIFTY", full, full, D0.date())[0]
    assert t["decided_at"] == nxt and t["r_t1"] == t["r_t2"] == 0.0
    assert t["entry_beyond"] == ("STOP" if jump > 0 else "T2")          # PE: a jump up is past the stop


# ── unrounded distances, validation, comparison ───────────────────
def test_premium_estimates_use_unrounded_distances():
    atr, pts = 20.123456, 33.333333
    s = replace(S, premium_round=0.0)
    c = _contract()
    lv, why = sc.build_levels(sc.CE, 25500.0049, atr, c, s, "NIFTY", _gap(pts))
    assert lv, why
    assert lv["index"]["t1_dist"] == s.t1_atr * atr
    assert lv["premium"]["t1_est"] == round(c["ask"] + c["delta"] * s.t1_atr * atr, 2)
    capped, _ = sc.apply_fvg_target_cap(sc.CE, 25500.0049, atr, _gap(28.123456), s)
    assert capped["t1_dist"] == 28.123456 - s.fvg_buffer_atr * atr


@pytest.mark.parametrize("bad", [
    {"fvg_buffer_atr": -0.1}, {"fvg_buffer_atr": float("nan")}, {"fvg_buffer_atr": 1.5},
    {"fvg_buffer_gap_frac": 1.1}, {"fvg_min_gap_atr": -1}, {"t1_min_atr": 0}, {"t1_min_atr": 1.6},
    {"t2_min_atr": 1.5}, {"t2_min_atr": 3.1}, {"t2_min_atr": None},
])
def test_invalid_fvg_settings_are_refused(bad):
    with pytest.raises(ValueError):
        replace(S, **bad)


def test_capped_t1_never_falls_below_min_rr_on_the_underlying():
    loose = replace(S, t1_min_atr=0.8)                        # min_rr 1.2 still sets the floor at 24 pts
    assert sc.apply_fvg_target_cap(sc.CE, REF, ATR, _gap(25), loose)[0] is None
    assert sc.apply_fvg_target_cap(sc.CE, REF, ATR, _gap(26), loose)[0]["t1"] == REF + 24


@pytest.mark.parametrize("room_atr,fate", [(None, "kept"), (5.0, "kept"), (2.4, "capped"), (1.0, "rejected")])
def test_compare_fvg_reports_what_the_filter_did(monkeypatch, room_atr, fate):
    full, _ = _falling_with_support()
    monkeypatch.setattr(sc, "opposing_fvg", lambda bars, d, price, atr, S_, now: None if room_atr is None else {
        "low": price - room_atr * atr - 10, "high": price - room_atr * atr, "pts": room_atr * atr,
        "gap_width": 10.0, "age_sessions": 0, "fill_pct": 30.0, "distance_atr": room_atr})
    comp = rp.compare_fvg("NIFTY", full, full)
    comp = comp[comp["day"] == D0.date()]
    assert len(comp) and set(comp["fate"]) == {fate}
    row = rp.summarize_fvg(comp).loc[("NIFTY", "PE")]
    assert row["n_off"] == len(comp) and row["rejected"] == (len(comp) if fate == "rejected" else 0)
    assert row["n_on"] + row["rejected"] == row["n_off"]
    if fate == "rejected":
        assert row["rej_winners"] + row["rej_losers"] + row["rej_flat"] == row["rejected"] and row["totR_T1_on"] == 0
    assert set(comp["mitigation"]) == ({"no gap"} if room_atr is None else {"25-50%"})


def _comp():
    """4 signals: a kept winner (cut from +1.5 to +1.2), a rejected winner, a rejected loser, a delayed loser."""
    rows = [("capped", "T1", 1.5, "T1", 1.2), ("rejected", "T1", 1.5, None, None),
            ("rejected", "STOP", -1.0, None, None), ("delayed", "STOP", -1.0, "STOP", -1.0)]
    return pd.DataFrame([{"index": "NIFTY", "direction": "CE", "fate": f, "off_outcome_t1": a, "off_r_t1": b,
                          "off_r_t2": b, "on_outcome_t1": c, "on_r_t1": d, "on_r_t2": d}
                         for f, a, b, c, d in rows]).astype({"on_r_t1": float, "on_r_t2": float})


def test_comparison_is_matched_on_the_same_signals():
    m = rp.summarize_fvg(_comp()).loc[("NIFTY", "CE")]
    assert (m["avgR_T1_per_signal_off"], m["avgR_T1_per_signal_on"]) == (0.25, 0.05)
    assert (m["avgR_T1_retained_off"], m["avgR_T1_retained_on"]) == (0.25, 0.1)
    assert (m["totR_T1_off"], m["totR_T1_on"]) == (1.0, 0.2)
    assert (m["T1_hit_%_per_signal_off"], m["T1_hit_%_per_signal_on"]) == (50.0, 25.0)
    assert (m["retained_%"], m["winner_retained_%"], m["rej_winners"], m["rej_losers"], m["delayed"]) == (50, 50, 1, 1, 1)
    t = rp.decision_table(_comp())
    assert list(t.columns) == ["FVG off", "FVG on"] and t.loc["Signals"].tolist() == ["4", "2"]
    assert t.loc["Rejected winners"].tolist() == ["—", "1"]


def test_acceptance_needs_a_pre_chosen_threshold_and_both_conditions():
    comp = _comp()
    assert "no verdict" in rp.acceptance(comp, None)
    assert rp.acceptance(comp, 40).startswith("FAIL")                 # enough winners kept, total R lower
    comp.loc[0, "on_r_t1"] = 4.0
    assert rp.acceptance(comp, 40).startswith("PASS")
    assert rp.acceptance(comp, 60).startswith("FAIL")                 # total R higher, too many winners lost

