import numpy as np
import pandas as pd

from utils.sector_rotation_signal import attach_sector_rotation, classify_trail, compute_sector_rotation_map


def test_fresh_lagging_to_improving_is_the_strongest_bullish_signal():
    assert classify_trail([98, 98.5, 99, 99.2], [99, 99.5, 100.4, 101]) == ("Lagging -> Improving", 1.0)


def test_failed_rotation_gets_no_bullish_credit():
    assert classify_trail([99, 99, 99, 99], [99, 101, 100.8, 100.3])[1] == 0.0


def test_mirror_leading_to_weakening_is_bearish():
    assert classify_trail([102, 102, 101.8, 101.5], [101, 100.5, 99.6, 99]) == ("Leading -> Weakening", -1.0)


def test_map_ignores_todays_forming_bar_and_annotates_rows():
    idx = pd.bdate_range("2026-01-01", periods=120)
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (120, 4)), axis=0), index=idx)
    nifty = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.008, 120)), index=idx)
    a = compute_sector_rotation_map({"IT": frame}, nifty, today=idx[-1])
    spiked = frame.copy()
    spiked.iloc[-1] *= 1.5
    assert a == compute_sector_rotation_map({"IT": spiked}, nifty, today=idx[-1])
    pool = {"TCS": {}}
    assert attach_sector_rotation(pool, a) == 1 and pool["TCS"]["SectorStocks"] == 4


def test_engine_tilts_confidence_and_turns_defensive_when_rotation_opposes():
    from tests.test_dore_sector_strength import _conf_with, _row
    from utils.dore_options_engine import DoreOptionsSettings

    def plan(signal):
        return _conf_with(_row(100, CV1_EntryQuality=66, Sector="IT", SectorStocks=10,
                       SectorRotation="x", SectorRotationSignal=signal),
                          DoreOptionsSettings(enable_sector_rotation=True))

    flat, with_, against = plan(0.0), plan(1.0), plan(-1.0)
    sign = 1 if flat.direction == "CE" else -1
    if sign < 0:
        with_, against = against, with_
    assert with_.sector_adj == 5.0 and against.sector_adj == -5.0
    assert with_.primary.strike == flat.primary.strike
    assert against.primary.strike == against.conservative.strike


def test_transition_uses_the_last_quadrant_not_any_earlier_one():
    # Lagging -> Improving -> Weakening -> Improving
    label, _ = classify_trail([99, 99.2, 100.5, 99.8], [99, 100.5, 99.8, 101.5])
    assert label != "Lagging -> Improving"


def test_crossing_still_counts_one_bar_later():
    assert classify_trail([99, 99.1, 99.2, 99.4], [99.2, 99.6, 100.4, 101])[0] == "Lagging -> Improving"


def test_trail_heading_the_wrong_way_gives_no_signal():
    # crossed into Improving, then the latest step turns down
    assert classify_trail([99, 99.2, 99.3, 99.1], [99, 100.8, 101.2, 100.4])[1] == 0.0


def test_one_bar_crossing_is_unconfirmed():
    assert classify_trail([98, 98.5, 99, 99.2], [99, 99.3, 99.6, 101]) == ("Improving, unconfirmed", 0.0)


def test_off_by_default_and_never_cold_loads(monkeypatch):
    import utils.history_store as hs
    import utils.sector_universe as su
    from utils.dore_options_engine import DoreOptionsSettings

    assert DoreOptionsSettings().enable_sector_rotation is False
    su.clear()
    monkeypatch.setattr(hs, "_live_cache", {})
    monkeypatch.setattr(su, "universe_sector_frames", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded")))
    assert attach_sector_rotation({"TCS": {}}) == 0


def test_replay_cannot_see_the_plan_date_or_later():
    from scripts.eval_sector_rotation import rotation_as_of

    idx = pd.bdate_range("2025-01-01", periods=320)
    rng = np.random.default_rng(2)
    closes = {s: pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 320)), index=idx)
              for s in ("TCS", "INFY", "WIPRO", "HCLTECH")}
    nifty = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.008, 320)), index=idx)
    day = idx[-10]
    changed = {s: c.where(c.index < day, c * 3) for s, c in closes.items()}
    a = rotation_as_of(closes, nifty, day)
    assert a and a == rotation_as_of(changed, nifty, day)


def test_replay_scores_direction_from_the_plan_date_close():
    from scripts.eval_sector_rotation import accuracy, cv4_overlap, score_plans

    idx = pd.bdate_range("2025-01-01", periods=320)
    rng = np.random.default_rng(3)
    closes = {s: pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 320)), index=idx)
              for s in ("TCS", "INFY", "WIPRO", "HCLTECH")}
    day = idx[-10]
    closes["TCS"].loc[day:] = np.linspace(100, 120, 10)          # rises after the plan date
    nifty = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.008, 320)), index=idx)
    plans = pd.DataFrame({"symbol": ["TCS", "TCS"], "direction": ["CE", "PE"], "created_date": [day, day],
                          "status": ["TRACKED"] * 2, "entry_locked": [np.nan] * 2, "last_premium": [np.nan] * 2})
    scored = score_plans(plans, closes, nifty).set_index("direction")
    assert scored.loc["CE", "hit2"] == 1.0 and scored.loc["PE", "hit2"] == 0.0
    assert scored["ret"].isna().all()
    assert len(accuracy(scored.reset_index())) == 4 and cv4_overlap(scored.reset_index())


def test_verdict_needs_enough_plans_and_dates():
    from scripts.eval_sector_rotation import difference_ci

    def data(n):
        days = pd.bdate_range("2026-01-01", periods=n)
        return pd.DataFrame({"date": list(days) * 2, "bucket": ["supports"] * n + ["opposes"] * n,
                             "hit2": [1.0] * n + [0.0] * n})

    assert difference_ci(data(5))["verdict"] == "too few plans or dates"
    assert difference_ci(data(40))["verdict"] == "better"


def test_plan_date_is_ist_and_todays_forming_bar_is_dropped():
    from scripts.eval_sector_rotation import completed_bars, plan_dates

    plans = pd.DataFrame({"created_date": ["2026-03-02", "2026-03-02"],
                          "created_at": ["2026-03-02 20:00:00+00:00", None]})
    assert list(plan_dates(plans).dt.strftime("%Y-%m-%d")) == ["2026-03-03", "2026-03-02"]
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-03-02", "2026-03-03"]))
    assert len(completed_bars(s, now="2026-03-03 11:00")) == 1
    assert len(completed_bars(s, now="2026-03-03 16:00")) == 2


def test_cv4_control_removes_a_gap_that_cv4_explains():
    from scripts.eval_sector_rotation import cv4_points, difference_ci

    assert (cv4_points(70, 0), cv4_points(45, 1), cv4_points(45, -1)) == (8.0, 5.0, 0.0)
    rows = []                      # hit depends only on CV4 points; rotation merely co-occurs with them
    for day in pd.bdate_range("2026-01-01", periods=40):
        for points, hit, n_sup, n_opp in ((8.0, 1.0, 3, 1), (0.0, 0.0, 1, 3)):
            rows += [{"date": day, "bucket": b, "hit2": hit, "cv4_points": points}
                     for b, n in (("supports", n_sup), ("opposes", n_opp)) for _ in range(n)]
    d = pd.DataFrame(rows)
    assert difference_ci(d)["diff"] == 0.5
    assert difference_ci(d, strata="cv4_points")["diff"] == 0.0


def _sessions():
    close = pd.Series([100.0, 110.0, 120.0], index=pd.to_datetime(["2026-03-05", "2026-03-06", "2026-03-09"]))
    t = pd.to_datetime(["2026-03-06 09:15", "2026-03-06 09:55", "2026-03-06 10:00", "2026-03-06 15:25"])
    return close, pd.DataFrame({"close": [50.0, 52.0, 53.0, 55.0]}, index=t)     # unadjusted scale


def _base(stamp, bars):
    from scripts.eval_sector_rotation import signal_base

    stamp = pd.Timestamp(stamp) if stamp else pd.NaT
    day = stamp.normalize() if stamp is not pd.NaT else pd.Timestamp("2026-03-06")
    price, at, source = signal_base(_sessions()[0], bars, stamp, day)
    return round(float(price), 2), at, source


def test_intraday_baseline_uses_only_finished_bars():
    bars = _sessions()[1]
    # at 10:02 the 10:00 bar is still forming: the 09:55 bar is the last one that had printed
    assert _base("2026-03-06 10:02", bars) == (round(110 * 52 / 55, 2), 1, "intraday")
    moved = bars.copy()
    moved.loc["2026-03-06 10:00"] = 999.0
    assert _base("2026-03-06 10:02", moved) == _base("2026-03-06 10:02", bars)


def test_baselines_outside_market_hours_use_a_close_already_printed():
    bars = _sessions()[1]
    assert _base("2026-03-06 08:00", bars) == (100.0, 0, "prior_close")
    assert _base("2026-03-06 08:00", None) == (100.0, 0, "prior_close")
    assert _base("2026-03-06 16:00", None) == (110.0, 1, "after_hours")
    assert _base("2026-03-07 11:00", None) == (110.0, 1, "after_hours")


def test_unrecoverable_baselines_fall_into_the_daily_close_cohort():
    bars = _sessions()[1]
    for stamp, data in (("2026-03-06 11:00", None),            # no intraday history
                        ("2026-03-06 09:17", bars),            # opening bar not finished
                        ("2026-03-06 11:00", bars.iloc[:-1]),  # session cut short: cannot be rescaled
                        (None, bars)):                         # no timestamp
        assert _base(stamp, data) == (110.0, 1, "daily_close")


def test_cohorts_never_mix():
    from scripts.eval_sector_rotation import cohorts

    scored = pd.DataFrame({"baseline": ["intraday", "prior_close", "after_hours", "daily_close"]})
    primary, secondary = cohorts(scored).values()
    assert len(primary) == 3 and list(secondary.baseline) == ["daily_close"]


def test_bootstrap_resamples_dates_and_is_reproducible():
    from scripts.eval_sector_rotation import difference_ci

    rng = np.random.default_rng(5)
    days = pd.bdate_range("2026-01-01", periods=40)
    d = pd.DataFrame({"date": list(days) * 2, "bucket": ["supports"] * 40 + ["opposes"] * 40,
                      "hit2": rng.integers(0, 2, 80).astype(float)})
    a = difference_ci(d)
    assert a == difference_ci(d)
    copies = difference_ci(pd.concat([d] * 10))        # same-day copies add no information
    assert copies["ci95"] == a["ci95"]


def test_bootstrap_without_a_usable_comparison(monkeypatch):
    import scripts.eval_sector_rotation as ev

    days = pd.bdate_range("2026-01-01", periods=40)
    d = pd.DataFrame({"date": list(days) + [days[0]] * 40, "bucket": ["supports"] * 40 + ["opposes"] * 40,
                      "hit2": [1.0] * 40 + [0.0] * 40, "cv4_points": [8.0] * 40 + [0.0] * 40})
    assert ev.difference_ci(d, strata="cv4_points")["verdict"] == "no comparison"
    monkeypatch.setattr(ev, "MIN_DATES", 1)
    assert ev.difference_ci(d)["verdict"] == "unstable bootstrap"


def test_dates_are_counted_per_side_and_bootstrap_draws_reported():
    from scripts.eval_sector_rotation import difference_ci

    days = pd.bdate_range("2026-01-01", periods=40)
    lopsided = pd.DataFrame({"date": list(days) + [days[0]] * 40,
                             "bucket": ["supports"] * 40 + ["opposes"] * 40, "hit2": [1.0] * 40 + [0.0] * 40})
    out = difference_ci(lopsided)
    assert (out["supports_dates"], out["opposes_dates"]) == (40, 1)
    assert out["verdict"] == "too few plans or dates"
    assert int(out["valid_draws"].split("/")[0]) < 2000      # draws that miss day 0 have no gap
