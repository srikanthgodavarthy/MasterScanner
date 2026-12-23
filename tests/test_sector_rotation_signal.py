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

    assert difference_ci(data(5))["verdict"] == "too few plans"
    assert difference_ci(data(40))["verdict"] == "better"
