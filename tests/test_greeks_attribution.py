"""tests/test_greeks_attribution.py — pure-function tests for utils.greeks_attribution
(no DB, no psycopg2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils import greeks_attribution as ga


def _snap_plan(symbol="AAA", direction="CE", strike=100.0, expiry="2026-11-27", ok=True, **g):
    greeks = {"ok": ok, "delta": 0.4, "gamma": 0.02, "theta": -0.1, "vega": 0.2, "iv": 30.0,
              "theta_pct_day": 5.0, "vega_pct_pt": 4.0, "gamma_share": 0.1, "gamma_pct": 3.0,
              "be_sigma": 0.5, "fav_pct": 20.0, "adv_pct": -40.0, "reliable": True,
              "t1_sigma_req": 1.0, "t2_sigma_req": 2.0, "delta_vs_proxy": 0.02}
    greeks.update(g)
    return {"symbol": symbol, "direction": direction, "primary": {"strike": strike}, "expiry": expiry,
            "confidence_score": 75.0, "dte": 14, "greeks": greeks}


def test_flattening_keeps_only_usable_greeks():
    rows = ga.greeks_rows_from_plans("2026-10-26T04:00:00Z", [
        _snap_plan(), _snap_plan(ok=False), {"symbol": "X", "greeks": None}, {"symbol": "Y"}])
    assert len(rows) == 1 and rows[0]["g_theta_pct_day"] == 5.0 and rows[0]["strike"] == 100.0


def _plans_df(created, **kw):
    base = {"plan_id": "p1", "symbol": "AAA", "direction": "CE", "strike": 100.0, "expiry": "2026-11-27",
            "created_at": created, "entry_locked": 10.0, "mfe_premium": 12.0, "mae_premium": 7.0,
            "closed_reason_code": "STOP_LOSS", "closed_reason": "Stop-loss hit", "t1_hit_at": ""}
    base.update(kw)
    return pd.DataFrame([base])


def test_match_uses_nearest_snapshot_within_tolerance_and_derives_outcomes():
    g = pd.DataFrame(ga.greeks_rows_from_plans("2026-10-26T04:10:00Z", [_snap_plan()])
                     + ga.greeks_rows_from_plans("2026-10-26T06:00:00Z", [_snap_plan(theta_pct_day=9.0)]))
    m = ga.match_closed_plans(g, _plans_df("2026-10-26T04:00:00Z"))
    assert len(m) == 1
    r = m.iloc[0]
    assert r["theta_pct_day"] == 5.0                       # the 04:10 snapshot, not the 06:00 one
    assert r["mfe_pct"] == pytest.approx(20.0) and r["mae_pct"] == pytest.approx(-30.0)
    assert bool(r["hit_sl"]) is True and bool(r["t1_hit"]) is False and r["abs_delta"] == pytest.approx(0.4)


def test_match_rejects_far_snapshots_and_different_contracts():
    g = pd.DataFrame(ga.greeks_rows_from_plans("2026-10-26T09:00:00Z", [_snap_plan()]))
    assert ga.match_closed_plans(g, _plans_df("2026-10-26T04:00:00Z")).empty            # 5h away
    g2 = pd.DataFrame(ga.greeks_rows_from_plans("2026-10-26T04:05:00Z", [_snap_plan(strike=105.0)]))
    assert ga.match_closed_plans(g2, _plans_df("2026-10-26T04:00:00Z")).empty           # other strike


def _synthetic(n, seed=0, planted=True):
    """theta_pct_day is made to predict MFE (higher decay -> lower MFE) when
    planted; vega_pct_pt is pure noise either way."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(2, 30, n)
    mfe = (40 - 1.2 * theta + rng.normal(0, 4, n)) if planted else rng.normal(10, 15, n)
    return pd.DataFrame({
        "theta_pct_day": theta, "vega_pct_pt": rng.uniform(1, 8, n), "confidence": rng.uniform(60, 90, n),
        "mfe_pct": mfe, "mae_pct": -rng.uniform(5, 40, n),
        "hit_sl": mfe < 5, "t1_hit": mfe > 30,
    })


def test_attribution_detects_a_planted_relationship_and_not_noise():
    t = ga.attribute(_synthetic(120), min_n=30).set_index("feature")
    assert t.loc["theta_pct_day", "status"] == "ok"
    assert t.loc["theta_pct_day", "rho_mfe"] < -0.8
    assert t.loc["theta_pct_day", "partial_mfe_ctrl_conf"] < -0.8        # not explained by confidence
    assert abs(t.loc["vega_pct_pt", "rho_mfe"]) < 0.25
    assert t.loc["theta_pct_day", "sl_rate_high"] > t.loc["theta_pct_day", "sl_rate_low"]


def test_small_samples_are_labelled_insufficient_and_the_report_says_do_not_wire():
    df = _synthetic(12)
    t = ga.attribute(df, min_n=30)
    assert (t["status"].str.startswith("INSUFFICIENT")).all()
    rep = ga.format_report(df, min_n=30)
    assert "do not wire any diagnostic into a score or gate yet" in rep
    assert "No matches yet" in ga.format_report(pd.DataFrame())


def test_estimator_check_splits_by_reliable_flag():
    df = _synthetic(40)
    df["fav_pct"] = df["mfe_pct"] * 0.9
    df["g_reliable"] = [True] * 25 + [False] * 15
    out = ga.estimator_check(df, min_n=30)
    assert out["reliable"]["n"] == 25 and out["unreliable"]["n"] == 15
    assert out["reliable"]["rho_fav_vs_mfe"] > 0.99


def test_realized_pct_uses_target_prices_for_target_closes_and_skips_unentered_plans():
    g = pd.DataFrame(ga.greeks_rows_from_plans("2026-10-26T04:00:00Z", [_snap_plan()]))
    win = _plans_df("2026-10-26T04:00:00Z", closed_reason_code="TARGET_2", closed_reason="Target 2",
                    target2_locked=18.0, last_premium=21.0, mfe_premium=21.0)
    assert ga.match_closed_plans(g, win).iloc[0]["realized_pct"] == pytest.approx(80.0)      # 18/10, not 21/10
    loss = _plans_df("2026-10-26T04:00:00Z", last_premium=7.0)
    assert ga.match_closed_plans(g, loss).iloc[0]["realized_pct"] == pytest.approx(-30.0)
    never = _plans_df("2026-10-26T04:00:00Z", entry_locked=None, closed_reason_code="STALE_NO_ENTRY")
    assert ga.match_closed_plans(g, never).empty


def test_rule_sweep_credits_a_rule_that_skips_losers_and_flags_one_that_skips_winners():
    rng = np.random.default_rng(1)
    n = 60
    x = rng.uniform(0, 3, n)
    good_rule = pd.DataFrame({"be_sigma": x, "realized_pct": np.where(x > 1.5, -25.0, 8.0) + rng.normal(0, 2, n)})
    s = ga.rule_sweep(good_rule, "be_sigma", [1.5], min_n=30).iloc[0]
    assert s["status"] == "ok" and s["net_pct_gain"] > 0 and s["mean_excluded_pct"] < s["mean_kept_pct"]
    bad_rule = pd.DataFrame({"be_sigma": x, "realized_pct": np.where(x > 1.5, 40.0, -5.0) + rng.normal(0, 2, n)})
    b = ga.rule_sweep(bad_rule, "be_sigma", [1.5], min_n=30).iloc[0]
    assert b["net_pct_gain"] < 0 and b["winners_forgone"] == b["n_excluded"]


def test_rule_sweep_refuses_to_endorse_small_samples():
    df = pd.DataFrame({"be_sigma": [0.2, 1.4, 1.8, 2.0], "realized_pct": [5.0, -30.0, -20.0, -25.0]})
    s = ga.rule_sweep(df, "be_sigma", [1.0], min_n=30).iloc[0]
    assert s["status"].startswith("INSUFFICIENT") and s["net_pct_gain"] > 0       # looks great, still not endorsed
    assert ga.rule_sweep(pd.DataFrame(), "be_sigma", [1.0]).empty


# ──────────────────────────────────────────────────────────────────
#  regressions found in review of cb1d3c2
# ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("value,expected", [
    (None, False), (float("nan"), False), (pd.NaT, False), ("", False), ("   ", False),
    (pd.Timestamp("2026-10-26T04:30:00Z"), True), ("2026-10-26T04:30:00Z", True),
])
def test_is_set_treats_every_missing_shape_as_not_set(value, expected):
    assert ga._is_set(value) is expected


def test_t1_hit_is_correct_when_the_column_is_datetime_with_NaT():
    """bool(pd.NaT) is True. Once ANY closed plan has a t1_hit_at timestamp, pandas makes the column
    datetime64 and every never-hit plan becomes NaT -- which used to count as a T1 hit."""
    g = pd.DataFrame(ga.greeks_rows_from_plans("2026-10-26T04:10:00Z", [_snap_plan()]))
    hit = pd.Timestamp("2026-10-26T05:00:00Z")
    plans = pd.concat([
        _plans_df("2026-10-26T04:00:00Z", plan_id=f"p{i}", t1_hit_at=v)
        for i, v in enumerate([hit, None, None, None])
    ], ignore_index=True)
    plans["t1_hit_at"] = pd.to_datetime(plans["t1_hit_at"], utc=True)      # the DB driver's shape
    assert str(plans["t1_hit_at"].dtype).startswith("datetime64")
    m = ga.match_closed_plans(g, plans)
    assert m["t1_hit"].tolist() == [True, False, False, False]


@pytest.mark.parametrize("missing", [None, float("nan"), ""])
def test_t1_hit_false_for_each_plain_missing_value(missing):
    g = pd.DataFrame(ga.greeks_rows_from_plans("2026-10-26T04:10:00Z", [_snap_plan()]))
    m = ga.match_closed_plans(g, _plans_df("2026-10-26T04:00:00Z", t1_hit_at=missing))
    assert m["t1_hit"].tolist() == [False]


def test_snapshot_sql_guards_non_array_technical_plans():
    """jsonb_array_elements() raises 'cannot extract elements from a scalar' for a JSON null/object,
    which aborts the whole report. The query must only expand real arrays."""
    sql = " ".join(ga._SNAP_SQL.split())
    assert "jsonb_typeof(s.payload->'technical_plans') = 'array'" in sql
    assert "CROSS JOIN LATERAL jsonb_array_elements" in sql


@pytest.mark.skipif(not __import__("os").environ.get("TEST_DATABASE_URL"),
                    reason="set TEST_DATABASE_URL to run the SQL against a real Postgres (uses a TEMP table)")
def test_snapshot_sql_survives_malformed_payloads_on_real_postgres():
    import datetime as dt
    import os
    import psycopg2
    import psycopg2.extras
    good = {"technical_plans": [{"symbol": "ABC", "direction": "CE", "expiry": "2026-10-29", "confidence_score": 70,
                                 "dte": 3, "primary": {"strike": 100}, "greeks": {"ok": True, "delta": 0.5}}]}
    payloads = [good, {}, {"technical_plans": None}, {"technical_plans": {"unexpected": "object"}},
                {"technical_plans": [{"symbol": "ABC", "primary": {"strike": 100}, "greeks": None}]}]
    conn = psycopg2.connect(os.environ["TEST_DATABASE_URL"])
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        # TEMP table shadows the real one for this session only; dropped on disconnect
        cur.execute("CREATE TEMP TABLE dore_technical_plans_snapshots (created_at timestamptz, payload jsonb)")
        base = dt.datetime(2026, 10, 26, 10, 0, tzinfo=dt.timezone.utc)
        for i, p in enumerate(payloads):
            cur.execute("INSERT INTO dore_technical_plans_snapshots VALUES (%s, %s)",
                        (base + dt.timedelta(minutes=5 * i), psycopg2.extras.Json(p)))
        cur.execute(ga._SNAP_SQL, (base - dt.timedelta(hours=1), base + dt.timedelta(hours=1), ["ABC"]))
        rows = cur.fetchall()
        assert len(rows) == 1 and isinstance(rows[0]["greeks"], dict) and rows[0]["greeks"]["ok"] is True
    finally:
        conn.close()


# ── at-mint columns on the plan row (2026-12-14) ─────────────────────────
from decimal import Decimal


def _closed_plan(pid="p1", created="2026-12-15T04:00:00Z", **kw):
    base = {"plan_id": pid, "symbol": "AAA", "direction": "CE", "strike": Decimal("100.0"),
            "expiry": "2026-12-31", "created_at": created, "created_date": "2026-12-15",
            "confidence_at_entry": Decimal("78"), "entry_locked": Decimal("10.0"),
            "mfe_premium": Decimal("12.0"), "mae_premium": Decimal("7.0"), "last_premium": Decimal("8.0"),
            "closed_reason_code": "STOP_LOSS", "closed_reason": "Stop-loss hit", "t1_hit_at": None,
            "mint_premium": Decimal("10.0"),
            "greeks_delta_at_mint": Decimal("0.4500"), "greeks_vega_at_mint": Decimal("1.9"),
            "greeks_iv_at_mint": Decimal("24.0"), "greeks_be_sigma_at_mint": Decimal("0.62"),
            "greeks_t1_sigma_req_at_mint": Decimal("1.40"), "greeks_theta_at_mint": Decimal("-0.5"),
            "greeks_fav_pct_at_mint": Decimal("30.0"), "greeks_reliable_at_mint": True,
            "gamma_blast_score_at_mint": Decimal("55")}
    base.update(kw)
    return base


def test_plan_row_builds_a_greeks_row_with_gate_inputs_and_derived_ratios():
    r = ga.greeks_row_from_plan_row(_closed_plan())
    assert r["src"] == "plan" and r["strike"] == 100.0
    assert (r["g_be_sigma"], r["g_t1_sigma_req"], r["g_delta"]) == (0.62, 1.4, 0.45)
    assert r["g_theta_pct_day"] == 5.0 and r["g_vega_pct_pt"] == 19.0     # from theta/vega and mint_premium
    assert r["g_reliable"] is True and r["g_blast_score"] == 55.0 and r["dte"] == 16


def test_plan_without_at_mint_greeks_is_left_for_the_snapshot_path():
    legacy = _closed_plan("old", **{c: None for c in ga._AT_MINT_COLS.values()})
    nan = _closed_plan("nan", **{c: float("nan") for c in ga._AT_MINT_COLS.values()})
    rows, lacking = ga.split_plans_by_at_mint([_closed_plan(), legacy, nan])
    assert len(rows) == 1 and [p["plan_id"] for p in lacking] == ["old", "nan"]


def test_plan_sourced_rows_match_their_own_plan_and_feed_the_gate_sweep():
    plans = [_closed_plan(f"p{i}", created=f"2026-12-{10+i:02d}T04:00:00Z",
                          greeks_be_sigma_at_mint=Decimal(str(0.3 + i * 0.1)),
                          last_premium=Decimal("8.0") if i % 2 else Decimal("14.0"))
             for i in range(8)]
    rows, lacking = ga.split_plans_by_at_mint(plans)
    assert not lacking
    m = ga.match_closed_plans(pd.DataFrame(rows), pd.DataFrame(plans))
    assert len(m) == 8 and set(m["src"]) == {"plan"}
    assert m["be_sigma"].between(0.3, 1.0).all()
    sw = ga.rule_sweep(m, "be_sigma", (0.6,), min_n=5, min_excluded=2)
    assert sw.loc[0, "n_excluded"] > 0 and sw.loc[0, "status"] == "ok"
    assert "Greeks source: plan at-mint columns 8 | snapshot table 0" in ga.format_report(m, 5)


def test_same_contract_minted_twice_each_plan_keeps_its_own_values():
    a = _closed_plan("a", created="2026-12-11T04:00:00Z", greeks_be_sigma_at_mint=Decimal("0.40"))
    b = _closed_plan("b", created="2026-12-12T04:00:00Z", greeks_be_sigma_at_mint=Decimal("1.20"))
    rows, _ = ga.split_plans_by_at_mint([a, b])
    m = ga.match_closed_plans(pd.DataFrame(rows), pd.DataFrame([a, b])).set_index("plan_id")
    assert m.loc["a", "be_sigma"] == 0.4 and m.loc["b", "be_sigma"] == 1.2


def test_load_and_report_on_real_postgres_prefers_plan_columns_and_can_skip_snapshots():
    import os, shutil, subprocess, tempfile, pytest
    bindirs = sorted(__import__("glob").glob("/usr/lib/postgresql/*/bin"))
    if not bindirs or os.geteuid() != 0 or not shutil.which("su"):
        pytest.skip("needs a local postgres binary and root to run it")
    bd, d = bindirs[-1], tempfile.mkdtemp()
    subprocess.run(["chown", "postgres", d], check=True)
    run = lambda c: subprocess.run(["su", "postgres", "-c", c], capture_output=True, text=True)
    if run(f"{bd}/initdb -D {d} -A trust").returncode != 0:
        pytest.skip("initdb failed")
    run(f"{bd}/pg_ctl -D {d} -o '-p 5547 -k /tmp' -l {d}/log start -w")
    try:
        import psycopg2
        run("psql -h /tmp -p 5547 -c 'create database t' postgres")
        os.environ["NEON_DATABASE_URL"] = "postgresql://postgres@/t?host=/tmp&port=5547"
        from utils import db
        db._POOL = None
        db.execute("""CREATE TABLE dore_options_plans (plan_id text primary key, symbol text, direction text,
            strike numeric, expiry date, created_at timestamptz, created_date text, status text,
            confidence_at_entry numeric, entry_locked numeric, mfe_premium numeric, mae_premium numeric,
            last_premium numeric, target1_locked numeric, target2_locked numeric, closed_reason_code text,
            closed_reason text, t1_hit_at timestamptz, mint_premium numeric, greeks_delta_at_mint numeric(8,4),
            greeks_vega_at_mint numeric(12,4), greeks_iv_at_mint numeric(8,2), greeks_be_sigma_at_mint numeric(8,2),
            greeks_t1_sigma_req_at_mint numeric(8,2), greeks_theta_at_mint numeric, greeks_gamma_at_mint numeric,
            greeks_fav_pct_at_mint numeric, greeks_reliable_at_mint boolean, gamma_blast_score_at_mint numeric,
            gamma_blast_level_at_mint text)""")
        db.execute("""CREATE TABLE dore_technical_plans_snapshots (created_at timestamptz, payload jsonb)""")
        for i in range(2):
            db.execute("""INSERT INTO dore_options_plans (plan_id,symbol,direction,strike,expiry,created_at,
                created_date,status,confidence_at_entry,entry_locked,mfe_premium,mae_premium,last_premium,
                closed_reason_code,closed_reason,mint_premium,greeks_delta_at_mint,greeks_be_sigma_at_mint,
                greeks_t1_sigma_req_at_mint,greeks_theta_at_mint) VALUES (%s,'AAA','CE',100,'2026-12-31',
                '2026-12-1%s 04:00+00','2026-12-1%s','CLOSED',78,10,12,7,8,'STOP_LOSS','Stop-loss hit',10,
                0.45,%s,1.4,-0.5)""", (f"n{i}", i, i, 0.5 + i))
        # one legacy plan (no at-mint Greeks) that a snapshot can still serve
        db.execute("""INSERT INTO dore_options_plans (plan_id,symbol,direction,strike,expiry,created_at,
            created_date,status,confidence_at_entry,entry_locked,mfe_premium,mae_premium,last_premium,
            closed_reason_code,closed_reason) VALUES ('old','BBB','PE',200,'2026-12-31','2026-12-12 04:00+00',
            '2026-12-12','CLOSED',70,10,11,6,8,'STOP_LOSS','Stop-loss hit')""")
        db.execute("""INSERT INTO dore_technical_plans_snapshots VALUES ('2026-12-12 04:05+00', %s)""", (
            __import__("json").dumps({"technical_plans": [{"symbol": "BBB", "direction": "PE",
                "primary": {"strike": 200}, "expiry": "2026-12-31", "confidence_score": 70, "dte": 19,
                "greeks": {"ok": True, "delta": -0.4, "be_sigma": 0.9, "t1_sigma_req": 1.1}}]}),))
        both = ga.load_and_report("2026-12-01", min_n=1)
        only_plan = ga.load_and_report("2026-12-01", min_n=1, use_snapshots=False)
        assert "with at-mint Greeks on the plan: 2 | without: 1" in both
        assert "plan at-mint columns 2 | snapshot table 1" in both
        assert "plan at-mint columns 2 | snapshot table 0" in only_plan and "snapshot table not used" in only_plan
    finally:
        run(f"{bd}/pg_ctl -D {d} stop -m immediate")
        os.environ.pop("NEON_DATABASE_URL", None)
        try:
            from utils import db as _db
            _db._POOL = None
        except Exception:
            pass
