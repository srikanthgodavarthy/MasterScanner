"""Point-in-time replay of the sector rotation signal against past DORE plans.

1. Export from Neon to plans.csv (ALL plans: direction accuracy does not need an entry):
   SELECT symbol, direction, created_date, created_at, status, entry_locked, last_premium FROM dore_options_plans;
2. python scripts/eval_sector_rotation.py plans.csv

Reports, for CE and PE separately: (a) direction accuracy of the UNDERLYING 1 / 2 / 5 sessions after
the plan date, (b) premium return of closed, entered plans, (c) overlap with the sector input CV4
Leadership uses. Two cohorts, never pooled:
  PRIMARY (signal_time): baseline is a price already printed when the plan was created. Either the
    last completed 5-minute bar (about the last 60 days only) or the last close before the signal.
  SECONDARY (daily_close): no such price is recoverable, so measurement starts at the plan date's close,
    AFTER the signal. A different question; do not use it to decide.
The signal only sees bars dated BEFORE the plan date (IST, from created_at), and an unfinished bar for
today is never scored. Limits: today's Nifty 500 membership and sector map (survivorship), adjusted
history, and only the plans still in the table.
CV4 only reads sector data when the enable_sector_rs setting is on.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.sector_map import build_sector_benchmark_frames, get_sector, sector_benchmark_for_symbol
from utils.sector_rotation import _normalize_date_index
from utils.sector_rotation_signal import compute_sector_rotation_map

BARS, MIN_BARS = 280, 210      # same window and peer filter as the live path
HORIZONS = (1, 2, 5)           # sessions; 2 matches DORE's holding window
MIN_BUCKET = 30                # plans per bucket before a difference is worth reading
CLOSE_FINAL = "15:45"          # IST; before this, today's bar is still forming
MARKET_OPEN, MARKET_CLOSE = "09:15", "15:30"
LAST_BAR = "15:25"             # a 5-minute session must reach this bar to be usable
BAR = pd.Timedelta(minutes=5)
MIN_DATES = 20                 # distinct dates needed in EACH bucket


def _frames_as_of(closes: dict, date) -> dict:
    past = {s: c[c.index < date].tail(BARS) for s, c in closes.items()}
    past = {s: c for s, c in past.items() if len(c) >= MIN_BARS}
    return {k: v.ffill() for k, v in build_sector_benchmark_frames(past).items()}


def rotation_as_of(closes: dict, nifty: pd.Series, date) -> dict:
    date = pd.Timestamp(date).normalize()
    return compute_sector_rotation_map(_frames_as_of(closes, date), nifty, today=date)


def plan_dates(plans: pd.DataFrame) -> pd.Series:
    """IST calendar date each plan was created: from the created_at timestamp, else created_date."""
    fallback = pd.to_datetime(plans["created_date"]).dt.normalize()
    if "created_at" not in plans.columns:
        return fallback
    stamp = pd.to_datetime(plans["created_at"], utc=True, errors="coerce", format="mixed")
    return stamp.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize().fillna(fallback)


def completed_bars(series: pd.Series, now=None) -> pd.Series:
    """Drop today's (IST) bar until the session is final."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    final = now.strftime("%H:%M") >= CLOSE_FINAL
    return series[series.index <= now.normalize()] if final else series[series.index < now.normalize()]


def signal_base(close: pd.Series, bars: "pd.DataFrame | None", stamp, day) -> "tuple[float, int, str]":
    """(baseline price, position of its session in `close`, source). Every source except "daily_close"
    is a price already printed at `stamp`:
      intraday    close of the last 5-minute bar that had ENDED by `stamp`
      prior_close previous session's close, for a mint before the open
      after_hours last close, for a mint after the close or on a weekend
    "daily_close" (no timestamp, or no usable bar) is the plan date's close, printed after the signal."""
    first = close.index.searchsorted(day)          # first session on/after the plan date
    trading = first < len(close) and close.index[first] == day
    if pd.notna(stamp):
        clock = stamp.strftime("%H:%M")
        if trading:
            if clock >= MARKET_CLOSE:
                return close.iloc[first], first, "after_hours"
            if clock < MARKET_OPEN and first > 0:
                return close.iloc[first - 1], first - 1, "prior_close"
            if bars is not None:
                session = bars[bars.index.normalize() == day]
                done = session[session.index + BAR <= stamp]
                if len(done) and session.index[-1].strftime("%H:%M") >= LAST_BAR:
                    # Ratio within the intraday series, so dividend/split adjustment cancels out.
                    return (close.iloc[first] * done["close"].iloc[-1] / session["close"].iloc[-1],
                            first, "intraday")
        elif stamp.weekday() >= 5 and 0 < first < len(close):
            return close.iloc[first - 1], first - 1, "after_hours"
    if first >= len(close):
        return np.nan, first, "daily_close"
    return close.iloc[first], first, "daily_close"


def cv4_points(strength: float, direction: int) -> float:
    """Sector points CV4 Leadership awards. Same for CE and PE: CV4 does not flip it for shorts."""
    from utils.conviction_score_v1 import SECTOR_DIR_PTS, WEEKLY_SECTOR_STRENGTH_LADDER

    if pd.isna(strength):
        return np.nan
    adjusted = max(0.0, min(100.0, strength + SECTOR_DIR_PTS * direction))
    return float(next((pts for floor, pts in WEEKLY_SECTOR_STRENGTH_LADDER if adjusted >= floor), 0))


def cv4_sector_as_of(frames: dict, nifty: pd.Series, symbol: str, date) -> "tuple[float, int]":
    """(weekly sector strength 0-100, 3-point direction) as CV4 would read them on `date`."""
    from utils.sector_weekly import sector_direction_daily, strength_from_rrg, weekly_sector_rrg_daily

    basket = sector_benchmark_for_symbol(frames, symbol)
    if basket is None:
        return np.nan, 0
    basket = _normalize_date_index(basket)
    idx = basket.index[basket.index < date].intersection(nifty.index)
    if len(idx) == 0:
        return np.nan, 0
    # Placeholder row for `date` (the still-forming bar): CV4's direction is lagged one bar.
    full = idx.append(pd.DatetimeIndex([date]))
    sec, ben = basket.reindex(full).ffill(), nifty.reindex(full).ffill()
    weekly = weekly_sector_rrg_daily(sec.iloc[:-1], ben.iloc[:-1])
    direction = sector_direction_daily(sec, ben)
    strength = (np.nan if weekly is None
                else strength_from_rrg(weekly["rr"].iloc[-1], weekly["rm"].iloc[-1]))
    return strength, 0 if direction is None else int(direction["dir"].iloc[-1])


def score_plans(plans: pd.DataFrame, closes: dict, nifty: pd.Series,
                intraday: "dict | None" = None) -> pd.DataFrame:
    """One row per unique (symbol, direction, date): bucket, hit per horizon, premium return, CV4 inputs."""
    cache, rows = {}, []
    plans = plans.assign(plan_date=plan_dates(plans), direction=plans["direction"].str.upper())
    if "created_at" in plans.columns:      # keep the earliest mint of each duplicate
        plans = plans.assign(stamp=pd.to_datetime(plans["created_at"], utc=True, errors="coerce", format="mixed")
                             .dt.tz_convert("Asia/Kolkata").dt.tz_localize(None))
        plans = plans.sort_values("stamp", kind="stable")
    else:
        plans = plans.assign(stamp=pd.NaT)
    for p in plans.drop_duplicates(["symbol", "direction", "plan_date"]).itertuples():
        day, sector = p.plan_date, get_sector(p.symbol)
        if day not in cache:
            frames = _frames_as_of(closes, day)
            cache[day] = frames, compute_sector_rotation_map(frames, nifty, today=day)
        frames, rotation = cache[day]
        info, close = rotation.get(sector), closes.get(p.symbol)
        if info is None or close is None:
            continue
        sign = 1 if p.direction == "CE" else -1
        aligned = info["signal"] * sign
        strength, cv4_dir = cv4_sector_as_of(frames, nifty, p.symbol, day)
        row = {"date": day, "sector": sector, "direction": p.direction, "aligned": aligned,
               "bucket": "supports" if aligned > 0 else "opposes" if aligned < 0 else "neutral",
               "signal": info["signal"], "cv4_points": cv4_points(strength, cv4_dir), "cv4_dir": cv4_dir,
               "ret": np.nan}
        base, at, source = signal_base(close, (intraday or {}).get(p.symbol), p.stamp, day)
        row["baseline"] = source
        for h in HORIZONS:
            move = (close.iloc[at + h] / base - 1.0) * sign if at + h < len(close) else np.nan
            row[f"hit{h}"] = np.nan if pd.isna(move) else float(move > 0)
        entry, last = getattr(p, "entry_locked", np.nan), getattr(p, "last_premium", np.nan)
        if str(getattr(p, "status", "CLOSED")).upper() == "CLOSED" and entry > 0 and pd.notna(last):
            row["ret"] = last / entry - 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy(scored: pd.DataFrame) -> pd.DataFrame:
    """Direction hit rate and premium return per bucket, with an all-plans baseline."""
    both = pd.concat([scored, scored.assign(bucket="ALL")])
    agg = {"plans": ("date", "size"), **{f"hit{h}": (f"hit{h}", "mean") for h in HORIZONS},
           "closed": ("ret", "count"), "mean_return": ("ret", "mean")}
    return both.groupby(["direction", "bucket"]).agg(**agg)


def difference_ci(scored: pd.DataFrame, column: str = "hit2", strata: "str | None" = None,
                  draws: int = 2000, seed: int = 0) -> dict:
    """supports-minus-opposes hit rate with a 95% interval, resampling whole dates (same-day plans are
    not independent). With `strata`, plans are compared only within the same stratum value and the
    gaps are averaged; strata lacking either bucket, and missing values, are left out."""
    d = scored[scored.bucket.isin(["supports", "opposes"])].dropna(subset=[column])
    d = d.assign(_s=0) if strata is None else d.dropna(subset=[strata]).rename(columns={strata: "_s"})
    d = d[d.groupby("_s")["bucket"].transform("nunique") == 2] if len(d) else d
    n = d.bucket.value_counts()
    if len(n) < 2:
        return {"supports": int(n.get("supports", 0)), "opposes": int(n.get("opposes", 0)), "verdict": "no comparison"}
    g = d.groupby(["date", "_s", "bucket"])[column].agg(["sum", "count"]).unstack(["_s", "bucket"], fill_value=0)
    levels = sorted(d["_s"].unique())
    m = np.stack([np.stack([g[(stat, lv, b)].to_numpy(float) for lv in levels], axis=1)
                  for b in ("supports", "opposes") for stat in ("sum", "count")], axis=2)

    def gap(t):                       # t: (..., strata, [sum_s, n_s, sum_o, n_o])
        ss, ns, so, no = (t[..., i] for i in range(4))
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where((ns > 0) & (no > 0), ns * no / (ns + no), 0.0)
            diff = np.where(w > 0, ss / ns - so / no, 0.0)
            return (w * diff).sum(-1) / w.sum(-1)

    picks = np.random.default_rng(seed).integers(0, len(m), (draws, len(m)))
    boot = gap(np.stack([m[p].sum(0) for p in picks]))
    boot = boot[~np.isnan(boot)]     # a draw with no date mix holding both buckets has no gap
    valid = len(boot)
    ci = None
    if valid:
        ci = tuple(round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5]))
    by_side = d.groupby("bucket")["date"].nunique()      # after strata and missing values are removed
    enough = n.min() >= MIN_BUCKET and by_side.min() >= MIN_DATES
    stable = valid >= 0.95 * draws
    return {"supports": int(n["supports"]), "opposes": int(n["opposes"]), "dates": len(m),
            "supports_dates": int(by_side["supports"]), "opposes_dates": int(by_side["opposes"]),
            "valid_draws": f"{valid}/{draws}",
            "diff": round(float(gap(m.sum(0))), 3), "ci95": ci,
            "verdict": "too few plans or dates" if not enough else "unstable bootstrap" if not stable
                       else "better" if ci[0] > 0 else "worse" if ci[1] < 0 else "not established"}


def cv4_overlap(scored: pd.DataFrame) -> "tuple[dict, pd.DataFrame]":
    """How much the raw rotation signal repeats CV4's sector input, and hit rate per CV4 point level.
    The controlled comparison is difference_ci(..., strata="cv4_points")."""
    corr = {c: round(scored["signal"].corr(scored[c]), 2) for c in ("cv4_points", "cv4_dir")}
    table = scored.groupby(["direction", "cv4_points", "bucket"])["hit2"].agg(plans="count", hit2="mean")
    return corr, table


def fetch_intraday(symbols: list) -> dict:
    """{symbol: 5-minute closes, naive IST} for roughly the last 60 days. Missing symbols are skipped."""
    import yfinance as yf

    out = {}
    for sym in symbols:
        try:
            df = yf.Ticker(sym if sym.endswith(".NS") else f"{sym}.NS").history(period="60d", interval="5m")
            if len(df):
                df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
                out[sym] = df.rename(columns=str.lower)[["close"]].dropna()
        except Exception as exc:
            print(f"no intraday data for {sym}: {exc}")
    return out


def cohorts(scored: pd.DataFrame) -> "dict[str, pd.DataFrame]":
    timed = scored["baseline"] != "daily_close"
    return {"PRIMARY: signal_time": scored[timed], "SECONDARY: daily_close (not for the decision)": scored[~timed]}


def report(scored: pd.DataFrame) -> None:
    """Each cohort, then CE and PE on their own."""
    for name, cohort in cohorts(scored).items():
        print(f"\n=== {name}: {len(cohort)} plans ===")
        for direction in ("CE", "PE"):
            d = cohort[cohort.direction == direction]
            print(f"\n--- {direction}: {len(d)} plans ---")
            if d.empty:
                continue
            corr, table = cv4_overlap(d)
            print(accuracy(d).to_string())
            print(f"2-session hit rate, supports minus opposes: {difference_ci(d)}")
            print(f"Same, at equal CV4 sector points: {difference_ci(d, strata='cv4_points')}")
            print(f"Correlation with CV4 sector inputs: {corr}\n{table.to_string()}")
            print(f"Without CV4 sector data (left out of the control): {int(d.cv4_points.isna().sum())}")


def main(path: str) -> None:
    from utils.history_store import get_history
    from utils.scanner_engine import NIFTY500_SYMBOLS, fetch_nifty

    plans = pd.read_csv(path)
    data = get_history(list(NIFTY500_SYMBOLS), years=2.0, min_bars=0, source="yfinance")
    closes = {s: _normalize_date_index(d["close"].dropna()) for s, d in data.items()
              if d is not None and "close" in d.columns}
    closes = {s: completed_bars(c) for s, c in closes.items()}
    nifty = completed_bars(_normalize_date_index(fetch_nifty("2y", source="yfinance")))
    scored = score_plans(plans, closes, nifty, fetch_intraday(sorted(set(plans["symbol"]))))
    if scored.empty:
        print("No plans could be evaluated.")
        return
    print(f"Baselines used: {scored.baseline.value_counts().to_dict()}")
    report(scored)


if __name__ == "__main__":
    main(sys.argv[1])
