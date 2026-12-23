"""Point-in-time replay of the sector rotation signal against past DORE plans.

1. Export from Neon to plans.csv (ALL plans: direction accuracy does not need an entry):
   SELECT symbol, direction, created_date, status, entry_locked, last_premium FROM dore_options_plans;
2. python scripts/eval_sector_rotation.py plans.csv

Reports (a) direction accuracy of the UNDERLYING 1 / 2 / 5 sessions after the plan date, close to close
from the plan date's close, (b) premium return of closed, entered plans, (c) overlap with the sector
input CV4 Leadership uses. The signal only sees bars dated BEFORE created_date. Limits: today's Nifty 500
membership and sector map (survivorship), adjusted history, and only the plans still in the table.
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


def _frames_as_of(closes: dict, date) -> dict:
    past = {s: c[c.index < date].tail(BARS) for s, c in closes.items()}
    past = {s: c for s, c in past.items() if len(c) >= MIN_BARS}
    return {k: v.ffill() for k, v in build_sector_benchmark_frames(past).items()}


def rotation_as_of(closes: dict, nifty: pd.Series, date) -> dict:
    date = pd.Timestamp(date).normalize()
    return compute_sector_rotation_map(_frames_as_of(closes, date), nifty, today=date)


def cv4_sector_as_of(frames: dict, nifty: pd.Series, symbol: str, date) -> "tuple[float, int]":
    """(weekly sector strength - 50, 3-point direction) as CV4 would read them on `date`."""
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
                else strength_from_rrg(weekly["rr"].iloc[-1], weekly["rm"].iloc[-1]) - 50.0)
    return strength, 0 if direction is None else int(direction["dir"].iloc[-1])


def score_plans(plans: pd.DataFrame, closes: dict, nifty: pd.Series) -> pd.DataFrame:
    """One row per unique (symbol, direction, date): bucket, hit per horizon, premium return, CV4 inputs."""
    cache, rows = {}, []
    plans = plans.assign(created_date=pd.to_datetime(plans["created_date"]).dt.normalize(),
                         direction=plans["direction"].str.upper())
    for p in plans.drop_duplicates(["symbol", "direction", "created_date"]).itertuples():
        day, sector = p.created_date, get_sector(p.symbol)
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
               "cv4_weekly": strength * sign, "cv4_dir": cv4_dir * sign, "ret": np.nan}
        after = close[close.index >= day]
        for h in HORIZONS:
            move = (after.iloc[h] / after.iloc[0] - 1.0) * sign if len(after) > h else np.nan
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


def difference_ci(scored: pd.DataFrame, column: str = "hit2", draws: int = 2000, seed: int = 0) -> dict:
    """supports-minus-opposes hit rate with a 95% interval. Resamples whole dates, because plans
    from the same day share the market move and are not independent."""
    d = scored[scored.bucket.isin(["supports", "opposes"])].dropna(subset=[column])
    n = d.bucket.value_counts()
    if len(n) < 2:
        return {"supports": int(n.get("supports", 0)), "opposes": int(n.get("opposes", 0)), "verdict": "no comparison"}
    g = d.groupby(["date", "bucket"])[column].agg(["sum", "count"]).unstack(fill_value=0)
    m = g[[("sum", "supports"), ("count", "supports"), ("sum", "opposes"), ("count", "opposes")]].to_numpy(float)
    t = m[np.random.default_rng(seed).integers(0, len(m), (draws, len(m)))].sum(axis=1)
    t = t[(t[:, 1] > 0) & (t[:, 3] > 0)]
    lo, hi = np.percentile(t[:, 0] / t[:, 1] - t[:, 2] / t[:, 3], [2.5, 97.5])
    total = m.sum(axis=0)
    enough = n.min() >= MIN_BUCKET and len(m) >= 20
    return {"supports": int(n["supports"]), "opposes": int(n["opposes"]), "dates": len(m),
            "diff": round(total[0] / total[1] - total[2] / total[3], 3), "ci95": (round(lo, 3), round(hi, 3)),
            "verdict": "too few plans" if not enough else "better" if lo > 0 else "worse" if hi < 0
                       else "not established"}


def cv4_overlap(scored: pd.DataFrame) -> "tuple[dict, pd.DataFrame]":
    """How much the signal repeats CV4's sector input, and whether it still separates hit rate once
    that input is held fixed (all signed toward the plan's direction)."""
    corr = {c: round(scored["aligned"].corr(scored[c]), 2) for c in ("cv4_weekly", "cv4_dir")}
    stance = pd.Series(np.where(scored.cv4_weekly + 10 * scored.cv4_dir > 0, "cv4 for", "cv4 not for"),
                       index=scored.index, name="cv4")
    table = scored.groupby([stance, scored["bucket"]])["hit2"].agg(plans="count", hit2="mean")
    return corr, table


def main(path: str) -> None:
    from utils.history_store import get_history
    from utils.scanner_engine import NIFTY500_SYMBOLS, fetch_nifty

    plans = pd.read_csv(path)
    data = get_history(list(NIFTY500_SYMBOLS), years=2.0, min_bars=0, source="yfinance")
    closes = {s: _normalize_date_index(d["close"].dropna()) for s, d in data.items()
              if d is not None and "close" in d.columns}
    scored = score_plans(plans, closes, _normalize_date_index(fetch_nifty("2y", source="yfinance")))
    if scored.empty:
        print("No plans could be evaluated.")
        return
    print(accuracy(scored).to_string())
    for direction, d in scored.groupby("direction"):
        print(f"\n{direction} 2-session hit rate, supports minus opposes: {difference_ci(d)}")
    corr, table = cv4_overlap(scored)
    print(f"\nCorrelation with CV4 sector inputs: {corr}\n{table.to_string()}")


if __name__ == "__main__":
    main(sys.argv[1])
