"""Point-in-time replay: would sector rotation have separated good DORE plans from bad ones?

1. Export from Neon to plans.csv:
   SELECT symbol, direction, created_date, entry_locked, last_premium
   FROM dore_options_plans WHERE status = 'CLOSED' AND entry_locked > 0;
2. python scripts/eval_sector_rotation.py plans.csv

Each plan sees only bars dated BEFORE its created_date. Limits: today's Nifty 500 membership and
sector map are used (survivorship), history may be split-adjusted later, and last_premium is the
last seen premium, not a fill. Read small buckets as noise.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.sector_map import build_sector_benchmark_frames, get_sector
from utils.sector_rotation import _normalize_date_index
from utils.sector_rotation_signal import compute_sector_rotation_map

BARS, MIN_BARS = 280, 210      # same window and peer filter as the live path


def rotation_as_of(closes: dict, nifty: pd.Series, date) -> dict:
    date = pd.Timestamp(date).normalize()
    past = {s: c[c.index < date].tail(BARS) for s, c in closes.items()}
    past = {s: c for s, c in past.items() if len(c) >= MIN_BARS}
    frames = {k: v.ffill() for k, v in build_sector_benchmark_frames(past).items()}
    return compute_sector_rotation_map(frames, nifty, today=date)


def evaluate(plans: pd.DataFrame, closes: dict, nifty: pd.Series) -> pd.DataFrame:
    """One row per bucket (supports / neutral / opposes): plans, win rate, mean and median return."""
    cache, rows = {}, []
    for p in plans.itertuples():
        day = pd.Timestamp(p.created_date).normalize()
        if day not in cache:
            cache[day] = rotation_as_of(closes, nifty, day)
        info = cache[day].get(get_sector(p.symbol))
        if info is None or not p.entry_locked > 0 or pd.isna(p.last_premium):
            continue
        aligned = info["signal"] * (1 if str(p.direction).upper() == "CE" else -1)
        rows.append({"bucket": "supports" if aligned > 0 else "opposes" if aligned < 0 else "neutral",
                     "direction": str(p.direction).upper(), "ret": p.last_premium / p.entry_locked - 1.0})
    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows).groupby(["direction", "bucket"])["ret"]
            .agg(plans="count", win_rate=lambda r: (r > 0).mean(), mean_return="mean", median_return="median"))


def main(path: str) -> None:
    from utils.history_store import get_history
    from utils.scanner_engine import NIFTY500_SYMBOLS, fetch_nifty

    plans = pd.read_csv(path)
    data = get_history(list(NIFTY500_SYMBOLS), years=2.0, min_bars=0, source="yfinance")
    closes = {s: _normalize_date_index(d["close"].dropna()) for s, d in data.items()
              if d is not None and "close" in d.columns}
    out = evaluate(plans, closes, fetch_nifty("2y", source="yfinance"))
    print(out.to_string() if len(out) else "No plans could be evaluated.")


if __name__ == "__main__":
    main(sys.argv[1])
