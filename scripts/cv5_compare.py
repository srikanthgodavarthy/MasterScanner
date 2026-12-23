"""
CV4 vs CV5-shadow on a backtest trades CSV exported with cv5_shadow_enabled=True.

    python scripts/cv5_compare.py trades.csv

Per score: Spearman rho vs R, and mean R of top third minus bottom third,
for the first and second half of the sample (split by entry date).
Caveat: trades were admitted by CV4, so this only measures ranking within
CV4's selection.
"""
import sys

import pandas as pd

PAIRS = {
    "leadership_score": ["cv5_leadership"],
    "conviction_score": ["cv5_conviction", "cv5_conviction_sb", "cv5_conviction_graded"],
    "entry_quality_score": ["cv5_entry_quality", "cv5_entry_quality_smc"],
}


def stats(d: pd.DataFrame, col: str) -> tuple:
    if len(d) < 30 or d[col].nunique() < 3:
        return float("nan"), float("nan")
    rank = d[col].rank(method="first")
    third = pd.qcut(rank, 3, labels=False)
    rho = d[col].rank().corr(d["R"].rank())
    return rho, d.R[third == 2].mean() - d.R[third == 0].mean()


def main(path: str) -> None:
    df = pd.read_csv(path)
    if "cv5_leadership" not in df:
        sys.exit("No cv5_* columns: rerun the backtest with cv5_shadow_enabled=True")
    if "passed_gate" in df:
        df = df[df.passed_gate.astype(str).str.lower() == "true"]
    risk = df.entry_price - df.sl
    df = df.assign(R=(df.exit_price - df.entry_price) / risk)[risk > 0]
    df = df.dropna(subset=["R", "cv5_leadership"]).sort_values("entry_date")
    half = len(df) // 2
    print(f"trades={len(df)}")
    print(f"{'score':24}{'rho H1':>9}{'rho H2':>9}{'spread H1':>11}{'spread H2':>11}")
    for live, shadows in PAIRS.items():
        for col in [live, *shadows]:
            (r1, s1), (r2, s2) = stats(df.iloc[:half], col), stats(df.iloc[half:], col)
            print(f"{col:24}{r1:9.3f}{r2:9.3f}{s1:11.3f}{s2:11.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
