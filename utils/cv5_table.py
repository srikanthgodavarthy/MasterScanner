"""CV5 shadow breakdown table (display only). See utils/cv5_shadow.py."""
from html import escape

import pandas as pd

# (group, colour, [(column, label, max)])
_GROUPS = (
    ("Leadership", "#a371f7", [
        ("_cv5_ls_rs", "RS", 30), ("_cv5_ls_trend", "Trend", 25), ("_cv5_ls_persist", "Persist", 15),
        ("_cv5_ls_sector", "Sector", 15), ("_cv5_ls_participation", "Particip.", 10),
        ("_cv5_ls_structure", "Structure", 5), ("cv5_deterioration", "Flags (−4)", 4)]),
    ("Conviction", "#3fb950", [
        ("_cv5_cv_trend", "Trend", 24), ("_cv5_cv_momentum", "Momentum", 24), ("_cv5_cv_rs", "RS", 18),
        ("_cv5_cv_volume", "Volume", 12), ("_cv5_cv_regime", "Regime", 12), ("_cv5_cv_setup", "Setup", 12),
        ("cv5_conviction_sb", "+SB total", 100), ("cv5_conviction_graded", "Graded total", 100)]),
    ("Entry Quality", "#d29922", [
        ("_cv5_eq_trend", "Trend", 27), ("_cv5_eq_timing", "Timing", 20), ("_cv5_eq_location", "Location", 20),
        ("_cv5_eq_volume", "Volume", 13), ("_cv5_eq_extension", "Extension", 20),
        ("cv5_entry_quality_smc", "SMC total", 100), ("cv5_room_r", "Room (R)", 0)]),
)
# Header pairs: (label, CV4 column, CV5 column)
_TOTALS = (("L", "CV1_Leadership", "cv5_leadership"), ("C", "CV1_Conviction", "cv5_conviction"),
           ("EQ", "CV1_EntryQuality", "cv5_entry_quality"))


def _pts(scale):
    """Points as they appear in the column: Conviction x100/85, Entry Quality x100/75."""
    return lambda raw: f"+{raw * scale:.1f}".replace(".0", "")


_c, _e = _pts(100 / 85), _pts(100 / 75)

# Header hover text. Mirrors utils/cv5_shadow.py: change both together.
_TIPS = {
    "L": "CV5 Leadership (0-100): sum of the Leadership columns, minus 4 per flag.\nSmall number = CV5 minus CV4.",
    "C": "CV5 Conviction (0-100), without SMC.\nSmall number = CV5 minus CV4.",
    "EQ": "CV5 Entry Quality (0-100), without SMC.\nSmall number = CV5 minus CV4.",
    "_cv5_ls_rs": "Relative strength vs Nifty (stock return minus Nifty return)\n"
        "A) (2 x 3M + 6M) / 3: >15% +12, >10% +10, >5% +8, >3% +6, >0 +4, >-3% +2\n"
        "B) 0.7 x 1M + 0.3 x 5-bar: >6% +8, >3% +6, >1% +4, >0 +3, >-2% +1\n"
        "C) +2.5 for each positive: 5-bar, 1M, 3M, 6M",
    "_cv5_ls_trend": "Uptrend or EMA alignment +6\nEMA alignment +3\nUptrend +5\n"
        "Above EMA50 only, ADX: >40 +6, >30 +4, >25 +2\nEMA20 slope: >0.3 +5, >0 +3",
    "_cv5_ls_persist": "Trend age, x 7/15: 0 pts to 5 bars, rising to 5 at 20 and 15 at 30-50,\n"
        "falling to 5 at 100 and 2 at 200\n+2 for each higher high / higher low across three 10-bar blocks (max 4 steps)",
    "_cv5_ls_sector": "Weekly sector strength: >65 +10, >50 +7, >40 +3\n"
        "Direction: rising +5, flat +2, falling 0, unknown +2\nNo weekly data: 5",
    "_cv5_ls_participation": "5-bar average volume ratio: >1.5 +5, >1.2 +3, >1.0 +2\n"
        "+1 per up day on at least average volume in last 10 bars (max 5)",
    "_cv5_ls_structure": "Latest swing: HH or HL +5, EH or EL +2, otherwise 0",
    "cv5_deterioration": "Number of warning flags; each takes 4 off Leadership\n"
        "RS line down 3 bars in a row\nSector direction falling\n"
        "Stock below EMA20 while Nifty is above its EMA20\nNew price high not confirmed by RS",
    "_cv5_cv_trend": f"Above EMA50 {_c(7)}\nEMA50 higher than 8 bars ago {_c(7)}\n"
        f"EMA50 rising faster than in the previous 8 bars {_c(6)}",
    "_cv5_cv_momentum": "1M return of -8% or worse: 0 for this column\n"
        f"1M: >6% {_c(4)}, >3% {_c(3)}, >0 {_c(2)}\n3M: >12% {_c(4)}, >6% {_c(3)}, >0 {_c(2)}\n"
        f"10-bar return positive {_c(3)}, positive and accelerating {_c(6)}\n"
        f"Each positive 5-bar block of the last four {_c(1.5)}",
    "_cv5_cv_rs": f"RS vs Nifty positive over 5 bars {_c(4)}\n10 bars {_c(5)}\n20 bars {_c(6)}",
    "_cv5_cv_volume": f"Up/down volume, 10 bars: >1.5 {_c(6)}, >1.2 {_c(4)}, >1.0 {_c(2)}\n"
        f"On an up day, volume ratio: >1.5 {_c(4)}, >1.2 {_c(2)}",
    "_cv5_cv_regime": f"Nifty regime: bull {_c(10)}, neutral {_c(5)}, bear {_c(1)}",
    "_cv5_cv_setup": f"Best one only\nBase or compression breakout {_c(10)}\n"
        f"Uptrend pullback to EMA20, back above it {_c(7)}\nGolden zone {_c(6)}\nSqueeze release {_c(3)}",
    "cv5_conviction_sb": "Conviction before rescaling (max 85) plus 15 for a liquidity sweep + break.\nComparison only.",
    "cv5_conviction_graded": "Conviction before rescaling (max 85) plus graded SMC evidence "
        "(tier 1-4: 3 / 7 / 11 / 15).\nComparison only.",
    "_cv5_eq_trend": f"EMA9 bullish {_e(10)}\nPrice above EMA9 {_e(6)}\nEMA9 spread accelerating {_e(4)}",
    "_cv5_eq_timing": f"Best one only\nCCI momentum break {_e(15)}\n"
        f"Recent CCI recovery {_e(10)}\nCCI rising {_e(5)}",
    "_cv5_eq_location": f"Distance above support: up to 1 ATR {_e(7)}, 2 ATR {_e(4)}, 3 ATR {_e(2)}\n"
        f"Volume breakout, EMA20 dip or near golden zone {_e(3)}\n"
        f"Room: no resistance or 2R+ {_e(5)}, 1.5R+ {_e(3)}, 1R+ {_e(1)}",
    "_cv5_eq_volume": f"Peak trigger volume ratio: >2.0 {_e(7)}, >1.5 {_e(5)}, >1.2 {_e(3)}, >1.0 {_e(1)}\n"
        f"20-bar average traded value of Rs 10 crore or more {_e(3)}",
    "_cv5_eq_extension": "Starts full; points come off for:\n"
        "Stretch above EMA20 / EMA50, or far above the last pivot high\n"
        "(halved on a volume breakout with room left)\n"
        "Move already made since setup, room under 1.5R, setup older than 7 bars",
    "cv5_entry_quality_smc": "Entry Quality before rescaling (max 75) plus SMC zone retest, "
        "freshness and validity (max 25).\nComparison only.",
    "cv5_room_r": "Distance to nearest resistance divided by risk to stop.\n\u2013 = no overhead resistance found.",
}


def _tip(key: str) -> str:
    text = escape(_TIPS[key], quote=True).replace("\n", "&#10;")
    return f'title="{text}"'


def _num(v):
    return None if v is None or pd.isna(v) else float(v)


def cv5_table_html(df: pd.DataFrame) -> str:
    if "cv5_leadership" not in df.columns or df["cv5_leadership"].isna().all():
        return "<small>No CV5 values in this scan yet. Run a new scan.</small>"
    td = 'style="padding:5px 7px;text-align:center;white-space:nowrap"'
    head1 = '<th rowspan="2" style="padding:5px 10px;text-align:left">Stock</th>'
    head1 += "".join(f'<th rowspan="2" {td} {_tip(n)}>{n}5<br><small>vs CV4</small></th>'
                     for n, _, _ in _TOTALS)
    head2 = ""
    for group, colour, cols in _GROUPS:
        head1 += f'<th colspan="{len(cols)}" style="text-align:center;color:{colour}">{group}</th>'
        head2 += "".join(
            f'<th style="padding:5px 7px;text-align:center;white-space:nowrap;cursor:help" {_tip(col)}>'
            f'{label}<br><small>{f"/{mx}" if mx else ""}</small></th>' for col, label, mx in cols)

    body = ""
    for _, row in df.sort_values("cv5_leadership", ascending=False).iterrows():
        cells = f'<td style="padding:5px 10px"><b>{escape(str(row.get("Stock", "?")))}</b></td>'
        for _, old, new in _TOTALS:
            a, b = _num(row.get(old)), _num(row.get(new))
            delta = "" if a is None or b is None else f"<br><small>{b - a:+.0f}</small>"
            cells += f'<td {td}>{"–" if b is None else f"<b>{b:.0f}</b>"}{delta}</td>'
        for _, colour, cols in _GROUPS:
            for col, _, mx in cols:
                v = _num(row.get(col))
                if v is None:
                    cells += f"<td {td}>–</td>"
                    continue
                text = f"{v:.2f}" if col == "cv5_room_r" else f"{v:.0f}"
                bar = ""
                if mx:
                    pct = max(0, min(100, v / mx * 100))
                    fill = "#f85149" if col == "cv5_deterioration" else colour
                    bar = (f'<div style="height:3px;background:#30363d;margin-top:3px">'
                           f'<div style="height:3px;width:{pct:.0f}%;background:{fill}"></div></div>')
                cells += f"<td {td}>{text}{bar}</td>"
        body += f"<tr>{cells}</tr>"

    return ('<div style="overflow-x:auto;font-size:11px"><table style="border-collapse:collapse;width:100%">'
            f"<thead><tr>{head1}</tr><tr>{head2}</tr></thead><tbody>{body}</tbody></table>"
            "<small>Shadow only: does not affect Class, ranking or plans. "
            "Hover a column header for its scoring conditions.</small></div>")
