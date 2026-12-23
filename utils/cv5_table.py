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


def _num(v):
    return None if v is None or pd.isna(v) else float(v)


def cv5_table_html(df: pd.DataFrame) -> str:
    if "cv5_leadership" not in df.columns or df["cv5_leadership"].isna().all():
        return "<small>No CV5 values in this scan yet. Run a new scan.</small>"
    td = 'style="padding:5px 7px;text-align:center;white-space:nowrap"'
    head1 = '<th rowspan="2" style="padding:5px 10px;text-align:left">Stock</th>'
    head1 += "".join(f'<th rowspan="2" {td}>{n}5<br><small>vs CV4</small></th>' for n, _, _ in _TOTALS)
    head2 = ""
    for group, colour, cols in _GROUPS:
        head1 += f'<th colspan="{len(cols)}" style="text-align:center;color:{colour}">{group}</th>'
        head2 += "".join(
            f'<th {td}>{label}<br><small>{f"/{mx}" if mx else ""}</small></th>' for _, label, mx in cols)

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
            "<small>Shadow only: does not affect Class, ranking or plans.</small></div>")
