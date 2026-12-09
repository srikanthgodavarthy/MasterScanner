"""[2026-12-08] Individual sector colours on the rotation map: lighter trail line, darker arrowhead."""
import itertools
import re

import pandas as pd

from utils.sector_colors import SECTOR_COLORS, darken, sector_color, with_alpha


def _rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _lum(h):
    r, g, b = _rgb(h)
    return 0.299 * r + 0.587 * g + 0.114 * b


def test_every_sector_has_a_valid_unique_and_readable_colour():
    cols = list(SECTOR_COLORS.values())
    assert all(re.fullmatch(r"#[0-9A-F]{6}", c) for c in cols)
    assert len(set(cols)) == len(cols)
    assert min(_lum(c) for c in cols) > 70                      # readable on the dark theme


def test_colours_are_visually_distinct():
    d = lambda a, b: sum((x - y) ** 2 for x, y in zip(_rgb(a), _rgb(b))) ** 0.5
    assert min(d(a, b) for a, b in itertools.combinations(SECTOR_COLORS.values(), 2)) >= 45


def test_unknown_sector_gets_a_stable_colour():
    assert sector_color("Brand New Sector") == sector_color("Brand New Sector")
    assert re.fullmatch(r"#[0-9A-F]{6}", sector_color("Brand New Sector"))
    assert sector_color("Brand New Sector") != sector_color("Another One")


def test_alpha_and_darken_helpers():
    assert with_alpha("#FF8000", 0.4) == "rgba(255,128,0,0.40)"
    assert with_alpha("#FF8000", 9) == "rgba(255,128,0,1.00)"
    assert darken("#FF8000", 0.5) == "#7F4000" and darken("#FF8000", 0) == "#FF8000"
    assert _lum(darken("#6DA0F7", 0.4)) < _lum("#6DA0F7")


def _rrg():
    def trail(x0, y0):
        return [{"rs_ratio": x0 + i * 0.3, "rs_momentum": y0 + i * 0.2, "date": f"d{i}"} for i in range(5)]
    return pd.DataFrame([
        {"Sector": "IT", "Quadrant": "Leading", "PrevQuadrant": "Leading", "StockCount": 20, "Trail": trail(100.4, 100.2)},
        {"Sector": "Cement", "Quadrant": "Lagging", "PrevQuadrant": "Improving", "StockCount": 8, "Trail": trail(98.0, 98.0)},
    ])


def test_rrg_payload_carries_sector_colour_and_quadrant_palette():
    from utils.rrg_embed import RRG_QUADRANTS, build_rrg_payload
    rrg = _rrg()
    rrg["Distance"] = [1.0, 2.0]; rrg["RsRatio"] = [101.0, 98.0]; rrg["RsMomentum"] = [101.0, 98.0]
    p = build_rrg_payload(rrg)
    by = {s["name"]: s for s in p["sectors"]}
    assert by["IT"]["color"] == sector_color("IT") and by["Cement"]["color"] == sector_color("Cement")
    assert by["IT"]["color"] != by["Cement"]["color"]
    assert by["IT"]["quadrant"] == "Leading" and by["Cement"]["prev"] == "Improving"
    assert set(p["quadrants"]) == set(RRG_QUADRANTS) == {"Leading", "Weakening", "Lagging", "Improving"}