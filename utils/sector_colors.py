"""Stable, individual colour per sector for charts (RRG trails, swatches).

[2026-12-08] The rotation map used to colour every trail by its quadrant, so sectors in the same quadrant
were indistinguishable. Each sector now owns one colour (same colour on every page/refresh); the quadrant
is still shown by the background shading, corner labels and the ring round the end dot.
"""
from __future__ import annotations

import colorsys
import hashlib

SECTOR_COLORS: dict[str, str] = {
    # Golden-angle hues with alternating lightness (>= 0.6, readable on the dark theme); the closest
    # pair of colours is ~50 apart in RGB distance. Fixed per name so a sector never changes colour.
    "IT": "#F4D03D", "Banking": "#B36DF7", "Financials": "#9EF9B1", "Pharma": "#F43D4B",
    "Healthcare": "#6DA0F7", "Auto": "#DAF99E", "FMCG": "#F43DEB", "Metals": "#6DF7D5",
    "Oil & Gas": "#F9C89E", "Chemicals": "#5D3DF4", "Engineering": "#7DF76D",
    "Capital Goods": "#F99EC3", "Power": "#3DBEF4", "Realty": "#F6F76D", "Cement": "#DF9EF9",
    "Defence": "#3DF48A", "Telecom": "#F77F6D", "Media": "#9EACF9", "Textiles": "#90F43D",
    "Consumer Durables": "#F76DD4", "Diversified": "#9EF9F6",
}


def _fallback(sector: str) -> str:
    """Deterministic colour for a sector not in the table (golden-angle hue from a stable hash)."""
    h = int(hashlib.md5(sector.encode("utf-8")).hexdigest()[:8], 16)
    hue = (h * 0.61803398875) % 1.0
    r, g, b = colorsys.hls_to_rgb(hue, 0.62, 0.72)
    return "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))


def sector_color(sector: str) -> str:
    return SECTOR_COLORS.get(str(sector), _fallback(str(sector)))


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def with_alpha(hex_color: str, alpha: float) -> str:
    """'#RRGGBB' -> 'rgba(r,g,b,a)' (lighter on a dark background as alpha drops)."""
    r, g, b = _rgb(hex_color)
    return f"rgba({r},{g},{b},{max(0.0, min(1.0, alpha)):.2f})"


def darken(hex_color: str, amount: float = 0.35) -> str:
    """Blend toward black by `amount` (0 = unchanged, 1 = black)."""
    r, g, b = _rgb(hex_color)
    k = 1.0 - max(0.0, min(1.0, amount))
    return "#{:02X}{:02X}{:02X}".format(int(r * k), int(g * k), int(b * k))
