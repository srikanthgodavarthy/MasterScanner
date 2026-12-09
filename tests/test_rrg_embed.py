"""Interactive RRG embed: payload shape, HTML contract, and (when Chromium is available) real browser behaviour."""
import json
import os

import pandas as pd
import pytest

from utils.rrg_embed import (PLOTLY_CDN, RRG_QUADRANTS, build_rrg_payload, rrg_embed_html, sector_day_change)


def _rrg():
    def trail(x0, y0, dx, dy):
        return [{"date": f"2024-10-{25 + i:02d}", "rs_ratio": x0 + i * dx, "rs_momentum": y0 + i * dy} for i in range(5)]
    rows = [("IT", "Leading", "Weakening", trail(100.2, 100.1, .1, .1)),
            ("Pharma", "Weakening", "Weakening", trail(100.5, 99.6, -.1, -.05)),
            ("Auto", "Lagging", "Lagging", trail(98.0, 98.2, -.1, -.1)),
            ("Metal", "Improving", "Lagging", trail(99.0, 99.6, .1, .1))]
    return pd.DataFrame([{"Sector": n, "Quadrant": q, "PrevQuadrant": pq, "RsRatio": t[-1]["rs_ratio"],
                          "RsMomentum": t[-1]["rs_momentum"], "Distance": abs(t[-1]["rs_ratio"] - 100) + 0.1 * i,
                          "HeadingDeg": 0.0, "StockCount": 10 + i, "Trail": t}
                         for i, (n, q, pq, t) in enumerate(rows)])


def test_payload_shape_order_and_normalised_distance():
    p = build_rrg_payload(_rrg(), {"IT": 1.25, "Auto": -0.4}, "d")
    assert p["tf"] == "D" and [s["name"] for s in p["sectors"]] == ["IT", "Pharma", "Auto", "Metal"]
    assert max(s["dist"] for s in p["sectors"]) == 1.0 and all(0 <= s["dist"] <= 1 for s in p["sectors"])
    by = {s["name"]: s for s in p["sectors"]}
    assert by["IT"]["chg"] == 1.25 and by["Pharma"]["chg"] is None            # missing quote stays None
    assert by["IT"]["xs"][0] == 100.2 and by["IT"]["dates"][0] == "2024-10-25" and by["Metal"]["prev"] == "Lagging"
    json.dumps(p)                                                               # fully JSON-able


def test_short_trails_are_dropped_and_empty_is_safe():
    r = _rrg(); r.at[0, "Trail"] = r.at[0, "Trail"][:1]
    assert [s["name"] for s in build_rrg_payload(r)["sectors"]] == ["Pharma", "Auto", "Metal"]
    assert build_rrg_payload(None)["sectors"] == []


def test_day_change_is_equal_weighted_sector_mean():
    df = pd.DataFrame({"Stock": ["A", "B", "C", "D"], "%Chg": [1.0, 3.0, -2.0, None]})
    m = sector_day_change(df, sector_of=lambda s: "IT" if s in "AB" else "Auto")
    assert m == {"IT": 2.0, "Auto": -2.0}
    assert sector_day_change(pd.DataFrame({"Stock": ["A"]})) == {}


def test_html_contract_controls_and_safe_embedding():
    p = build_rrg_payload(_rrg())
    p["sectors"][0]["name"] = "</script><b>x"                                   # hostile name must not break out
    h = rrg_embed_html(p)
    assert PLOTLY_CDN in h and h.count("</script>") == 2                          # plotly tag + our script only
    for needle in ('data-view="fit"', 'data-view="center"', 'data-view="max"', 'id="play"', 'id="lab"',
                   'data-col="quadrant"', 'id="zin"', 'id="zout"', "IMPROVING"[:3]):
        assert needle in h
    assert all(q in h for q in RRG_QUADRANTS)
    assert "__PAYLOAD__" not in h and "__PLOTLY_SRC__" not in h


# ── real browser (skipped where Chromium / plotly.min.js are unavailable) ───────────────────────────────────
@pytest.fixture(scope="module")
def page(tmp_path_factory):
    sync = pytest.importorskip("playwright.sync_api")
    plotly = pytest.importorskip("plotly")
    js = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
    if not os.path.exists(js):
        pytest.skip("plotly.min.js not bundled")
    f = tmp_path_factory.mktemp("rrg") / "rrg.html"
    f.write_text(rrg_embed_html(build_rrg_payload(_rrg(), {"IT": 0.5}), plotly_src="file://" + js))
    with sync.sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception as e:                                                    # no browser installed
            pytest.skip(f"chromium unavailable: {e}")
        pg = b.new_page(viewport={"width": 1180, "height": 700})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto("file://" + str(f)); pg.wait_for_timeout(1200)
        pg.errs = errs
        yield pg
        b.close()


def _rng(pg):
    return pg.evaluate("(()=>{const f=document.querySelector('#chart')._fullLayout;return [f.xaxis.range,f.yaxis.range]})()")


def test_browser_renders_rows_header_and_no_errors(page):
    assert page.inner_text("#range") == "25 Oct 2024 to 29 Oct 2024"
    assert page.locator(".row").count() == 4 and page.locator(".row .new").count() == 2     # IT + Metal changed quadrant
    assert page.evaluate("document.querySelector('#chart').data.length") == 12                # 3 traces per sector
    assert page.errs == []


def test_browser_views_zoom_and_sector_toggle(page):
    page.click("[data-view=center]"); page.wait_for_timeout(300)
    (x0, x1), (y0, y1) = _rng(page)
    assert abs((x0 + x1) / 2 - 100) < .02 and abs((y0 + y1) / 2 - 100) < .02
    page.click("[data-view=max]"); page.wait_for_timeout(300)
    assert _rng(page)[0][1] - _rng(page)[0][0] > x1 - x0
    page.click("[data-view=fit]"); page.wait_for_timeout(300)
    w = _rng(page)[0][1] - _rng(page)[0][0]
    page.click("#zin"); page.wait_for_timeout(300)
    assert _rng(page)[0][1] - _rng(page)[0][0] < w
    page.click("[data-view=fit]"); page.click(".row[data-name='Auto'] input"); page.wait_for_timeout(300)
    assert page.evaluate("document.querySelector('#chart').data.filter(t=>t.visible!==false).length/3") == 3
    page.click("#all"); page.wait_for_timeout(300)
    assert page.evaluate("document.querySelector('#chart').data.filter(t=>t.visible!==false).length/3") == 4


def test_browser_play_label_and_colour_mode(page):
    page.click("#play"); page.wait_for_timeout(600)
    assert 2 <= page.evaluate("window.__rrg.state.k") < 5
    page.wait_for_timeout(2500)
    assert page.evaluate("window.__rrg.state.k") == 5 and not page.evaluate("window.__rrg.state.playing")
    page.uncheck("#lab"); page.wait_for_timeout(200)
    assert set(page.evaluate("document.querySelector('#chart').data.filter((t,i)=>i%3==2).map(t=>t.mode)")) == {"markers"}
    page.check("#lab")
    q = page.evaluate("document.querySelector('#chart').data[0].line.color")
    page.click("[data-col=sector]"); page.wait_for_timeout(300)
    assert page.evaluate("document.querySelector('#chart').data[0].line.color") != q
    assert page.errs == []
