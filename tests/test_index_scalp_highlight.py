from datetime import datetime

from pages import scanner

FILL = "rgba(63,185,80,0.28)"
RED = "rgba(248,81,73,0.30)"


def _plan(**kw):
    at = datetime(2026, 12, 28, 13, 21)
    p = {"index_name": "BANKNIFTY", "direction": "CE", "seen_at": at, "time_stop": at, "closed_at": at,
         "contract": {"strike": 63000}, "t1_hit_at": None, "closed_reason": "TIME", "result_r": 0.0,
         "levels": {"premium": {"entry": 275.9, "stop_est": 236.5, "t1_est": 335.5, "t2_est": 395.0},
                    "index": {"stop": 63013, "t1": 63203, "t2": 63318}}}
    p.update(kw)
    return p


def test_open_plan_marks_only_a_hit_t1():
    assert FILL not in scanner._index_scalp_plans_html([_plan()], closed=False)
    h = scanner._index_scalp_plans_html([_plan(t1_hit_at=datetime(2026, 12, 28, 13, 40))], closed=False)
    assert h.count(FILL) == 1 and "63,203" in h.split(FILL)[1].split("</td>")[0]


def test_closed_plan_marks_reason_on_sl_or_target():
    sl = scanner._index_scalp_plans_html([_plan(closed_reason="SL")], closed=True)
    assert sl.count(RED) == 1 and FILL not in sl
    for reason in ("T1", "T2"):
        assert scanner._index_scalp_plans_html([_plan(closed_reason=reason)], closed=True).count(FILL) == 1
    assert FILL not in scanner._index_scalp_plans_html([_plan()], closed=True)
