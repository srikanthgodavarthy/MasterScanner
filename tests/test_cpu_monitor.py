"""CPU monitor: logging only."""
import threading
import time

from utils import cpu_monitor as cm


def test_report_attributes_cpu_to_the_busy_thread():
    stop = threading.Event()

    def busy():
        while not stop.is_set():
            sum(range(1000))
    t = threading.Thread(target=busy, name="scan-test_2", daemon=True)
    t.start()
    before = cm.sample()
    time.sleep(1.0)
    after = cm.sample()
    stop.set()
    t.join()
    line = cm.report(before, after)
    assert "scan-test " in line and "cores" in line


def test_throttle_counters_both_cgroup_versions(monkeypatch):
    monkeypatch.setattr(cm, "_read", lambda p: "nr_periods 9\nnr_throttled 4\nthrottled_usec 2500000")
    assert cm.throttle_counters() == (4, 2.5)
    monkeypatch.setattr(cm, "_read", lambda p: "nr_throttled 4\nthrottled_time 2500000000")
    assert cm.throttle_counters() == (4, 2.5)
    monkeypatch.setattr(cm, "_read", lambda p: "")
    assert cm.throttle_counters() is None and cm.quota_cores() is None


def test_starts_once_and_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("MASTERSCANNER_CPU_MONITOR", "0")
    assert cm.start_cpu_monitor() is False
    monkeypatch.delenv("MASTERSCANNER_CPU_MONITOR")
    cm.start_cpu_monitor()
    first = cm._thread
    cm.start_cpu_monitor()
    assert cm._thread is first
