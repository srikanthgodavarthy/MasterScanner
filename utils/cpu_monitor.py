"""utils/cpu_monitor.py -- logging only: who uses this process's CPU, and is the Linux CPU quota throttling it?

One line a minute, e.g.
  [cpu] 0.42 cores | scan-live_scanner 0.21, MainThread 0.05, other/exited 0.16 | quota 1.0 cores, throttled 12 periods 3.4s
"cores" = CPU seconds / elapsed seconds. Threads that started and ended inside the minute appear in "other/exited".
Throttle counters come from the container's cgroup files and are reported "unavailable" where they are hidden.
Set MASTERSCANNER_CPU_MONITOR=0 to switch off."""
from __future__ import annotations

import logging
import os
import re
import threading
import time

logger = logging.getLogger(__name__)
INTERVAL_SECS = 60
_STAT_PATHS = ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu/cpu.stat", "/sys/fs/cgroup/cpu,cpuacct/cpu.stat")
_lock = threading.Lock()
_thread: threading.Thread | None = None


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def throttle_counters() -> tuple | None:
    """(throttled periods, throttled seconds), cumulative. None where the container hides them."""
    for path in _STAT_PATHS:
        kv = dict(line.split()[:2] for line in _read(path).splitlines() if len(line.split()) >= 2)
        if "nr_throttled" in kv:
            secs = (int(kv["throttled_usec"]) / 1e6 if "throttled_usec" in kv       # cgroup v2
                    else int(kv.get("throttled_time", 0)) / 1e9)                    # cgroup v1
            return int(kv["nr_throttled"]), secs
    return None


def quota_cores() -> float | None:
    v2 = _read("/sys/fs/cgroup/cpu.max").split()
    if len(v2) == 2 and v2[0] != "max":
        return int(v2[0]) / int(v2[1])
    quota, period = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    return int(quota) / int(period) if quota and period and int(quota) > 0 else None


def thread_cpu() -> dict:
    """{native thread id: (name, CPU seconds)}."""
    import psutil
    names = {t.native_id: t.name for t in threading.enumerate()}
    return {t.id: (names.get(t.id, "native"), t.user_time + t.system_time) for t in psutil.Process().threads()}


def sample() -> dict:
    return {"at": time.monotonic(), "cpu": time.process_time(), "threads": thread_cpu(),
            "throttle": throttle_counters()}


def report(before: dict, after: dict, top: int = 6) -> str:
    wall = max(after["at"] - before["at"], 1e-6)
    total = max(after["cpu"] - before["cpu"], 0.0)
    by_name: dict = {}
    for tid, (name, secs) in after["threads"].items():
        used = secs - before["threads"].get(tid, (name, 0.0))[1]
        name = re.sub(r"_\d+$", "", name)                       # pool workers: scorer-pool-3_0 -> scorer-pool-3
        by_name[name] = by_name.get(name, 0.0) + max(used, 0.0)
    ranked = sorted(by_name.items(), key=lambda kv: -kv[1])[:top]
    rest = max(total - sum(v for _, v in ranked), 0.0)
    parts = ", ".join(f"{n} {v / wall:.2f}" for n, v in ranked if v / wall >= 0.01)
    quota = quota_cores()
    text = f"{total / wall:.2f} cores | {parts}{', ' if parts else ''}other/exited {rest / wall:.2f}"
    text += f" | quota {quota:g} cores" if quota else " | quota unknown"
    if before["throttle"] and after["throttle"]:
        periods = after["throttle"][0] - before["throttle"][0]
        secs = after["throttle"][1] - before["throttle"][1]
        return text + f", throttled {periods} periods {secs:.1f}s"
    return text + ", throttle counters unavailable"


def _run() -> None:
    previous = None
    while True:
        try:
            current = sample()
            if previous:
                logger.info("[cpu] %s", report(previous, current))
            previous = current
        except Exception:                                       # noqa: BLE001 -- never disturb the app
            logger.warning("[cpu] sample failed", exc_info=True)
        time.sleep(INTERVAL_SECS)


def start_cpu_monitor() -> bool:
    """Start once per process (Streamlit reruns app.py many times). False when switched off."""
    global _thread
    if os.environ.get("MASTERSCANNER_CPU_MONITOR", "1") == "0":
        return False
    with _lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_run, name="cpu-monitor", daemon=True)
            _thread.start()
    return True
