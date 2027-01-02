"""How many CPUs this process may use. Libraries that start their own threads count the machine's instead."""
from __future__ import annotations

import os
from pathlib import Path

_LIMIT_FILE = Path("/sys/fs/cgroup/cpu.max")             # a container's own (cgroup v2): "<quota> <period>"


def usable_cpus() -> int:
    """How many CPUs this process may use. A container's CPU limit (`docker run --cpus`, Kubernetes) doesn't show in
    the affinity: it allows so much CPU time per period, on any CPU, and once that is used up, the whole container
    waits for the next period, serving too. So 1.5 CPUs count as one: two threads would use the time up."""
    if hasattr(os, "process_cpu_count"):                 # Python 3.13
        cpus = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):               # not on macOS and Windows
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count()
    cpus = cpus or 1
    try:
        quota, period = _LIMIT_FILE.read_text().split()
        if quota != "max":
            cpus = min(cpus, int(quota) // int(period))
    except (OSError, ValueError):                        # no such file: no limit
        pass
    return max(cpus, 1)


def cores() -> int:
    """How many physical cores the machine has: fewer than CPUs where each core shows up as two (hyperthreads)."""
    try:
        cpus = Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/thread_siblings_list")
        found = len({f.read_text() for f in cpus})
    except OSError:
        found = 0
    return found or os.cpu_count() or 1
