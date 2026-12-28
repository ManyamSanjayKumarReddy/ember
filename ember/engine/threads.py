"""How many CPU threads to use: one per fast core, and no more than this process may have."""

from __future__ import annotations


def detect_threads() -> int:
    """fast_cores(), but no more than the CPUs this process may use (cpus_allowed, Step 74)."""
    return max(1, min(fast_cores(), cpus_allowed()))


def fast_cores() -> int:
    """One thread per *performance* core.

    Measured in BUILD_LOG Steps 10 and 16: work is split evenly between threads,
    so every layer waits for the slowest one. On hybrid Intel CPUs (P-cores +
    E-cores) adding slow E-cores or hyper-threads makes decode *slower*.
    We count physical cores running at the highest max frequency.
    """
    import os
    from pathlib import Path
    cores: dict[tuple, int] = {}
    for cpu in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        try:
            freq = int((cpu / "cpufreq/cpuinfo_max_freq").read_text())
            pkg = (cpu / "topology/physical_package_id").read_text().strip()
            core = (cpu / "topology/core_id").read_text().strip()
        except (OSError, ValueError):
            continue
        cores[(pkg, core)] = freq
    if not cores:                       # not Linux, or no cpufreq info
        n = max(1, (os.cpu_count() or 2) // 2)
    else:
        top = max(cores.values())
        n = sum(1 for f in cores.values() if f >= top * 0.95)
    return max(1, n)


def cpus_allowed(root: str = "/sys/fs/cgroup") -> int:
    """How many CPUs this process may really use (Step 74).

    The /sys/devices/system/cpu count above is the *machine's*. In a container
    the process may be pinned to fewer CPUs (affinity) or given a time quota:
    cgroup v2 `cpu.max` holds "quota period", e.g. "400000 100000" = 4 CPUs.
    More threads than that take turns on the CPUs they share, and every layer
    waits for the slowest thread (oversubscription).
    """
    import math
    import os
    from pathlib import Path
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path(root, "cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        try:                            # cgroup v1
            quota = int(Path(root, "cpu/cpu.cfs_quota_us").read_text())
            period = int(Path(root, "cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                n = min(n, max(1, math.ceil(quota / period)))
        except (OSError, ValueError):
            pass
    return max(1, n)


DEFAULT_THREADS = detect_threads()
