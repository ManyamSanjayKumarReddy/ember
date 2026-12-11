"""Benchmark conditions: warn when the machine isn't in a state to measure fairly.

A benchmark measures the code *and the machine*. On battery, laptops lower CPU
clocks, other busy programs steal the few fast cores we use (BUILD_LOG Step 29),
and a hot CPU lowers its own boost clock (Step 30).
"""

from __future__ import annotations

import os
from pathlib import Path


def cpu_temperature() -> float | None:
    """CPU package temperature in °C (Linux, Intel/AMD), or None if unknown."""
    zones = {}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            zones[(zone / "type").read_text().strip()] = zone
        except OSError:
            pass
    for kind in ("x86_pkg_temp", "k10temp", "TCPU"):      # most specific sensor first
        if kind in zones:
            try:
                return int((zones[kind] / "temp").read_text()) / 1000
            except (OSError, ValueError):
                pass
    return None


def benchmark_warnings() -> list[str]:
    warnings = []
    for bat in Path("/sys/class/power_supply").glob("BAT*"):
        try:
            if (bat / "status").read_text().strip() == "Discharging":
                warnings.append("running on battery: CPU clocks are lowered; plug in the charger")
        except OSError:
            pass
    try:
        load1 = os.getloadavg()[0]
        if load1 > 1.5:
            warnings.append(f"system is busy (load average {load1:.1f}): close other heavy apps "
                            f"(browsers, IDEs) for stable numbers")
    except OSError:
        pass
    temp = cpu_temperature()
    if temp is not None and temp > 80:
        warnings.append(f"CPU is hot ({temp:.0f} °C): it will lower its boost clock; let it cool down")
    return warnings


def print_benchmark_warnings(log=print) -> None:
    for w in benchmark_warnings():
        log(f"⚠ benchmark conditions: {w}")
