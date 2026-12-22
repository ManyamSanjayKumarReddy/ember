"""Prometheus metrics, written by hand (BUILD_LOG Step 93; VISION F25): the text format is a few lines per number.

The worker thread updates them, HTTP threads read them; every update is one assignment, so no lock is needed.
"""
from __future__ import annotations

from bisect import bisect_left

SECONDS = (.01, .02, .05, .1, .15, .2, .3, .5, .75, 1, 2, 5, 10, 30, 60)


class Histogram:
    def __init__(self, bounds=SECONDS):
        self.bounds, self.counts, self.sum = bounds, [0] * (len(bounds) + 1), 0.0

    def observe(self, x: float) -> None:
        self.counts[bisect_left(self.bounds, x)] += 1
        self.sum += x


class Metrics:
    def __init__(self):
        self.requests = {"stop": 0, "length": 0, "error": 0, "cancelled": 0}
        self.prompt_tokens = self.cached_tokens = self.generated_tokens = 0
        self.ttft = Histogram()                 # request arrived -> first token, model awake
        self.cold_ttft = Histogram()            # the same for requests that found the model asleep or unloaded
        self.wake = Histogram()                 # until the weights are on the GPU
        self.load = Histogram()
        self.sleeps = {"idle": 0, "request": 0}


def _num(x) -> str:
    return repr(round(x, 6)) if isinstance(x, float) else str(x)


def render(rows: list[tuple[str, str, str, object]], model: str) -> str:
    """rows: (name, type, help, value); value: a number, {label=value pair: number} or a Histogram."""
    esc = model.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    out = []

    def line(name, value, extra=""):
        out.append(f'{name}{{model="{esc}"{extra}}} {_num(value)}')
    for name, kind, text, value in rows:
        name = "ember_" + name
        out += [f"# HELP {name} {text}", f"# TYPE {name} {kind}"]
        if isinstance(value, Histogram):
            n, counts = 0, list(value.counts)
            for bound, c in zip([*value.bounds, "+Inf"], counts):
                n += c
                line(name + "_bucket", n, f',le="{bound}"')
            line(name + "_sum", value.sum)
            line(name + "_count", n)
        elif isinstance(value, dict):
            for (label, v), x in value.items():
                line(name, x, f',{label}="{v}"')
        else:
            line(name, value)
    return "\n".join(out) + "\n"
