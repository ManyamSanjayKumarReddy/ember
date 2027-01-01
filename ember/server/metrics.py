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
        self.sleeps = {"idle": 0, "request": 0, "room": 0,     # room: another model needed its place
                       "ram": 0, "deep_ram": 0, "deep_request": 0}      # RAM was short; deep_...: went into deep sleep
        self.pauses = 0
        self.ahead_tokens = 0                   # read while nobody waited (Step 137)


def _num(x) -> str:
    return repr(round(x, 6)) if isinstance(x, float) else str(x)


def render(models: dict[str, list[tuple]], server: list[tuple] = ()) -> str:
    """models: name -> rows of (metric, type, help, value); value: a number, {(label, value): number} or a Histogram.
    server: rows that belong to no model. All values of one metric must stand together, so rows are grouped by it."""
    out: dict[str, list[str]] = {}

    def line(lines, name, value, labels):
        text = ",".join(f'{k}="{v}"' for k, v in labels)
        lines.append(f"{name}{{{text}}} {_num(value)}" if text else f"{name} {_num(value)}")
    rows = [([("model", m.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n"))], r)
            for m, rs in models.items() for r in rs] + [([], r) for r in server]
    for who, (name, kind, text, value) in rows:
        name = "ember_" + name
        lines = out.setdefault(name, [f"# HELP {name} {text}", f"# TYPE {name} {kind}"])
        if isinstance(value, Histogram):
            n = 0
            for bound, c in zip([*value.bounds, "+Inf"], list(value.counts)):
                n += c
                line(lines, name + "_bucket", n, who + [("le", bound)])
            line(lines, name + "_sum", value.sum, who)
            line(lines, name + "_count", n, who)
        elif isinstance(value, dict):
            for label, x in value.items():
                line(lines, name, x, who + [label])
        else:
            line(lines, name, value, who)
    return "\n".join(x for lines in out.values() for x in lines) + "\n"
