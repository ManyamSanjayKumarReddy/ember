"""One model's life on a server: active, asleep or unloaded (BUILD_LOG Step 93; VISION F10, F13, F14, M6).

    active    weights and KV cache on the device
    asleep    weights and cached conversations in pinned RAM; a wake copies the weights back (Steps 91-92)
              deep sleep (Step 95, `deep`): they are in files instead
    unloaded  nothing in memory; the next request loads the model from its files
`waking` and `loading` are shown on the way. Only the thread that owns the engine calls the methods that change the state.
"""
from __future__ import annotations

import gc
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..engine.engine import Engine
from ..engine.sampler import SamplingParams
from ..model.graphs import release_graph_memory
from ..server.metrics import Metrics
from ..server.report import Reports
from .host_memory import trim


class Refused(RuntimeError):
    """The model cannot do that now (HTTP 409)."""


@dataclass
class Wake:
    found: str                      # the state before: asleep, deep (sleep) or unloaded
    ready: float = 0.0              # perf_counter() when the engine could take work
    seconds: float | None = None    # until the weights were on the device; known once the GPU got there


class ModelHost:
    def __init__(self, engine: Engine, sleep_after: float | None = None, load: Callable[[], Engine] | None = None,
                 defaults: SamplingParams | None = None):
        """defaults: sampling settings for requests that name none. sleep_after: idle seconds before the model sleeps by itself; None: never. load: makes the engine again
        after `unload`."""
        self.engine: Engine | None = engine
        self.name, self.max_seq, self.tokenizer = engine.name, engine.max_seq, engine.tokenizer
        self.can_sleep = engine.model.sleeper is not None
        self.sleep_after, self.load = sleep_after, load
        self.defaults = defaults or SamplingParams()
        self.cuda = engine.model.device.type == "cuda"
        self.state = "asleep" if engine.asleep else "active"
        self.pending: list = []                     # requests that wait for the model (server.GenRequest)
        self.expected: float | None = None          # when a request was announced that has not arrived yet
        self.paused_at: float | None = None
        self.active_since = time.perf_counter()
        self.gpu_time, self.head_start, self.stepping = 0.0, 0.0, False   # pool.ModelPool.next_to_step
        self._bytes = self._size()
        self.last_used = time.time()
        self.idle_since = time.perf_counter()
        self.last_wake: Wake | None = None
        self._deepening: threading.Thread | None = None
        self.deep_error: Exception | None = None    # why the last deep sleep failed
        self.deep_retry = 0.0                       # perf_counter() before which the pool does not try again
        self.metrics = Metrics()
        self.reports = Reports(self.tokenizer)

    # ------------------------------------------------------------------ changing state (worker thread)
    def touch(self) -> None:
        self.last_used, self.idle_since = time.time(), time.perf_counter()

    def idle_left(self) -> float | None:
        """Seconds until the model should sleep by itself; None: it should not."""
        if self.sleep_after is None or not self.can_sleep or self.state != "active" or self.busy():
            return None
        return max(0.0, self.idle_since + self.sleep_after - time.perf_counter())

    def ensure_active(self) -> Engine:
        """Wake or load the model if it isn't active. If that fails, its state stays what it was."""
        if self.state == "active":
            return self.engine
        self.finish_deepening()
        before, t0 = self.state, time.perf_counter()
        w = Wake("deep" if self.deep else before)
        try:
            if self.state == "asleep":
                self.state = "waking"
                self.engine.wake()
            else:
                self.state = "loading"
                self.engine = self.load()
                w.seconds = time.perf_counter() - t0
                self.metrics.load.observe(w.seconds)
        except BaseException:
            self.state = before
            raise
        w.ready = time.perf_counter()
        self.last_wake, self.state = w, "active"
        self.active_since, self.expected, self.paused_at = w.ready, None, None
        self._bytes = self._size()
        self.touch()
        return self.engine

    def settle(self, wait: bool = False) -> None:
        """Note how long the last wake took, once the GPU has finished it."""
        w = self.last_wake
        if w is not None and w.seconds is None and self.engine is not None:
            w.seconds = self.engine.model.sleeper.wake_seconds(wait)
            if w.seconds is not None:
                self.metrics.wake.observe(w.seconds)

    def sleep(self, reason: str = "request", pause: bool = False, keep_memory: bool = False) -> None:
        """pause: even while requests are running; they wait until the model is back (Step 94)."""
        if self.state == "asleep":
            return
        if not self.can_sleep:
            raise Refused(f"{self.name} cannot sleep: the server runs with sleep off")
        if self.state != "active":
            raise Refused(f"{self.name} is {self.state}")
        if self.busy() and not pause:
            raise Refused(f"{self.name} is answering requests")
        self.settle(wait=True)
        self._bytes = self._size()
        if self.engine.has_work():
            self.paused_at = time.perf_counter()
            self.metrics.pauses += 1
        self.engine.sleep(pause, keep_memory)
        self.state = "asleep"
        self.metrics.sleeps[reason] += 1

    # Deep sleep (Step 95). Writing the files takes seconds, so a thread does it while other models go on; nobody else
    # touches a sleeping engine, and whoever wants this one waits for the thread first.
    @property
    def deep(self) -> bool:
        e = self.engine
        return self.state == "asleep" and e is not None and e.model.sleeper.deep

    def start_deepening(self, reason: str = "ram") -> None:
        if self.state != "asleep":
            raise Refused(f"{self.name} is {self.state}")
        if self.busy():
            raise Refused(f"{self.name} has requests waiting")
        if self.deep or self.deepening():
            return
        self.finish_deepening()
        self.deep_error = None

        def run(engine=self.engine):
            try:
                engine.deepen()
                self.deep_error = None
                self.metrics.sleeps["deep_" + reason] += 1
            except Exception as e:
                self.deep_error, self.deep_retry = e, time.perf_counter() + 60
                print(f"[ember] {self.name} stays in RAM: {e}", file=sys.stderr, flush=True)
        self._deepening = threading.Thread(target=run, daemon=True, name="deepen")
        self._deepening.start()

    def deepening(self) -> bool:
        return self._deepening is not None and self._deepening.is_alive()

    def finish_deepening(self) -> None:
        t = self._deepening
        if t is not None:
            t.join()
            self._deepening = None

    def unload(self) -> None:
        """Forget everything, cached conversations too, and give all memory back."""
        if self.state == "unloaded":
            return
        if self.load is None:
            raise Refused(f"{self.name} cannot be unloaded: this server could not load it again")
        if self.busy():
            raise Refused(f"{self.name} is answering requests")
        self.finish_deepening()
        self.settle(wait=True)
        arenas = []
        if self.can_sleep and self.cuda:
            self.engine.prefix_cache.clear()
            self.engine.sleep()                 # its arenas give their memory back
            arenas = self.engine.model.sleeper.arenas
        self.engine, self.state = None, "unloaded"
        gc.unfreeze()                           # Engine.warmup hid the engine from the garbage collector
        gc.collect()
        trim()
        if self.cuda:
            for a in arenas:
                a.close()                       # and their addresses, now that no tensor is left (Step 99)
            release_graph_memory()
            torch.cuda.empty_cache()
            torch._C._host_emptyCache()         # pinned RAM goes back to the system too

    # ------------------------------------------------------------------ for the pool (Step 94)
    def busy(self) -> bool:
        return bool(self.pending) or (self.engine is not None and self.engine.has_work())

    def waiting_since(self) -> float | None:
        """Since when a request has waited for this model to be on the device; None: none does."""
        ts = [r.t0 for r in self.pending[:1]] + [t for t in (self.paused_at, self.expected) if t is not None]
        return min(ts, default=None)

    def _size(self) -> int:
        e = self.engine
        models = [e.model] + ([e.drafter.model] if e.drafter is not None and e.drafter.costs_time else [])      # Step 110
        weights = sum(m.weight_bytes() for m in models)
        if not self.cuda:                       # the KV pool takes RAM only as it fills
            return weights
        if e.model.sleeper is not None:
            return e.model.sleeper.device_bytes()
        return weights + sum(m.kv_pool().n_blocks * m.kv_pool().block_bytes() for m in models)

    def device_bytes(self) -> int:
        """What its weights and KV pool take on the device now."""
        return self._bytes if self.state in ("active", "waking", "loading") else 0

    def bytes_needed(self) -> int:
        """What it takes to bring the model back. Loading needs room for the weights twice, layer by layer: a guess."""
        return self._bytes if self.state == "asleep" else int(self._bytes * 1.2)

    # ------------------------------------------------------------------ reading it (any thread)
    def info(self) -> dict:
        e = self.engine
        in_ram = e.sleep_ram_bytes() if e is not None else 0
        w = self.last_wake
        return {"state": self.state, "deep": self.deep, "sleep_after": self.sleep_after, "last_used": round(self.last_used, 3),
                "device_mb": round(self.device_bytes() / 2**20), "sleep_ram_mb": round(in_ram / 2**20),
                "last_wake_ms": round(w.seconds * 1e3, 1) if w and w.seconds is not None else None}
