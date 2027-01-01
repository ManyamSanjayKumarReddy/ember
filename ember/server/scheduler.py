"""One worker thread owns the models; requests from HTTP wait in its queue."""

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..engine.batch import Chunk
from ..engine.engine import TRACE, Engine
from ..engine.sampler import SamplingParams
from ..hosting.lifecycle import ModelHost
from ..hosting.pool import ModelPool
from .ahead import KEEP, Ahead

PROFILE = __import__("os").environ.get("EMBER_PROFILE", "")   # Step 86c, e.g. "6:120"


_DONE = object()


@dataclass
class GenRequest:
    host: ModelHost
    prompt_ids: list[int]
    params: SamplingParams
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue = field(default_factory=asyncio.Queue)
    cancelled: bool = False
    t0: float = field(default_factory=time.perf_counter)    # when the HTTP request arrived
    found: str = "active"               # Step 93: the state it found the model in
    wake_s: float | None = None         # and how long the wake (or load) took
    first: bool = True                  # no token yet
    counted: int = 0                    # tokens counted in the metrics so far
    seq: Any = None                     # the engine's Sequence

    def emit(self, item: Any):
        # Called from the worker thread; hand the item to the event loop safely.
        self.loop.call_soon_threadsafe(self.out.put_nowait, item)


def _deliver(items: list[tuple[GenRequest, Any]]):
    for req, item in items:
        req.out.put_nowait(item)


class Scheduler:
    """Continuous batching loop (BUILD_LOG Stage 5).

    The worker thread owns the engine. Each iteration it admits newly arrived
    requests, marks ones whose client disconnected, and runs one engine step,
    which advances *every* active request by one forward pass. Requests join
    and leave between steps, so a new request never waits for others to finish.
    """

    def __init__(self, pool: ModelPool):
        self.pool = pool                            # Step 94: one or more models
        self.queue: queue.Queue = queue.Queue()     # GenRequests, and functions to run in between (`do`)
        self.pending: list[tuple[GenRequest, Any]] = []   # this step's chunks
        self.ahead: deque[Ahead] = deque(maxlen=KEEP)     # Step 137: what to read when there is nothing to do, the newest last
        self.reading: Ahead | None = None                 # the one that is being read
        threading.Thread(target=self._worker, daemon=True, name="ember-worker").start()

    def do(self, fn) -> asyncio.Future:
        """Run fn() on the worker thread between two steps; await the result."""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.queue.put((fn, fut))
        return asyncio.wrap_future(fut)

    def expect(self, host: ModelHost) -> None:
        """A request has arrived and is still being tokenized: start waking its model now (Step 93; VISION M6)."""
        if host.state in ("asleep", "unloaded"):
            def announce(now=time.perf_counter()):
                if host.state != "active":
                    host.expected = now
            self.queue.put((announce, concurrent.futures.Future()))

    def submit(self, host: ModelHost, prompt_ids: list[int], params: SamplingParams, t0: float) -> GenRequest:
        req = GenRequest(host, prompt_ids, params, asyncio.get_running_loop(), t0=t0)
        self.queue.put(req)
        if TRACE:
            print(f"[submit] {time.perf_counter():.4f}", file=sys.stderr, flush=True)
        return req

    def read_ahead(self, job: Ahead) -> None:
        self.queue.put(job)

    def _handle(self, item) -> None:
        """A request, a function from `do`, or something to read ahead."""
        if isinstance(item, Ahead):
            self.ahead.append(item)
            return
        self._stop_ahead()
        if isinstance(item, GenRequest):
            item.host.touch()
            if item.host.state == "active":
                self._admit(item)
            else:
                item.host.pending.append(item)      # until the pool has its model on the GPU
            return
        fn, fut = item
        try:
            fut.set_result(fn())
        except Exception as e:
            fut.set_exception(e)

    def _fail(self, req: GenRequest, e: Exception) -> None:
        req.host.metrics.requests["error"] += 1
        req.emit(e)
        req.emit(_DONE)

    def _fail_all(self, host: ModelHost, e: Exception) -> None:
        reqs, host.pending = host.pending, []
        if host.engine is not None:
            reqs += [seq.owner for seq in host.engine.abort_all() if seq.owner is not None]
        host.expected = host.paused_at = None
        for req in reqs:
            self._fail(req, e)

    def _first_token(self, req: GenRequest) -> None:
        req.first, m = False, req.host.metrics
        if req.found != "active":
            req.host.settle()
            req.wake_s = req.host.last_wake.seconds
        (m.ttft if req.found == "active" else m.cold_ttft).observe(time.perf_counter() - req.t0)

    def _admit(self, req: GenRequest):
        """To its engine; the model is active."""
        host, m = req.host, req.host.metrics
        if req.cancelled:
            m.requests["cancelled"] += 1
            return
        if host.last_wake is not None and req.t0 < host.last_wake.ready:
            req.found = host.last_wake.found

        def on_chunk(chunk: Chunk, req=req):
            if req.first:
                self._first_token(req)
            if chunk.finish_reason:
                m.requests[chunk.finish_reason] += 1
                m.prompt_tokens += chunk.stats.prompt_tokens
                m.cached_tokens += chunk.stats.cached_tokens
                m.generated_tokens += chunk.stats.completion_tokens - req.counted
            else:
                req.counted += 1
                m.generated_tokens += 1
            # Kept until the step ends, then handed to the event loop in one call (Step 73): a hand-off per token
            # woke the HTTP thread in the middle of the step, and the step shared the GIL with it.
            self.pending.append((req, chunk))
            if chunk.finish_reason:
                self.pending.append((req, _DONE))
        try:
            seq = host.engine.new_sequence(req.prompt_ids, req.params, on_chunk=on_chunk)
            seq.owner, req.seq = req, seq
            host.engine.submit(seq)
        except ValueError as e:              # the prompt is too long, or it needs more memory than all conversations have
            return self._fail(req, e)

    def _start_ahead(self) -> bool:
        """Nobody wants anything: read how a conversation will go on (Step 137)."""
        while self.ahead:
            job = self.ahead.pop()
            try:
                if not job.worth():
                    continue
                engine = job.host.engine
                job.seq = engine.new_sequence(job.prompt, SamplingParams(temperature=0, max_tokens=1, ignore_eos=True))
                job.seq.background = True
                engine.submit(job.seq)
            except Exception as e:                  # the template refuses it, or it is longer than a conversation can be: then not
                job.seq = None
                if TRACE:
                    print(f"[ahead] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            self.reading = job
            return True
        return False

    def _stop_ahead(self) -> None:
        """Somebody wants something: what is being read ahead goes, and comes back when there is time."""
        job, self.reading = self.reading, None
        if job is not None:
            job.seq.cancelled = True
            job.host.engine.clean_up()
            job.stopped()
            self.ahead.append(job)

    def _idle_sleep(self) -> None:
        """Models without requests for --sleep-after seconds leave the GPU."""
        for host in self.pool.hosts.values():
            if host.idle_left() == 0:
                try:
                    host.sleep("idle")
                except Exception as e:
                    print(f"[ember] could not put {host.name} to sleep: {e}", file=sys.stderr, flush=True)
                    host.touch()                     # try again in a while

    def _check_ram(self) -> None:
        try:
            self.pool.check_ram()
        except Exception as e:
            print(f"[ember] making room in RAM failed: {e}", file=sys.stderr, flush=True)

    def _drop_cancelled(self) -> None:
        """Clients that went away."""
        for host in self.pool.hosts.values():
            eng = host.engine
            if eng is not None and eng.has_work():
                for seq in eng.running + eng.waiting:
                    if seq.owner is not None and seq.owner.cancelled and not seq.cancelled:
                        seq.cancelled = True
                        host.metrics.requests["cancelled"] += 1
                if host.state != "active":           # a paused model: nobody steps it, so clean up here
                    eng.waiting = [seq for seq in eng.waiting if not seq.cancelled]
                    if not eng.waiting:
                        host.paused_at = None
            if host.pending:
                gone = [r for r in host.pending if r.cancelled]
                host.metrics.requests["cancelled"] += len(gone)
                host.pending = [r for r in host.pending if not r.cancelled]

    def _worker(self):
        pool = self.pool
        while True:
            n_new = 0
            if pool.next_to_step() is None and not pool.waiting() and not (self.queue.empty() and self._start_ahead()):     # nothing to do: wait for a request
                left = [t for t in [h.idle_left() for h in pool.hosts.values()] + [pool.check_in()] if t is not None]
                try:
                    item = self.queue.get(timeout=min(left, default=None))
                except queue.Empty:
                    self._idle_sleep()
                    self._check_ram()
                    continue
                self._handle(item)
                del item
                n_new = 1
            while True:                              # take everything that has arrived
                try:
                    self._handle(self.queue.get_nowait())
                    n_new += 1
                except queue.Empty:
                    break
            if TRACE and n_new:                      # Step 80a: when requests reach the engine
                print(f"[arrive] {time.perf_counter():.4f} {n_new}", file=sys.stderr, flush=True)
            self._drop_cancelled()
            self._idle_sleep()
            self._check_ram()
            for i, host in enumerate(pool.waiting()):       # the longest waiting may make others leave
                try:
                    if pool.activate(host, evict=i == 0):
                        reqs, host.pending = host.pending, []
                        for req in reqs:
                            self._admit(req)
                except Exception as e:               # no room on the GPU, or the model's files are gone
                    self._fail_all(host, e)
            self._flush()                            # what a paused model's last step brought
            host = pool.next_to_step()
            if host is None:
                continue
            t0 = time.perf_counter()
            try:
                if PROFILE:                          # Step 86c
                    self._profile_tick(host.engine)
                host.engine.step()
                self._flush()
                if self.reading is not None and self.reading.seq.done:
                    job, self.reading = self.reading, None
                    job.stopped()
            except Exception as e:                   # report to every affected client
                self.reading = None
                self._flush()
                self._fail_all(host, e)
            host.gpu_time += time.perf_counter() - t0
            host.touch()

    def _profile_tick(self, engine: Engine):
        """Step 86c: EMBER_PROFILE=<steps>:<skip>: once `skip` steps have run with at least 120 sequences, profile the
        next `steps` steps (CPU + GPU, PyTorch profiler) and write a Chrome trace to EMBER_PROFILE_OUT."""
        n, skip = (int(x) for x in PROFILE.split(":"))
        if len(engine.running) >= 120:
            self._full_steps = getattr(self, "_full_steps", 0) + 1
        k = getattr(self, "_full_steps", 0) - skip
        if k == 1:
            from torch.profiler import ProfilerActivity, profile
            self._prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            self._prof.__enter__()
        elif k == n + 1 and getattr(self, "_prof", None) is not None:
            import os as _os
            self._prof.__exit__(None, None, None)
            self._prof.export_chrome_trace(_os.environ.get("EMBER_PROFILE_OUT", "/tmp/ember_profile.json"))
            print("[ember profile] written", file=sys.stderr, flush=True)
            self._prof = None

    def _flush(self):
        if self.pending:
            items, self.pending = self.pending, []
            items[0][0].loop.call_soon_threadsafe(_deliver, items)
