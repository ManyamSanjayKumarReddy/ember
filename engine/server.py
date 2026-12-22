"""OpenAI-compatible HTTP server.

    python -m engine serve [--model DIR] [--port 8000]

Then use any OpenAI client with base_url="http://127.0.0.1:8000/v1".
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .engine import TRACE, Chunk, Engine
from .gpu_memory import GPUMemoryFull
from .lifecycle import ModelHost, Refused
from .metrics import render

PROFILE = __import__("os").environ.get("EMBER_PROFILE", "")   # Step 86c, e.g. "6:120"
from .sampler import SamplingParams


# ---------------------------------------------------------------------------
# Scheduler: one worker thread owns the model; requests wait in a queue.
# ---------------------------------------------------------------------------
_DONE = object()


@dataclass
class GenRequest:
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

    def __init__(self, host: ModelHost):
        self.host = host
        self.queue: queue.Queue = queue.Queue()     # GenRequests, and functions to run in between (`do`)
        self.pending: list[tuple[GenRequest, Any]] = []   # this step's chunks
        threading.Thread(target=self._worker, daemon=True, name="engine-worker").start()

    def do(self, fn) -> asyncio.Future:
        """Run fn() on the worker thread between two steps; await the result."""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.queue.put((fn, fut))
        return asyncio.wrap_future(fut)

    def expect(self) -> None:
        """A request has arrived and is still being tokenized: start waking the model now (Step 93; VISION M6)."""
        if self.host.state in ("asleep", "unloaded"):
            self.queue.put((self.host.ensure_active, concurrent.futures.Future()))

    def submit(self, prompt_ids: list[int], params: SamplingParams, t0: float) -> GenRequest:
        req = GenRequest(prompt_ids, params, asyncio.get_running_loop(), t0=t0)
        self.queue.put(req)
        if TRACE:
            print(f"[submit] {time.perf_counter():.4f}", file=sys.stderr, flush=True)
        return req

    def _handle(self, item) -> None:
        """A request, or a function from `do`."""
        if isinstance(item, GenRequest):
            return self._admit(item)
        fn, fut = item
        try:
            fut.set_result(fn())
        except Exception as e:
            fut.set_exception(e)

    def _fail(self, req: GenRequest, e: Exception) -> None:
        self.host.metrics.requests["error"] += 1
        req.emit(e)
        req.emit(_DONE)

    def _first_token(self, req: GenRequest) -> None:
        req.first, m = False, self.host.metrics
        if req.found != "active":
            self.host.settle()
            req.wake_s = self.host.last_wake.seconds
        (m.ttft if req.found == "active" else m.cold_ttft).observe(time.perf_counter() - req.t0)

    def _admit(self, req: GenRequest):
        host, m = self.host, self.host.metrics
        if req.cancelled:
            m.requests["cancelled"] += 1
            return
        try:
            engine = host.ensure_active()
        except Exception as e:                      # no room on the GPU, or the model's files are gone
            return self._fail(req, e)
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
            seq = engine.new_sequence(req.prompt_ids, req.params, on_chunk=on_chunk)
        except ValueError as e:              # e.g. prompt too long
            return self._fail(req, e)
        seq.owner = req
        engine.submit(seq)

    def _worker(self):
        host = self.host
        while True:
            n_new = 0
            if not (host.engine is not None and host.engine.has_work()):
                try:
                    item = self.queue.get(timeout=host.idle_left())     # nothing to do: wait for a request
                except queue.Empty:                                     # none for --sleep-after seconds
                    try:
                        host.sleep("idle")
                    except Exception as e:
                        print(f"[ember] could not put {host.name} to sleep: {e}", file=sys.stderr, flush=True)
                        host.touch()                 # try again in a while
                    continue
                self._handle(item)
                del item
                n_new = 1
            while True:                              # admit everything that has arrived
                try:
                    self._handle(self.queue.get_nowait())
                    n_new += 1
                except queue.Empty:
                    break
            if TRACE and n_new:                      # Step 80a: when requests reach the engine
                print(f"[arrive] {time.perf_counter():.4f} {n_new}", file=sys.stderr, flush=True)
            eng = host.engine
            if eng is None or not eng.has_work():    # only a function ran
                eng = None                           # (a reference here would keep an unloaded model in memory)
                continue
            for seq in eng.running + eng.waiting:    # clients that went away
                if seq.owner is not None and seq.owner.cancelled and not seq.cancelled:
                    seq.cancelled = True
                    host.metrics.requests["cancelled"] += 1
            try:
                if PROFILE:                          # Step 86c
                    self._profile_tick()
                eng.step()
                self._flush()
            except Exception as e:                   # report to every affected client
                self._flush()
                for seq in eng.abort_all():
                    if seq.owner is not None:
                        self._fail(seq.owner, e)
            host.touch()
            eng = None

    def _profile_tick(self):
        """Step 86c: EMBER_PROFILE=<steps>:<skip>: once `skip` steps have run with at least 120 sequences, profile the
        next `steps` steps (CPU + GPU, PyTorch profiler) and write a Chrome trace to EMBER_PROFILE_OUT."""
        n, skip = (int(x) for x in PROFILE.split(":"))
        if len(self.host.engine.running) >= 120:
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

    @property
    def active(self) -> int:
        e = self.host.engine
        return len(e.running) if e is not None else 0

    @property
    def waiting(self) -> int:
        e = self.host.engine
        return self.queue.qsize() + (len(e.waiting) if e is not None else 0)


# ---------------------------------------------------------------------------
# Request bodies (only the fields we use; unknown fields are ignored)
# ---------------------------------------------------------------------------
class _Common(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    ignore_eos: bool = False          # vLLM's extension, for fixed-length benchmark replies
    stream: bool = False
    stream_options: dict | None = None


class ChatBody(_Common):
    messages: list[dict]


class CompletionBody(_Common):
    prompt: str


def _text_content(content: Any) -> str:
    # OpenAI allows content to be a list of parts: [{"type": "text", "text": "..."}]
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


# ---------------------------------------------------------------------------
class SleepAfterBody(BaseModel):
    seconds: float | None = Field(ge=0)          # null: never by itself


def create_app(engine: Engine, defaults: SamplingParams, sleep_after: float | None = None, load=None) -> FastAPI:
    """sleep_after, load: see lifecycle.ModelHost (Step 93)."""
    app = FastAPI(title="ember")
    host = app.state.host = ModelHost(engine, sleep_after, load)
    sched = Scheduler(host)
    name, max_seq, tokenizer = host.name, host.max_seq, host.tokenizer
    del engine                                   # `host` alone holds it, so that it can be unloaded

    def params_from(body: _Common) -> SamplingParams:
        p = SamplingParams(**{**defaults.__dict__, "stop": []})
        p.ignore_eos = body.ignore_eos
        for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed"):
            val = getattr(body, key)
            if val is not None:
                setattr(p, key, val)
        p.max_tokens = body.max_completion_tokens or body.max_tokens or defaults.max_tokens
        if body.stop:
            p.stop = [body.stop] if isinstance(body.stop, str) else list(body.stop)
        return p

    async def run(prompt_ids, params, http_req: HTTPRequest, is_chat: bool, body: _Common,
                  t0: float, cold: bool):
        if len(prompt_ids) >= max_seq:
            raise HTTPException(400, f"Prompt is {len(prompt_ids)} tokens; limit {max_seq - 1}")
        req = sched.submit(prompt_ids, params, t0)
        rid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        kind = "chat.completion" if is_chat else "text_completion"

        async def chunks():
            try:
                while True:
                    item = await req.out.get()
                    if item is _DONE:
                        return
                    if isinstance(item, Exception):
                        raise item
                    yield item
            finally:
                req.cancelled = True   # client went away or we finished: stop the worker

        def headers() -> dict:
            """Step 93: what a request that had to wait for the model found."""
            if req.found == "active":
                return {}
            return {"X-Ember-Found": req.found} | (
                {"X-Ember-Wake-Ms": f"{req.wake_s * 1e3:.1f}"} if req.wake_s is not None else {})

        def usage(stats):
            return {"prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                    # Same field OpenAI uses for its own prompt caching.
                    "prompt_tokens_details": {"cached_tokens": stats.cached_tokens}}

        if not body.stream:
            parts, last = [], None
            try:
                async for c in chunks():
                    parts.append(c.text)
                    last = c
            except GPUMemoryFull as e:
                raise HTTPException(503, f"No room on the GPU to wake {name}: {e}")
            text = "".join(parts)
            choice = ({"index": 0, "message": {"role": "assistant", "content": text},
                       "finish_reason": last.finish_reason} if is_chat else
                      {"index": 0, "text": text, "finish_reason": last.finish_reason})
            return JSONResponse({"id": rid, "object": kind, "created": created,
                                 "model": name, "choices": [choice],
                                 "usage": usage(last.stats)}, headers=headers())

        include_usage = bool((body.stream_options or {}).get("include_usage"))

        def sse(choice: dict | None, extra: dict | None = None) -> str:
            obj = {"id": rid, "object": kind + ("" if not is_chat else ".chunk"),
                   "created": created, "model": name,
                   "choices": [choice] if choice else []}
            obj.update(extra or {})
            return f"data: {json.dumps(obj)}\n\n"

        def choice_for(c: Chunk, first: bool = False) -> dict:
            if is_chat:
                delta = {"content": c.text}
                if first:
                    delta["role"] = "assistant"
                return {"index": 0, "delta": delta, "finish_reason": c.finish_reason}
            return {"index": 0, "text": c.text, "finish_reason": c.finish_reason}

        source = chunks()
        if cold:            # the headers tell about the wake, so they wait for the first token; errors get a status
            try:
                head = await anext(source)
            except GPUMemoryFull as e:
                raise HTTPException(503, f"No room on the GPU to wake {name}: {e}")
            except asyncio.CancelledError:
                req.cancelled = True
                raise
            rest = source

            async def with_head():
                yield head
                async for c in rest:
                    yield c
            source = with_head()

        async def event_stream():
            first = True
            try:
                async for c in source:
                    if c.text or c.finish_reason or first:
                        yield sse(choice_for(c, first))
                        first = False
                    if c.finish_reason and include_usage:
                        yield sse(None, {"usage": usage(c.stats)})
            except Exception as e:
                yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
            finally:
                # Runs on normal end *and* when the client disconnects
                # (Starlette cancels this generator), so the worker stops.
                req.cancelled = True
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers())

    @app.get("/health")
    async def health():
        engine = host.engine
        out = {"status": "ok", "model": name, "state": host.state, "running": sched.active, "waiting": sched.waiting}
        if engine is None:
            return out
        pc, pool = engine.prefix_cache, engine.model.kv_pool()
        return {**out,
                "prefix_cache": {"cached_blocks": pc.n_cached(), "idle_mb": round(pc.nbytes() / 2**20, 1),
                                 "hits": pc.hits, "lookups": pc.lookups},
                # paged KV cache (Step 53): `used` = blocks held by running requests; cached blocks nobody
                # uses are counted as available (the pool takes them back) and shown as prefix_cache.idle_mb
                "kv_pool": {"blocks": pool.n_blocks, "used": pool.n_blocks - pool.n_free,
                            "mb_used": round((pool.n_blocks - pool.n_free) * pool.block_bytes() / 2**20, 1),
                            "mb_total": round(pool.n_blocks * pool.block_bytes() / 2**20, 1)}}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "local",
                                            "context_length": max_seq, **host.info()}]}

    # Step 93: sleep, wake and unload by hand (VISION F13)
    async def control(model_id: str, fn) -> dict:
        if model_id != name:
            raise HTTPException(404, f"No model {model_id!r} here; this server has {name!r}")
        t0 = time.perf_counter()
        try:
            await sched.do(fn)
        except Refused as e:
            raise HTTPException(409, str(e))
        except GPUMemoryFull as e:
            raise HTTPException(503, f"No room on the GPU to wake {name}: {e}")
        return {"id": name, **host.info(), "ms": round((time.perf_counter() - t0) * 1e3, 1)}

    @app.post("/v1/models/{model_id:path}/sleep")
    async def sleep(model_id: str):
        return await control(model_id, host.sleep)

    @app.post("/v1/models/{model_id:path}/wake")
    async def wake(model_id: str):
        return await control(model_id, lambda: (host.ensure_active(), host.settle(wait=True)) and None)

    @app.post("/v1/models/{model_id:path}/unload")
    async def unload(model_id: str):
        return await control(model_id, host.unload)

    @app.post("/v1/models/{model_id:path}/sleep_after")
    async def set_sleep_after(model_id: str, body: SleepAfterBody):
        def change():
            if body.seconds is not None and not host.can_sleep:
                raise Refused(f"{name} cannot sleep: the server runs with sleep off, or on a CPU")
            host.sleep_after = body.seconds
        return await control(model_id, change)

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        m, info, engine = host.metrics, host.info(), host.engine
        rows = [
            ("requests_total", "counter", "Finished requests, by how they ended",
             {("reason", k): v for k, v in m.requests.items()}),
            ("requests_running", "gauge", "Requests being computed", sched.active),
            ("requests_waiting", "gauge", "Requests in the queue", sched.waiting),
            ("prompt_tokens_total", "counter", "Prompt tokens of finished requests", m.prompt_tokens),
            ("cached_prompt_tokens_total", "counter", "Prompt tokens not read again (prefix cache)", m.cached_tokens),
            ("generated_tokens_total", "counter", "Tokens generated", m.generated_tokens),
            ("time_to_first_token_seconds", "histogram", "Request arrived to first token, model awake", m.ttft),
            ("cold_time_to_first_token_seconds", "histogram", "The same, when the model was asleep or unloaded",
             m.cold_ttft),
            ("wake_seconds", "histogram", "Asleep to weights on the GPU", m.wake),
            ("load_seconds", "histogram", "Unloaded to ready", m.load),
            ("sleeps_total", "counter", "Times the model went to sleep, by cause",
             {("cause", k): v for k, v in m.sleeps.items()}),
            ("model_state", "gauge", "1 for the state the model is in",
             {("state", s): int(s == info["state"]) for s in ("active", "waking", "asleep", "loading", "unloaded")}),
            ("model_last_used_timestamp_seconds", "gauge", "When the model last worked", info["last_used"]),
            ("model_device_bytes", "gauge", "Weights and KV pool on the device", info["device_mb"] * 2**20),
            ("model_pinned_ram_bytes", "gauge", "RAM held for sleeping", info["pinned_ram_mb"] * 2**20)]
        if engine is not None:
            pool, store = engine.model.kv_pool(), engine.prefix_cache.store
            rows += [("kv_blocks", "gauge", "Blocks in the KV pool", pool.n_blocks),
                     ("kv_blocks_used", "gauge", "Blocks held by running requests", pool.n_blocks - pool.n_free),
                     ("kv_blocks_cached", "gauge", "Blocks of cached conversations on the device",
                      engine.prefix_cache.n_cached())]
            if store is not None:
                rows += [("kv_ram_blocks_cached", "gauge", "Blocks of cached conversations in RAM", store.n_cached()),
                         ("kv_blocks_saved_total", "counter", "Blocks copied to RAM", store.saved),
                         ("kv_blocks_restored_total", "counter", "Blocks copied back", store.restored)]
        if torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            rows.append(("gpu_memory_used_bytes", "gauge", "GPU memory in use by all processes", total - free))
        return PlainTextResponse(render(rows, name), media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatBody, http_req: HTTPRequest):
        t0, cold = time.perf_counter(), host.state != "active"
        sched.expect()
        messages = [{**m, "content": _text_content(m.get("content"))} for m in body.messages]
        try:
            ids = await asyncio.to_thread(tokenizer.encode_chat, messages)     # Step 88: off the event loop
        except Exception as e:
            raise HTTPException(400, f"Could not format messages: {e}")
        return await run(ids, params_from(body), http_req, True, body, t0, cold)

    @app.post("/v1/completions")
    async def completions(body: CompletionBody, http_req: HTTPRequest):
        t0, cold = time.perf_counter(), host.state != "active"
        sched.expect()
        ids = await asyncio.to_thread(tokenizer.encode, body.prompt)        # Step 88: off the event loop
        return await run(ids, params_from(body), http_req, False, body, t0, cold)

    return app
