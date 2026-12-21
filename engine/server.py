"""OpenAI-compatible HTTP server.

    python -m engine serve [--model DIR] [--port 8000]

Then use any OpenAI client with base_url="http://127.0.0.1:8000/v1".
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from .engine import TRACE, Chunk, Engine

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

    def __init__(self, engine: Engine):
        self.engine = engine
        self.queue: queue.Queue[GenRequest] = queue.Queue()
        self.pending: list[tuple[GenRequest, Any]] = []   # this step's chunks
        threading.Thread(target=self._worker, daemon=True, name="engine-worker").start()

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> GenRequest:
        req = GenRequest(prompt_ids, params, asyncio.get_running_loop())
        self.queue.put(req)
        if TRACE:
            print(f"[submit] {time.perf_counter():.4f}", file=sys.stderr, flush=True)
        return req

    def _admit(self, req: GenRequest):
        if req.cancelled:
            return
        def on_chunk(chunk: Chunk, req=req):
            # Kept until the step ends, then handed to the event loop in one call (Step 73): a hand-off per token
            # woke the HTTP thread in the middle of the step, and the step shared the GIL with it.
            self.pending.append((req, chunk))
            if chunk.finish_reason:
                self.pending.append((req, _DONE))
        try:
            seq = self.engine.new_sequence(req.prompt_ids, req.params, on_chunk=on_chunk)
        except ValueError as e:              # e.g. prompt too long
            req.emit(e)
            req.emit(_DONE)
            return
        seq.owner = req
        self.engine.submit(seq)

    def _worker(self):
        eng = self.engine
        while True:
            n_new = 0
            if not eng.has_work():
                self._admit(self.queue.get())        # idle: sleep until a request comes
                n_new = 1
            while True:                              # admit everything that has arrived
                try:
                    self._admit(self.queue.get_nowait())
                    n_new += 1
                except queue.Empty:
                    break
            if TRACE and n_new:                      # Step 80a: when requests reach the engine
                print(f"[arrive] {time.perf_counter():.4f} {n_new}", file=sys.stderr, flush=True)
            for seq in eng.running + eng.waiting:    # clients that went away
                if seq.owner is not None and seq.owner.cancelled:
                    seq.cancelled = True
            try:
                if PROFILE:                          # Step 86c
                    self._profile_tick()
                eng.step()
                self._flush()
            except Exception as e:                   # report to every affected client
                self._flush()
                for seq in eng.abort_all():
                    if seq.owner is not None:
                        seq.owner.emit(e)
                        seq.owner.emit(_DONE)

    def _profile_tick(self):
        """Step 86c: EMBER_PROFILE=<steps>:<skip>: once `skip` steps have run with at least 120 sequences, profile the
        next `steps` steps (CPU + GPU, PyTorch profiler) and write a Chrome trace to EMBER_PROFILE_OUT."""
        n, skip = (int(x) for x in PROFILE.split(":"))
        if len(self.engine.running) >= 120:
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
        return len(self.engine.running)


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
def create_app(engine: Engine, defaults: SamplingParams) -> FastAPI:
    app = FastAPI(title="ember")
    sched = Scheduler(engine)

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

    async def run(prompt_ids, params, http_req: HTTPRequest, is_chat: bool, body: _Common):
        if len(prompt_ids) >= engine.max_seq:
            raise HTTPException(400, f"Prompt is {len(prompt_ids)} tokens; limit {engine.max_seq - 1}")
        req = sched.submit(prompt_ids, params)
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

        def usage(stats):
            return {"prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                    # Same field OpenAI uses for its own prompt caching.
                    "prompt_tokens_details": {"cached_tokens": stats.cached_tokens}}

        if not body.stream:
            parts, last = [], None
            async for c in chunks():
                parts.append(c.text)
                last = c
            text = "".join(parts)
            choice = ({"index": 0, "message": {"role": "assistant", "content": text},
                       "finish_reason": last.finish_reason} if is_chat else
                      {"index": 0, "text": text, "finish_reason": last.finish_reason})
            return JSONResponse({"id": rid, "object": kind, "created": created,
                                 "model": engine.name, "choices": [choice],
                                 "usage": usage(last.stats)})

        include_usage = bool((body.stream_options or {}).get("include_usage"))

        def sse(choice: dict | None, extra: dict | None = None) -> str:
            obj = {"id": rid, "object": kind + ("" if not is_chat else ".chunk"),
                   "created": created, "model": engine.name,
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

        async def event_stream():
            first = True
            try:
                async for c in chunks():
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

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/health")
    async def health():
        pc, pool = engine.prefix_cache, engine.model.kv_pool()
        return {"status": "ok", "model": engine.name, "running": sched.active,
                "waiting": len(engine.waiting) + sched.queue.qsize(),
                "prefix_cache": {"cached_blocks": pc.n_cached(), "idle_mb": round(pc.nbytes() / 2**20, 1),
                                 "hits": pc.hits, "lookups": pc.lookups},
                # paged KV cache (Step 53): `used` = blocks held by running requests; cached blocks nobody
                # uses are counted as available (the pool takes them back) and shown as prefix_cache.idle_mb
                "kv_pool": {"blocks": pool.n_blocks, "used": pool.n_blocks - pool.n_free,
                            "mb_used": round((pool.n_blocks - pool.n_free) * pool.block_bytes() / 2**20, 1),
                            "mb_total": round(pool.n_blocks * pool.block_bytes() / 2**20, 1)}}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": engine.name, "object": "model",
                                            "owned_by": "local", "context_length": engine.max_seq}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatBody, http_req: HTTPRequest):
        messages = [{**m, "content": _text_content(m.get("content"))} for m in body.messages]
        try:
            ids = await asyncio.to_thread(engine.tokenizer.encode_chat, messages)     # Step 88: off the event loop
        except Exception as e:
            raise HTTPException(400, f"Could not format messages: {e}")
        return await run(ids, params_from(body), http_req, True, body)

    @app.post("/v1/completions")
    async def completions(body: CompletionBody, http_req: HTTPRequest):
        ids = await asyncio.to_thread(engine.tokenizer.encode, body.prompt)        # Step 88: off the event loop
        return await run(ids, params_from(body), http_req, False, body)

    return app
