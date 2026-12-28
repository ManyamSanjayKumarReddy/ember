"""OpenAI-compatible HTTP server.

    python -m ember serve [--model DIR] [--port 8000]

Then use any OpenAI client with base_url="http://127.0.0.1:8000/v1".
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import json
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .access import Gate, error_body, from_another_site
from .engine import TRACE, Chunk, Engine
from .gpu_memory import GPUMemoryFull
from .lifecycle import ModelHost, Refused
from .pool import ModelPool
from .metrics import render

PROFILE = __import__("os").environ.get("EMBER_PROFILE", "")   # Step 86c, e.g. "6:120"
from .sampler import SamplingParams


# ---------------------------------------------------------------------------
# Scheduler: one worker thread owns the model; requests wait in a queue.
# ---------------------------------------------------------------------------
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

    def _handle(self, item) -> None:
        """A request, or a function from `do`."""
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
        except ValueError as e:              # e.g. prompt too long
            return self._fail(req, e)
        seq.owner, req.seq = req, seq
        host.engine.submit(seq)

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
            if pool.next_to_step() is None and not pool.waiting():      # nothing to do: wait for a request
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
            except Exception as e:                   # report to every affected client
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
    tools: list[dict] | None = None
    tool_choice: Any = None                     # "auto" or "none"
    # Step 119b: known, but not there yet; see `refuse_missing`
    functions: list | None = None
    response_format: dict | None = None
    n: int | None = None
    logprobs: bool | int | None = None


class ChatBody(_Common):
    messages: list[dict]
    chat_template_kwargs: dict | None = None    # vLLM's name: other variables of the model's template, e.g. {"enable_thinking": false}
    continue_final_message: bool = False        # vLLM's name: go on writing the last message, a reply that was cut


class CompletionBody(_Common):
    prompt: str


class BadRequest(HTTPException):
    """An error with OpenAI's code for it, which some clients act on."""
    def __init__(self, message: str, code: str):
        super().__init__(400, message)
        self.code = code


def refuse_missing(body: _Common, tool_form: str | None = None) -> None:
    """Step 119b: what Ember cannot do gets an error. Without it an agent would only see a model that never calls its tools.
    tool_form: how the model writes tool calls (tools.tool_form), if Ember can read them."""
    messages = getattr(body, "messages", [])
    no_calls = "" if tool_form else " with this model (it can with Qwen2.5, Qwen3 and gpt-oss)"
    parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
    missing = [
        ("tools (tool calling)" + no_calls, body.tools and body.tool_choice != "none" and not tool_form),
        ("messages with tool calls or their results" + no_calls, not tool_form and any(m.get("tool_calls") or m.get("role") == "tool" for m in messages)),
        ("tool_choice other than \"auto\" and \"none\"", body.tools and body.tool_choice not in (None, "auto", "none")),
        ("functions (the old form of tools)", bool(body.functions) or any(m.get("function_call") for m in messages)),
        ("response_format (structured output)", (body.response_format or {}).get("type", "text") != "text"),
        ("n above 1", (body.n or 1) > 1),
        ("logprobs", body.logprobs not in (None, False)),
        ("content other than text (pictures, sound, files)", any(not isinstance(p, dict) or p.get("type", "text") != "text" for p in parts)),
    ]
    names = [name for name, asked in missing if asked]
    if names:
        raise BadRequest(f"Ember does not support this yet: {', '.join(names)}. The request was not run, because the answer would ignore it.",
                      "unsupported_parameter")


def tool_names(tools: list[dict] | None) -> tuple[str, ...]:
    names = []
    for i, t in enumerate(tools or []):
        f = t.get("function")
        if t.get("type", "function") != "function" or not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise HTTPException(400, f'tools[{i}] is not {{"type": "function", "function": {{"name": ..., "parameters": ...}}}}')
        names.append(f["name"])
    return tuple(names)


def _text_content(content: Any) -> str:
    # OpenAI allows content to be a list of parts: [{"type": "text", "text": "..."}]
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def chat_page() -> tuple[str, dict]:
    """Step 117: chat.html and its headers. The browser runs only the script in the file (by its hash) and talks only to this server, even
    if a model's text found a way into the page as HTML."""
    page = Path(__file__).with_name("chat.html").read_text(encoding="utf-8")
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    sha = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return page, {"Content-Security-Policy": f"default-src 'none'; script-src 'sha256-{sha}'; style-src 'unsafe-inline'; connect-src 'self'; "
                                             "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                  "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"}


# ---------------------------------------------------------------------------
class SleepAfterBody(BaseModel):
    seconds: float | None = Field(ge=0)          # null: never by itself


def create_app(models: Engine | list[ModelHost], defaults: SamplingParams | None = None,
               sleep_after: float | None = None, load=None, limit_bytes: int | None = None, turn: float = 2.0,
               ram_reserve: int | None = None, keys: list | None = None) -> FastAPI:
    """models: one engine (defaults, sleep_after, load: see lifecycle.ModelHost), or several models' hosts (Step 94;
    limit_bytes, turn, ram_reserve: see pool.ModelPool). The app takes the engines over: nobody else may hold one, or `unload` would
    not free it. keys: who is let in (access.load_keys, Step 115); none: everybody."""
    app = FastAPI(title="ember", docs_url=None, redoc_url=None, openapi_url=None)
    if keys:
        app.add_middleware(Gate, keys=keys)

    @app.exception_handler(StarletteHTTPException)          # FastAPI's is a subclass; an unknown path raises this one
    async def http_error(request, e: StarletteHTTPException):
        return JSONResponse(error_body(e.status_code, str(e.detail), getattr(e, "code", None)), e.status_code, headers=e.headers)

    @app.exception_handler(RequestValidationError)
    async def bad_body(request, e: RequestValidationError):
        first = e.errors()[0]
        where = ".".join(str(x) for x in first["loc"] if x != "body")
        return JSONResponse(error_body(422, f"{where}: {first['msg']}" if where else first["msg"]), 422)

    hosts = models if isinstance(models, list) else [ModelHost(models, sleep_after, load, defaults)]
    del models
    pool = app.state.pool = ModelPool(hosts, limit_bytes, turn, ram_reserve)
    app.state.host = hosts[0]
    sched = Scheduler(pool)

    def find(model: str | None) -> ModelHost:
        """The model a request names. With one model any name will do, as before."""
        if model is None or len(hosts) == 1:
            return hosts[0]
        if model not in pool.hosts:
            raise HTTPException(404, f"No model {model!r} here; there are: {', '.join(pool.hosts)}")
        return pool.hosts[model]

    def params_from(body: _Common, host: ModelHost, tools: tuple[str, ...] = ()) -> SamplingParams:
        defaults = host.defaults
        p = SamplingParams(**{**defaults.__dict__, "stop": []})
        p.ignore_eos = body.ignore_eos
        for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed"):
            val = getattr(body, key)
            if val is not None:
                setattr(p, key, val)
        p.tools = tools
        # An agent's reply may be a whole file, and a call that was cut is worth nothing: no limit unless it names one
        p.max_tokens = body.max_completion_tokens or body.max_tokens or (-1 if tools else defaults.max_tokens)
        if p.max_tokens < -1:
            raise HTTPException(400, f"max_tokens is {p.max_tokens}; a number from 1, or -1: until the model ends or the conversation is full")
        if body.stop:
            p.stop = [body.stop] if isinstance(body.stop, str) else list(body.stop)
        return p

    async def run(host: ModelHost, prompt_ids, http_req: HTTPRequest, is_chat: bool, body: _Common, t0: float,
                  cold: bool, tools: tuple[str, ...] = ()):
        name = host.name
        if len(prompt_ids) >= host.max_seq:
            raise BadRequest(f"The prompt has {len(prompt_ids)} tokens, but a conversation can have {host.max_seq} here, prompt and reply together. "
                             f"Start the server with a larger --max-seq (and --kv-cache-mb, the memory for it), or send less.",
                             "context_length_exceeded")
        req = sched.submit(host, prompt_ids, params_from(body, host, tools), t0)
        rid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:24]
        me, before = host.reports.arrived(http_req.scope.get("ember_key", ""), prompt_ids)
        created = int(time.time())
        kind = "chat.completion" if is_chat else "text_completion"

        reported: dict = {}

        async def report(c: Chunk) -> None:
            """Step 120b: where the time went."""
            engine, total = host.engine, time.perf_counter() - t0
            args = (rid, me, before, req.seq.history, c.stats, total, req.wake_s, req.found, engine is None or engine.prefix_cache.enabled, c.problem)
            # comparing long prompts takes milliseconds: not on the event loop
            reported.update(await asyncio.to_thread(host.reports.finished, *args) if before and len(prompt_ids) > 2000 else host.reports.finished(*args))
            line = host.reports.slow(reported)
            if line:
                print(f"[ember] {name}, {line}", file=sys.stderr, flush=True)

        async def chunks():
            try:
                while True:
                    item = await req.out.get()
                    if item is _DONE:
                        return
                    if isinstance(item, Exception):
                        raise item
                    if item.finish_reason:
                        await report(item)
                    yield item
            finally:
                me.done = True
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
                    "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
                    "ember": {k: v for k, v in reported.items() if k not in ("id", "time")}}

        n_calls = 0

        def calls_of(c: Chunk) -> dict:
            """The chunk's tool calls in OpenAI's form. Each is complete: nobody can use half a call."""
            nonlocal n_calls
            out = [{"index": n_calls + i, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments}} for i, call in enumerate(c.calls)]
            n_calls += len(out)
            return {"tool_calls": out} if out else {}

        def ending(c: Chunk) -> dict:
            """Why the reply ended, and what was wrong with a tool call. `content` then has what the model wrote."""
            if c.problem:
                print(f"[ember] {name}: {c.problem}", file=sys.stderr, flush=True)
            return {"finish_reason": "tool_calls" if n_calls and c.finish_reason == "stop" else c.finish_reason} | (
                {"tool_call_error": c.problem} if c.problem else {})

        if not body.stream:
            parts, thinking, calls, last = [], [], [], None
            try:
                async for c in chunks():
                    parts.append(c.text)
                    thinking.append(c.thinking)
                    calls += calls_of(c).get("tool_calls", [])
                    last = c
            except GPUMemoryFull as e:
                raise HTTPException(503, f"No room to wake {name}: {e}")
            text = "".join(parts)
            thought = {"reasoning_content": "".join(thinking)} if any(thinking) else {}     # gpt-oss (Step 104)
            if calls:
                thought["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in calls]
            choice = ({"index": 0, "message": {"role": "assistant", "content": text or None if calls else text} | thought} | ending(last) if is_chat else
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
                if c.thinking:
                    delta["reasoning_content"] = c.thinking
                if first:
                    delta["role"] = "assistant"
                delta |= calls_of(c)
                return {"index": 0, "delta": delta} | ending(c)
            return {"index": 0, "text": c.text, "finish_reason": c.finish_reason}

        source = chunks()
        if cold:            # the headers tell about the wake, so they wait for the first token; errors get a status
            try:
                head = await anext(source)
            except GPUMemoryFull as e:
                raise HTTPException(503, f"No room to wake {name}: {e}")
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
                    if c.text or c.thinking or c.calls or c.finish_reason or first:
                        yield sse(choice_for(c, first))
                        first = False
                    if c.finish_reason and include_usage:
                        yield sse(None, {"usage": usage(c.stats)})
            except Exception as e:
                yield f"data: {json.dumps(error_body(500, str(e)))}\n\n"
            finally:
                # Runs on normal end *and* when the client disconnects
                # (Starlette cancels this generator), so the worker stops.
                req.cancelled = True
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers())

    def health_of(host: ModelHost) -> dict:
        engine = host.engine
        out = {"state": host.state, "running": len(engine.running) if engine else 0,
               "waiting": len(host.pending) + (len(engine.waiting) if engine else 0)}
        if engine is None:
            return out
        pc, kv = engine.prefix_cache, engine.model.kv_pool()
        return {**out,
                "prefix_cache": {"cached_blocks": pc.n_cached(), "idle_mb": round(pc.nbytes() / 2**20, 1),
                                 "hits": pc.hits, "lookups": pc.lookups},
                # paged KV cache (Step 53): `used` = blocks held by running requests; cached blocks nobody
                # uses are counted as available (the pool takes them back) and shown as prefix_cache.idle_mb
                "kv_pool": {"blocks": kv.n_blocks, "used": kv.n_blocks - kv.n_free,
                            "mb_used": round((kv.n_blocks - kv.n_free) * kv.block_bytes() / 2**20, 1),
                            "mb_total": round(kv.n_blocks * kv.block_bytes() / 2**20, 1)}}

    page, page_headers = chat_page()

    @app.get("/", response_class=HTMLResponse)
    async def chat():
        return HTMLResponse(page, headers=page_headers)

    @app.get("/health")
    async def health():
        if len(hosts) == 1:
            one = health_of(hosts[0])
            return {"status": "ok", "model": hosts[0].name, **one, "waiting": one["waiting"] + sched.queue.qsize()}
        return {"status": "ok", "arriving": sched.queue.qsize(), "models": {h.name: health_of(h) for h in hosts}}

    @app.get("/v1/models")
    async def models_list():
        return {"object": "list", "data": [{"id": h.name, "object": "model", "owned_by": "local",
                                            "context_length": h.max_seq, **h.info()} for h in hosts]}

    @app.get("/v1/requests")
    async def last_requests(http_req: HTTPRequest):
        """Step 120b: the reports of this key's last requests, newest first."""
        key = http_req.scope.get("ember_key", "")
        rows = [{"model": h.name, **r} for h in hosts for k, r in list(h.reports.last) if k == key]
        return {"object": "list", "data": sorted(rows, key=lambda r: -r["time"])}

    # Step 93: sleep, wake and unload by hand (VISION F13)
    async def control(model_id: str, fn, http_req: HTTPRequest) -> dict:
        if from_another_site(http_req.headers):
            raise HTTPException(403, "Not from another site's page")
        host = pool.hosts.get(model_id)
        if host is None:
            raise HTTPException(404, f"No model {model_id!r} here; there are: {', '.join(pool.hosts)}")
        t0 = time.perf_counter()
        try:
            await sched.do(lambda: fn(host))
        except Refused as e:
            raise HTTPException(409, str(e))
        except GPUMemoryFull as e:
            raise HTTPException(503, f"No room on the GPU: {e}")
        return {"id": host.name, **host.info(), "ms": round((time.perf_counter() - t0) * 1e3, 1)}

    @app.post("/v1/models/{model_id:path}/sleep")
    async def sleep(model_id: str, http_req: HTTPRequest, deep: bool = False):
        """deep: out of RAM too (Step 95). Returns when it is done; other models go on meanwhile."""
        def fn(host):
            host.sleep()
            if deep:
                host.start_deepening("request")
        done = await control(model_id, fn, http_req)
        if not deep:
            return done
        host, t0 = pool.hosts[model_id], time.perf_counter()
        while host.deepening():
            await asyncio.sleep(0.01)
        if host.deep_error is not None and host.state == "asleep" and not host.deep:
            raise HTTPException(507, f"{host.name} sleeps, but stays in RAM: {host.deep_error}")
        return {**done, **host.info(), "ms": round(done["ms"] + (time.perf_counter() - t0) * 1e3, 1)}

    @app.post("/v1/models/{model_id:path}/wake")
    async def wake(model_id: str, http_req: HTTPRequest):
        def fn(host):
            if not pool.activate(host):
                raise Refused(f"the GPU is busy; {host.name} would get its turn in a moment. A request waits for it")
            host.settle(wait=True)
        return await control(model_id, fn, http_req)

    @app.post("/v1/models/{model_id:path}/unload")
    async def unload(model_id: str, http_req: HTTPRequest):
        return await control(model_id, lambda host: host.unload(), http_req)

    @app.post("/v1/models/{model_id:path}/sleep_after")
    async def set_sleep_after(model_id: str, body: SleepAfterBody, http_req: HTTPRequest):
        def change(host):
            if body.seconds is not None and not host.can_sleep:
                raise Refused(f"{host.name} cannot sleep: the server runs with sleep off")
            host.sleep_after = body.seconds
        return await control(model_id, change, http_req)

    def rows_of(host: ModelHost) -> list[tuple]:
        m, info, engine = host.metrics, host.info(), host.engine
        rows = [
            ("requests_total", "counter", "Finished requests, by how they ended",
             {("reason", k): v for k, v in m.requests.items()}),
            ("requests_running", "gauge", "Requests being computed", len(engine.running) if engine else 0),
            ("requests_waiting", "gauge", "Requests in the queue",
             len(host.pending) + (len(engine.waiting) if engine else 0)),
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
            ("pauses_total", "counter", "Times it left the GPU in the middle of requests, for another model", m.pauses),
            ("step_seconds_total", "counter", "Time spent on this model's steps", host.gpu_time),
            ("model_state", "gauge", "1 for the state the model is in",
             {("state", s): int(s == info["state"]) for s in ("active", "waking", "asleep", "loading", "unloaded")}),
            ("model_deep_sleep", "gauge", "1 while the model is in deep sleep (on disk)", int(info["deep"])),
            ("model_last_used_timestamp_seconds", "gauge", "When the model last worked", info["last_used"]),
            ("model_device_bytes", "gauge", "Weights and KV pool on the device", info["device_mb"] * 2**20),
            ("model_sleep_ram_bytes", "gauge", "RAM held for sleeping", info["sleep_ram_mb"] * 2**20)]
        if engine is not None:
            kv, store = engine.model.kv_pool(), engine.prefix_cache.store
            rows += [("kv_blocks", "gauge", "Blocks in the KV pool", kv.n_blocks),
                     ("kv_blocks_used", "gauge", "Blocks held by running requests", kv.n_blocks - kv.n_free),
                     ("kv_blocks_cached", "gauge", "Blocks of cached conversations on the device",
                      engine.prefix_cache.n_cached())]
            if store is not None:
                rows += [("kv_ram_blocks_cached", "gauge", "Blocks of cached conversations in RAM", store.n_cached()),
                         ("kv_blocks_saved_total", "counter", "Blocks copied to RAM", store.saved),
                         ("kv_blocks_restored_total", "counter", "Blocks copied back", store.restored)]
        return rows

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        server = []
        if torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            server.append(("gpu_memory_used_bytes", "gauge", "GPU memory in use by all processes", total - free))
        return PlainTextResponse(render({h.name: rows_of(h) for h in hosts}, server),
                                 media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatBody, http_req: HTTPRequest):
        host = find(body.model)
        refuse_missing(body, host.tokenizer.tool_form)
        tools = body.tools if body.tools and body.tool_choice != "none" else None
        names = tool_names(tools)
        t0, cold = time.perf_counter(), host.state != "active"
        sched.expect(host)
        messages = [{**m, "content": _text_content(m.get("content"))} for m in body.messages]
        try:
            ids = await asyncio.to_thread(host.tokenizer.encode_chat, messages, body.continue_final_message, tools,
                                          **(body.chat_template_kwargs or {}))     # Step 88: off the event loop
        except Exception as e:
            raise HTTPException(400, f"Could not format messages: {e}")
        return await run(host, ids, http_req, True, body, t0, cold, names)

    @app.post("/v1/completions")
    async def completions(body: CompletionBody, http_req: HTTPRequest):
        refuse_missing(body)
        host = find(body.model)
        t0, cold = time.perf_counter(), host.state != "active"
        sched.expect(host)
        ids = await asyncio.to_thread(host.tokenizer.encode, body.prompt)        # Step 88: off the event loop
        return await run(host, ids, http_req, False, body, t0, cold)

    return app
