"""OpenAI-compatible HTTP server.

    python -m ember serve [--model DIR] [--port 8000]

Then use any OpenAI client with base_url="http://127.0.0.1:8000/v1".
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..engine.batch import Chunk
from ..engine.engine import Engine
from ..engine.sampler import SamplingParams
from ..gpu.memory import GPUMemoryFull
from ..hosting.lifecycle import ModelHost, Refused
from ..hosting.pool import ModelPool
from .ahead import Ahead
from .access import Gate, error_body, from_another_site
from .log import RequestLog
from .metrics import render
from .report import Totals, most_costly
from .requests import BadRequest, ChatBody, CompletionBody, _Common, _text_content, refuse_missing, tool_names
from .scheduler import _DONE, Scheduler


def chat_page() -> tuple[str, dict]:
    """Step 117: chat.html and its headers. The browser runs only the script in the file (by its hash) and talks only to this server, even
    if a model's text found a way into the page as HTML."""
    page = Path(__file__).with_name("chat.html").read_text(encoding="utf-8")
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    sha = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return page, {"Content-Security-Policy": f"default-src 'none'; script-src 'sha256-{sha}'; style-src 'unsafe-inline'; connect-src 'self'; "
                                             "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
                  "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"}


class Gone(Exception):
    """The client hung up before it had an answer."""


async def while_there(http_req: HTTPRequest, work):
    """Await `work`, but stop it if the client hangs up first. Starlette does this only for a reply that is being streamed; without
    it a whole reply was computed for nobody, and the model could not sleep until it was done."""
    async def hung_up() -> None:
        while (await http_req.receive())["type"] != "http.disconnect":      # the body has been read: nothing else comes
            pass

    task, left = asyncio.ensure_future(work), asyncio.ensure_future(hung_up())
    try:
        await asyncio.wait((task, left), return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            raise Gone
        return task.result()
    finally:
        left.cancel()
        if not task.done():
            task.cancel()
            await asyncio.wait((task,))         # chunks() tells the worker in its `finally`


# ---------------------------------------------------------------------------
class SleepAfterBody(BaseModel):
    seconds: float | None = Field(ge=0)          # null: never by itself


def create_app(models: Engine | list[ModelHost], defaults: SamplingParams | None = None,
               sleep_after: float | None = None, load=None, limit_bytes: int | None = None, turn: float = 2.0,
               ram_reserve: int | None = None, keys: list | None = None, log: RequestLog | None = None, read_ahead: bool = True) -> FastAPI:
    """models: one engine (defaults, sleep_after, load: see lifecycle.ModelHost), or several models' hosts (Step 94;
    limit_bytes, turn, ram_reserve: see pool.ModelPool). The app takes the engines over: nobody else may hold one, or `unload` would
    not free it. keys: who is let in (access.load_keys, Step 115); none: everybody.
    log: where a line about each request goes; none: nowhere. read_ahead: see ahead.py (Step 137)."""
    log = log or RequestLog(False)
    app = FastAPI(title="ember", docs_url=None, redoc_url=None, openapi_url=None)
    if keys:
        app.add_middleware(Gate, keys=keys, log=log)

    @app.exception_handler(StarletteHTTPException)          # FastAPI's is a subclass; an unknown path raises this one
    async def http_error(request, e: StarletteHTTPException):
        log.refused(request.method, request.url.path, e.status_code, str(e.detail))
        return JSONResponse(error_body(e.status_code, str(e.detail), getattr(e, "code", None)), e.status_code, headers=e.headers)

    @app.exception_handler(RequestValidationError)
    async def bad_body(request, e: RequestValidationError):
        first = e.errors()[0]
        where = ".".join(str(x) for x in first["loc"] if x != "body")
        message = f"{where}: {first['msg']}" if where else first["msg"]
        log.refused(request.method, request.url.path, 422, message)
        return JSONResponse(error_body(422, message), 422)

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
        if tools:
            p.tool_types = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {} for t in body.tools}
        # An agent's reply may be a whole file, and a call that was cut is worth nothing: no limit unless it names one
        p.max_tokens = body.max_completion_tokens or body.max_tokens or (-1 if tools else defaults.max_tokens)
        if p.max_tokens < -1:
            raise HTTPException(400, f"max_tokens is {p.max_tokens}; a number from 1, or -1: until the model ends or the conversation is full")
        if body.stop:
            p.stop = [body.stop] if isinstance(body.stop, str) else list(body.stop)
        return p

    async def run(host: ModelHost, prompt_ids, http_req: HTTPRequest, is_chat: bool, body: _Common, t0: float,
                  cold: bool, tools: tuple[str, ...] = (), next_start=None, thought: bool = False):
        """next_start: for a reply, how the next prompt begins (Step 137); thought: there is thinking in the prompt already."""
        name = host.name
        if len(prompt_ids) >= host.max_seq:
            raise BadRequest(f"The prompt has {len(prompt_ids)} tokens, but a conversation can have {host.max_seq} here, prompt and reply together. "
                             f"Start the server with a larger --max-seq (and --kv-cache-mb, the memory for it), or send less.",
                             "context_length_exceeded")
        req = sched.submit(host, prompt_ids, params_from(body, host, tools), t0)
        rid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:24]
        line = log.start(name, len(prompt_ids), host.max_seq)
        line.watch(req)
        me, before = host.reports.arrived(http_req.scope.get("ember_key", ""), prompt_ids)
        created = int(time.time())
        kind = "chat.completion" if is_chat else "text_completion"

        reported: dict = {}
        said = False                # that the prompt changed

        async def look() -> None:
            """Step 134: say that known text is read again before it is, so that whoever watches can stop it. The worker has the request already."""
            nonlocal said
            if log.on and before:
                found = await asyncio.to_thread(host.reports.changed, me, before)
                if found:
                    line.changed(*found)
                    said = True

        async def report(c: Chunk) -> None:
            """Step 120b: where the time went."""
            engine, total = host.engine, time.perf_counter() - t0
            args = (rid, me, before, req.seq.history, c.stats, total, req.wake_s, req.found, engine is None or engine.prefix_cache.enabled, c.problem)
            # comparing long prompts takes milliseconds: not on the event loop
            reported.update(await asyncio.to_thread(host.reports.finished, *args) if before and len(prompt_ids) > 2000 else host.reports.finished(*args))
            line.done(reported, c.finish_reason)
            slow = host.reports.slow(reported, said)
            if slow:
                print(f"[ember] {name}, {slow}", file=sys.stderr, flush=True)

        def then(c: Chunk, text: str, thinking: str, called: bool) -> None:
            """Step 137: the reply ended; the thinking that the next prompt leaves out moves what stands behind it."""
            if next_start is not None and c.finish_reason == "stop" and not called and not c.problem and (thought or thinking or "</think>" in text):
                reply = {"role": "assistant", "content": text} | ({"reasoning_content": thinking} if thinking else {})
                sched.read_ahead(Ahead(host, me.key, req.seq.history, lambda: next_start(reply), line))

        async def chunks():
            text, thinking, called = [], [], False
            try:
                await look()
                while True:
                    item = await req.out.get()
                    if item is _DONE:
                        return
                    if isinstance(item, Exception):
                        raise item
                    text.append(item.text)
                    thinking.append(item.thinking)
                    called = called or bool(item.calls)
                    if item.finish_reason:
                        await report(item)
                        then(item, "".join(text), "".join(thinking), called)
                    yield item
            finally:
                me.done = True
                line.left()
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

            async def collect() -> None:
                nonlocal calls, last
                async for c in chunks():
                    parts.append(c.text)
                    thinking.append(c.thinking)
                    calls += calls_of(c).get("tool_calls", [])
                    last = c

            try:
                await while_there(http_req, collect())
            except Gone:
                return Response(status_code=499)        # nobody reads it
            except GPUMemoryFull as e:
                raise HTTPException(503, f"No room to wake {name}: {e}")
            except ValueError as e:                 # more than all conversations together have room for
                raise BadRequest(str(e), "context_length_exceeded")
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
            async def first_chunk() -> Chunk:
                return await anext(source)

            try:
                head = await while_there(http_req, first_chunk())
            except Gone:
                return Response(status_code=499)
            except GPUMemoryFull as e:
                raise HTTPException(503, f"No room to wake {name}: {e}")
            except ValueError as e:                 # more than all conversations together have room for
                raise BadRequest(str(e), "context_length_exceeded")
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
        out = {"state": host.state, "running": sum(not s.background for s in list(engine.running)) if engine else 0,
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
        """Step 120b: the reports of this key's last requests, newest first; its totals and its most expensive ones since the start (Step 134)."""
        key = http_req.scope.get("ember_key", "")
        rows = [{"model": h.name, **r} for h in hosts for k, r in list(h.reports.last) if k == key]
        mine = {h.name: h.reports.totals[key] for h in hosts if key in h.reports.totals}
        return {"object": "list", "data": sorted(rows, key=lambda r: -r["time"]), "totals": sum(mine.values(), Totals()).show(),
                "most_expensive": most_costly([{"model": name, **r} for name, t in mine.items() for r in t.costly])}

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
            ("requests_running", "gauge", "Requests being computed", sum(not s.background for s in list(engine.running)) if engine else 0),
            ("requests_waiting", "gauge", "Requests in the queue",
             len(host.pending) + (len(engine.waiting) if engine else 0)),
            ("prompt_tokens_total", "counter", "Prompt tokens of finished requests", m.prompt_tokens),
            ("cached_prompt_tokens_total", "counter", "Prompt tokens not read again (prefix cache)", m.cached_tokens),
            ("read_ahead_tokens_total", "counter", "Tokens read while idle, for the next message", m.ahead_tokens),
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
        def next_start(reply: dict):
            return host.tokenizer.next_start(messages, reply, tools, **(body.chat_template_kwargs or {}))
        return await run(host, ids, http_req, True, body, t0, cold, names, next_start if read_ahead and not body.continue_final_message else None,
                         any(m.get("reasoning_content") or m.get("reasoning") for m in messages[-64:]))

    @app.post("/v1/completions")
    async def completions(body: CompletionBody, http_req: HTTPRequest):
        refuse_missing(body)
        host = find(body.model)
        t0, cold = time.perf_counter(), host.state != "active"
        sched.expect(host)
        ids = await asyncio.to_thread(host.tokenizer.encode, body.prompt)        # Step 88: off the event loop
        return await run(host, ids, http_req, False, body, t0, cold)

    return app
