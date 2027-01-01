"""Command-line interface. MODEL: a name from huggingface.co (Qwen/Qwen2.5-1.5B-Instruct), a folder or a .gguf file.

    ember serve MODEL                    a server: OpenAI-compatible API and a chat page
    ember serve MODEL -d                 the same in the background
    ember ps, ember logs, ember stop     what is running, what it says, and its end
    ember restart --config ember.yaml    the running server with new settings
    ember chat                           chat here with the server that is running (ember chat MODEL: without a server)
    ember connect                        address, model and key of the server, and text to copy for OpenCode and other agents
    ember config > ember.yaml            a short settings file, for `ember serve --config ember.yaml`
    ember run   "prompt" --model MODEL   one reply, without a server
    ember bench [--dtype float32,bfloat16] [--threads 4,8] [--quant none,int8] [--prefill w8a16,w8a8]
    ember bench --device cuda --dtype bfloat16 --quant none,q4 [--batch 1,4,16,64]   on a GPU
    ember ppl   [--quant int8 --prefill w8a16,w8a8]  accuracy check (perplexity)
    ember quantize MODEL                 4-bit weights for --quant q4 (`serve` makes them itself when they are missing)
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

from .. import places, screen, settings
from ..loading.hub import ModelError, resolve

ROOT = Path(__file__).resolve().parents[2]
_IN_REPO = ROOT / "models/Qwen2.5-0.5B-Instruct"         # when working in Ember's own repo
DEFAULT_MODEL = os.environ.get("EMBER_MODEL") or (str(_IN_REPO) if _IN_REPO.exists() else None)


def version() -> str:
    from importlib import metadata
    try:
        return f"ember {metadata.version('ember-llm')}"
    except metadata.PackageNotFoundError:
        return "ember (source tree)"


def no_model(cmd: str):
    raise ModelError(f"which model? For example: ember {cmd} Qwen/Qwen2.5-1.5B-Instruct")


def model_default_params(model_dir: str):
    """Start from the sampling settings the model's authors recommend."""
    from ..engine.sampler import SamplingParams
    p = SamplingParams()
    gc_path = Path(model_dir) / "generation_config.json"
    if gc_path.exists():
        gc = json.loads(gc_path.read_text())
        for key in ("temperature", "top_k", "top_p", "repetition_penalty"):
            if key in gc:
                setattr(p, key, gc[key])
    return p


def add_model_flag(ap: argparse.ArgumentParser, several: bool = False) -> None:
    what = "a name from huggingface.co (ORG/NAME), a folder or a .gguf file"
    if several:
        ap.add_argument("models", nargs="*", metavar="MODEL[,name=NAME][,SETTING=VALUE...]",
                        help=f"{what}; several to serve them together (requests name one in `model`). Settings for that model alone: "
                             + ", ".join(settings.PER_MODEL))
        ap.add_argument("--model", action="append", default=None, metavar="MODEL...", help="the same as a flag, can be repeated")
    else:
        ap.add_argument("--model", default=None, help=what)


def make_q4(model_dir: str, device: str, dtype: str, *, method: str = "search_w", group: int = 32, lm_head: bool = True,
            calib_tokens: int = 16384, window: int = 512, out: str | None = None, by_layer: bool = False) -> Path:
    """Step 66: 4-bit weights (Step 62's weighted search on a calibration text), saved for later starts.
    by_layer (Step 113): for a model that does not fit on the device in 16 bits."""
    import time

    import torch
    from ..quant import q4file
    from ..engine.engine import DTYPES
    from ..model.transformer import Transformer
    from ..quant.quantize4 import calibration_ids, quantize_by_layer
    from ..model.tokenizer import Tokenizer
    t0 = time.time()
    ids = calibration_ids(Tokenizer(model_dir), calib_tokens) if method != "rtn" else None
    screen.step("Packing", f"making 4-bit weights on {device}{', layer by layer' if by_layer else ''}, once: 1 to 4 minutes on a GPU")
    if by_layer:
        path = q4file.write(quantize_by_layer(model_dir, device, DTYPES[dtype], ids, group, window), model_dir, out, len(ids))
    else:
        model = Transformer.load(model_dir, dtype=DTYPES[dtype], device=device, max_seq=window, quant="none", kv_cache_mb=256)
        model.to_4bit(group, lm_head=lm_head, method=method, calib_ids=ids)
        path = q4file.save(model, model_dir, out, calib_tokens=len(ids or []))
        del model
    screen.step("", f"done in {time.time() - t0:.0f} s: {path}, {screen.size(path.stat().st_size)}")
    if device == "cuda":
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return path


def prepare(args, alone: bool = True) -> None:
    """Step 113: a model's name becomes a path, `auto` a device and a format, and missing 4-bit weights are made."""
    from ..loading import choose
    from ..speculative import eagle
    from ..quant import q4file
    places.use(args.models_dir)
    args.model, name = resolve(args.model)
    if name and not getattr(args, "name", None):
        args.name = name
    reserve, helper = 0, None
    if args.draft not in (None, "none", "ngram"):
        args.draft = resolve(args.draft)[0]
        if not args.draft.endswith(".gguf"):
            reserve = choose.sizes(args.draft)[args.quant == "q4"]
            helper = None if eagle.is_head(args.draft) else args.draft
    c = choose.choose(args.model, args.device, args.dtype, args.quant, args.kv_cache_mb or choose.KV_MB, reserve=reserve,
                      agents=alone and args.max_seq is None and args.kv_cache_mb is None)
    args.device, args.dtype, args.quant = c.device, c.dtype, c.quant
    screen.step("Model", f"{getattr(args, 'name', None) or Path(args.model).name}, {c.why}")
    open_ = args.max_seq is None
    args.max_seq, args.kv_cache_mb, args.prefix_cache_mb = choose.room(args.model, c, args.max_seq, args.kv_cache_mb, args.prefix_cache_mb, reserve, alone=alone)
    for line in choose.memory_plan(args.model, c, args.max_seq, args.kv_cache_mb, reserve, advise=alone and open_):
        screen.step("Memory" if line.startswith("Memory: ") else "", line.removeprefix("Memory: ").strip())
    if c.quant == "q4":
        # float32 activations, as every 4-bit file so far (Step 66); bf16 where memory is short
        if c.make_q4:
            make_q4(args.model, c.device, c.dtype if c.by_layer else "float32", by_layer=c.by_layer)
        if helper and not q4file.default_path(helper, reading=True).exists():
            make_q4(helper, c.device, "float32")


def build(args, sleepable: bool = False):
    from ..engine.engine import Engine
    screen.step("Loading", f"{getattr(args, 'name', None) or args.model} ...")
    eng = Engine(args.model, dtype=args.dtype, max_seq=args.max_seq, threads=args.threads,
                 quant=args.quant, prefix_cache_mb=args.prefix_cache_mb,
                 max_batch=args.max_batch or (128 if args.device == "cuda" else 8), draft=args.draft,
                 spec_k=args.spec_k, prefill_chunk=args.prefill_chunk,
                 adaptive=not args.fixed_k, prefill=args.prefill, kv_cache_mb=args.kv_cache_mb,
                 device=args.device, sleepable=sleepable, kv_ram_mb=getattr(args, "kv_ram_mb", None))
    eng.name = getattr(args, "name", None) or eng.name
    p = model_default_params(args.model)
    for key in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty", "seed"):
        val = getattr(args, key)
        if val is not None:
            setattr(p, key, val)
    p.max_tokens = args.max_tokens
    screen.step("Loaded", f"{eng.model.weight_bytes() / 1e9:.2f} GB of weights, {eng.cfg.n_layers} layers, conversations up to {eng.max_seq:,} tokens"
                + (f" of the model's {eng.cfg.max_position_embeddings:,} (more: --max-seq)" if eng.max_seq < eng.cfg.max_position_embeddings else "")
                + (f"; drafter {Path(args.draft).name}, {eng.drafter.model.weight_bytes() / 1e9:.2f} GB" if eng.copier else ""))
    return eng, p


def chat_with(url: str, args) -> bool:
    """Step 131: with the server that runs there; False if it does not have the model that was asked for."""
    from .connect import open_door
    from .talk import reply
    models, key, _ = open_door(url)
    names = [m["id"] for m in models]
    want = args.model_name or args.model
    if want and want not in names:
        return False
    body = {"model": want or names[0]}
    for name in ("temperature", "top_k", "top_p", "min_p", "repetition_penalty", "seed", "max_tokens"):
        if getattr(args, name) is not None:
            body[name] = getattr(args, name)
    body.setdefault("max_tokens", 8192)
    start = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(start)
    print(f"{screen.bold(body['model'])}, from the server at {url}. Commands: /reset (new conversation), /quit\n", file=sys.stderr)
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return True
        if user in ("/quit", "/exit"):
            return True
        if user == "/reset":
            messages = list(start)
            print("(conversation cleared)")
        if not user or user == "/reset":
            continue
        messages.append({"role": "user", "content": user})
        said, last = [], None
        print("bot> ", end="", flush=True)
        pieces = reply(url, key, body | {"messages": messages})
        try:
            for what, piece in pieces:
                if what == "text" and last == "thinking":
                    print("\n     ", end="")
                last = what
                print(screen.dim(piece, sys.stdout) if what == "thinking" else piece, end="", flush=True)
                if what == "text":
                    said.append(piece)
        except KeyboardInterrupt:
            print(" [interrupted]", end="")
        except ModelError as e:
            print(f"\n[error: {e}]  Use /reset to start over.")
            messages.pop()
            continue
        finally:
            pieces.close()                                  # the server stops writing too
        print()
        messages.append({"role": "assistant", "content": "".join(said)})


def cmd_chat(args):
    from . import servers
    if args.url or (any(r["ready"] for r in servers.running())):
        if chat_with(servers.find_url(args.url), args):
            return
        if args.url:
            raise ModelError(f"the server at {args.url} does not have {args.model_name or args.model}")
    args = settings.layers(args)
    args.model = args.model_name or args.model or DEFAULT_MODEL or no_model("chat")
    prepare(args)
    eng, params = build(args)
    messages: list[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    print("Type a message. Commands: /reset (new conversation), /quit\n", file=sys.stderr)
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        if user == "/reset":
            messages = messages[:1] if args.system else []
            print("(conversation cleared)")
            continue
        messages.append({"role": "user", "content": user})
        print("bot> ", end="", flush=True)
        reply, last = [], None
        try:
            for chunk in eng.chat(messages, params):
                print(chunk.text, end="", flush=True)
                reply.append(chunk.text)
                last = chunk
        except KeyboardInterrupt:
            print(" [interrupted]", end="")
        except ValueError as e:  # e.g. context full
            print(f"\n[error: {e}]  Use /reset to start over.")
            messages.pop()
            continue
        print()
        messages.append({"role": "assistant", "content": "".join(reply)})
        if args.stats and last and last.stats:
            print(f"  [{last.stats.summary()}]", file=sys.stderr)


def cmd_run(args):
    args = settings.layers(args)
    args.model = args.model or DEFAULT_MODEL or no_model('run "Why is the sky blue?" --model')
    prepare(args)
    eng, params = build(args)
    if args.raw:
        stream = eng.generate(eng.tokenizer.encode(args.prompt), params)
    else:
        stream = eng.chat([{"role": "user", "content": args.prompt}], params)
    last = None
    for chunk in stream:
        print(chunk.text, end="", flush=True)
        last = chunk
    print()
    if last and last.stats:
        print(f"[{last.stats.summary()} | finish: {last.finish_reason}]", file=sys.stderr)


def _sync_debug() -> None:
    """Step 80b: report every operation that makes the host wait for the GPU while serving (PyTorch's sync debug mode),
    once per distinct call stack, with the stack."""
    import traceback
    import warnings

    import torch
    seen: set = set()

    def show(message, category, filename, lineno, file=None, line=None):
        stack = traceback.format_stack(limit=14)[:-2]
        key = "".join(stack)
        if key not in seen and len(seen) < 40:
            seen.add(key)
            print(f"[ember sync] {message}\n" + "".join(stack), file=sys.stderr, flush=True)
    warnings.showwarning = show
    warnings.simplefilter("always")
    torch.cuda.set_sync_debug_mode("warn")


def cmd_serve(args):
    from . import servers
    from ..server import access
    given, detach, background = args, args.detach, servers.BACKGROUND in os.environ
    if not background:
        screen.banner(version())
    path = args.config or os.environ.get("EMBER_CONFIG")
    if path is None and not args.models and not args.model and not os.environ.get("EMBER_MODEL") and Path("ember.yaml").is_file():
        path = "ember.yaml"
        if not background:
            screen.step("Settings", "ember.yaml of this folder")
    old = getattr(args, "replace", None)         # `ember restart`: this one ends when everything about the new one is known to be right
    file = settings.read_file(path) if path else None
    models = settings.for_models(args, [*args.models, *(args.model or [])], file)
    if not models:
        models = settings.for_models(args, [DEFAULT_MODEL or no_model("serve")], file)
    args = settings.layers(args, file)
    places.use(args.models_dir)
    if args.api_key and path and not background and access.others_can_read(path):
        print(f"warning: other users of this machine can read the key in {path}: chmod 600 {path}", file=sys.stderr)
    env = dict(os.environ)                       # load_keys takes the key out
    keys = access.load_keys(args.api_keys_file, args.requests_per_minute, args.requests_at_once, args.api_key, quiet=background)
    if not background:
        access.warn_if_open(args.host, keys)
        if old is None:
            servers.not_twice([a.model for a in models if a.device == "auto"], path)
        elif old.get("key") and not keys:
            print("warning: the old server wanted a key, the new one lets everybody in who can reach it", file=sys.stderr)
    if old is None or old["port"] != args.port:
        servers.check_port(args.host, args.port)
    if detach and not background:
        for a in models:                         # downloads here, where the bar can be seen
            for m in (a.model, a.draft):
                if m not in (None, "none", "ngram"):
                    resolve(m)
        if old is not None:
            servers.stop(old["port"])
            servers.check_port(args.host, args.port)
        r = servers.start(given.argv, args.port, env)
        if r is not None:
            screen.ready(r["models"], r["url"], r.get("note", ""), port=args.port, background=True, key=bool(keys), agent=r.get("agent", True))
        return
    note = servers.Note(args.host, args.port, [a.name or a.model for a in models], [a.model for a in models], bool(keys))
    note.write()
    servers.keep_key(args.port, args.api_key)
    try:
        _serve(args, models, keys, note, background)
    finally:
        note.remove()


def _serve(args, models, keys, note, background):
    import uvicorn
    from ..hosting.lifecycle import ModelHost
    from ..loading.choose import AGENT
    from ..server.app import create_app
    from ..server.log import RequestLog
    hosts = []
    for a in models:
        prepare(a, alone=len(models) == 1)
        # Step 93, on a CPU since Step 95, with its drafter since Step 110: a model sleeps when idle, unless sleep-after is off.
        a.sleep_after = None if a.sleep_after == float("inf") else a.sleep_after
    names = [a.name or Path(a.model).name for a in models]
    twice = next((n for n in names if names.count(n) > 1), None)
    if twice:
        raise ModelError(f"two models would be called {twice!r}: give one another name (MODEL,name=NAME, or `name:` in the file)")
    if len({a.device for a in models}) > 1:
        cpu = [a.name or a.model for a in models if a.device == "cpu"]
        raise ModelError(f"{', '.join(cpu)} would run on the CPU, the others on the GPU, but one server uses one device. "
                         "Start two servers, or choose for all with --device")
    share = [a for a in models if a.sleep_after is not None and a.kv_ram_mb is None]
    if len(share) > 1:                           # Step 94: one budget of RAM for conversations
        from ..hosting.host_memory import free_ram_mb
        for a in share:
            a.kv_ram_mb = min(4096, free_ram_mb() // 4) // len(share)
            if a.device == "cpu":
                a.kv_ram_mb = min(a.kv_ram_mb, a.prefix_cache_mb)
    for i, a in enumerate(models):
        after = a.sleep_after

        def load(a=a, after=after):
            eng, params = build(a, sleepable=after is not None)
            if a.warmup if a.warmup is not None else a.device == "cuda":
                screen.step("Warm-up", "compiling GPU kernels, recording CUDA graphs ...")
                screen.step("", f"done in {eng.warmup():.1f} s")
            return eng, params
        eng, params = load()
        host = ModelHost(eng, after, lambda load=load: load()[0], params)
        del eng                                  # the host holds it alone, so /unload can free it
        if i + 1 < len(models) and host.can_sleep and host.cuda:
            host.sleep()                         # room for loading the next one
        hosts.append(host)
        screen.step("Sleep", (f"{host.name}: " if len(models) > 1 else "") + (f"after {after:g} s without requests; the next one wakes it (never: --sleep-after off)"
                                                                             if after is not None else "never"))
    if os.environ.get("EMBER_SYNC_DEBUG") == "1" and any(a.device == "cuda" for a in models):
        _sync_debug()
    app = create_app(hosts, limit_bytes=args.gpu_mb * 2**20 if args.gpu_mb else None, turn=args.turn,
                     ram_reserve=args.ram_reserve_mb * 2**20 if args.ram_reserve_mb is not None else None, keys=keys, log=RequestLog(args.log_requests), read_ahead=args.read_ahead)
    names, agent = [h.name for h in hosts], any(h.max_seq >= AGENT for h in hosts)
    where = f"conversations up to {hosts[0].max_seq:,} tokens" if len(hosts) == 1 else ""

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:                     # it listens
                if background:                   # the terminal it was started from shows the rest
                    screen.say(f"Ready: {', '.join(names)} at {note.what['url']}")
                else:
                    screen.ready(names, note.what["url"], where, port=args.port, key=bool(keys), agent=agent)
                note.write(ready=True, models=names, note=where, agent=agent)

        async def shutdown(self, sockets=None):
            note.remove()
            await super().shutdown(sockets=sockets)
    # Ctrl+C or `ember stop`: replies that are being written get 5 seconds
    server = Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=5))
    server.run()
    if not server.started:
        sys.exit(3)


def cmd_bench(args):
    import torch
    from . import bench
    from ..engine.engine import DTYPES
    from ..model.transformer import Transformer
    from .sysinfo import print_benchmark_warnings
    print_benchmark_warnings()
    args.model, name = resolve(args.model or no_model("bench --model"))
    lens = tuple(int(x) for x in args.prompt_lens.split(","))
    for dtype in args.dtype.split(","):
        from ..engine.threads import DEFAULT_THREADS
        for quant in args.quant.split(","):
            for threads in (args.threads or str(DEFAULT_THREADS)).split(","):
                torch.set_num_threads(int(threads))
                model = Transformer.load(args.model, dtype=DTYPES[dtype], max_seq=args.max_seq,
                                         quant=quant, device=args.device)
                for prefill in args.prefill.split(","):
                    prefill = model.set_prefill(prefill)
                    where = (f"threads={threads}" if args.device == "cpu"
                             else f"device={args.device} ({torch.cuda.get_device_name()})")
                    print(f"\n{model.cfg.model_type} {name or args.model.rstrip('/').split('/')[-1]} | "
                          f"dtype={dtype} quant={quant} prefill={prefill} {where}")
                    if args.batch:
                        bench.run_batch(model, [int(b) for b in args.batch.split(",")],
                                        n_steps=args.gen_tokens, repeats=args.repeats)
                    else:
                        bench.run(model, prompt_lens=lens, gen_tokens=args.gen_tokens,
                                  repeats=args.repeats)
                del model


def cmd_ppl(args):
    import torch
    from ..engine.threads import DEFAULT_THREADS
    from ..engine.engine import DTYPES
    from .evaluate import perplexity
    from ..model.transformer import Transformer
    from ..model.tokenizer import Tokenizer
    args.model, name = resolve(args.model or no_model("ppl --model"))
    if args.text is None:
        raise ModelError("which text? --text FILE")
    torch.set_num_threads(DEFAULT_THREADS)
    ids = Tokenizer(args.model).encode(Path(args.text).read_text(), add_special_tokens=False)
    ids = ids[:args.max_tokens]
    for quant in args.quant.split(","):
        model = Transformer.load(args.model, dtype=DTYPES[args.dtype], max_seq=args.window,
                                 quant=quant, device=args.device)
        for prefill in args.prefill.split(","):
            prefill = model.set_prefill(prefill)
            r = perplexity(model, ids, window=args.window)
            print(f"{name or Path(args.model).name} dtype={args.dtype} quant={quant} prefill={prefill}: "
                  f"perplexity {r['ppl']:.3f} over {r['tokens']} tokens "
                  f"(weights {model.weight_bytes() / 1e9:.2f} GB)")
        del model


def cmd_quantize(args):
    """Step 66: 4-bit weights saved next to the model, or in ~/.cache/ember/q4 for one from the Hub's cache."""
    from ..loading import choose
    path, _ = resolve(args.model or args.model_flag or DEFAULT_MODEL or no_model("quantize"))
    if path.endswith(".gguf"):
        raise ModelError("a .gguf file is packed already; quantize needs the original model")
    gpu = choose.find_gpu() if args.device in ("auto", "cuda") else None
    device = args.device if args.device != "auto" else "cpu" if isinstance(gpu, str) else "cuda"
    by_layer = args.by_layer
    if by_layer is None:                    # float32 activations need the model twice as large as bf16
        by_layer = isinstance(gpu, choose.Gpu) and device == "cuda" and choose.too_large_to_pack(choose.sizes(path)[0], gpu.free, args.dtype)
    if by_layer and (args.method != "search_w" or not args.lm_head):
        raise ModelError("--by-layer knows only --method search_w with --lm-head")
    make_q4(path, device, args.dtype, method=args.method, group=args.group, lm_head=args.lm_head, calib_tokens=args.calib_tokens,
            window=args.window, out=args.out, by_layer=by_layer)


def cmd_restart(args):
    """Step 133. Without a file: the same command once more, which reads its settings file again."""
    from . import servers
    if args.config:
        config = Path(args.config).expanduser().absolute()
        port = args.port
        if port is None and len(all_ := servers.running()) > 1:         # the file says which one is meant
            new = settings.read_file(config).top.get("port", settings.BY_NAME["port"].default)
            port = new if new in [r["port"] for r in all_] else None
        argv, old = ["serve", "--config", str(config), "-d"], servers.pick(port, "restart") if servers.running() else None
    else:
        old = servers.pick(args.port, "restart")
        argv, folder, env = servers.how(old)
        os.environ.clear()
        os.environ.update(env)
        global DEFAULT_MODEL
        DEFAULT_MODEL = env.get("EMBER_MODEL") or DEFAULT_MODEL
        os.chdir(folder)
        if not {"-d", "--detach"} & set(argv):
            argv = [*argv, "-d"]
    new = parser().parse_args(argv)
    new.argv, new.replace = argv, old
    cmd_serve(new)


def cmd_connect(args):
    from . import connect
    connect.run(args.agent, args.url, args.model, everywhere=args.everywhere, address=args.address, text=args.text, show_key=args.show_key)


def cmd_ps(args):
    from . import servers
    servers.ps()


def cmd_stop(args):
    from . import servers
    servers.stop(args.port, args.all)


def cmd_logs(args):
    from . import servers
    if args.totals:
        return servers.totals(args.port)
    servers.logs(args.port, args.follow, args.lines)


def cmd_config(args):
    if args.file is None:
        from ..server.access import new_key
        if _only_for_us(sys.stdout):
            print("Only you can read this file, because it has a key in it.", file=sys.stderr)
        print(settings.default_file(args.all, new_key()), end="")
    else:
        print(settings.describe(settings.read_file(args.file)))


def _only_for_us(out) -> bool:
    """`ember config > ember.yaml`: the shell made that file, readable for everybody on most systems."""
    try:
        s = os.fstat(out.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size or not s.st_mode & 0o077:
            return False
        os.fchmod(out.fileno(), 0o600)
        return True
    except (OSError, ValueError):                # not ours, or no real file
        return False


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ember", description=__doc__.split(". ", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=version())
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("chat", help="interactive chat")
    p.add_argument("model_name", nargs="?", metavar="MODEL", help="a name from huggingface.co (ORG/NAME), a folder or a .gguf file")
    add_model_flag(p)
    settings.add_flags(p, serve=False)
    p.add_argument("--url", default=None, help="chat with the server at this address (default: one that runs here, if it has the model)")
    p.add_argument("--stats", action="store_true", help="print speed after each reply")
    p.add_argument("--system", help="system prompt")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("run", help="generate a reply to one prompt")
    add_model_flag(p)
    settings.add_flags(p, serve=False)
    p.add_argument("prompt")
    p.add_argument("--raw", action="store_true", help="no chat template (plain text completion)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("serve", help="OpenAI-compatible HTTP server")
    add_model_flag(p, several=True)
    p.add_argument("--config", metavar="FILE", help="a YAML file with settings and models (`ember config` prints one); flags win over it")
    p.add_argument("-d", "--detach", action="store_true", help="in the background; then: ember ps, ember logs, ember stop")
    settings.add_flags(p, serve=True)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("connect", help="let a coding agent use the models that `ember serve` has")
    p.add_argument("agent", nargs="?", choices=["opencode", "aider", "cline", "continue", "prompt"],
                   help="opencode: writes opencode.json in this folder; aider, cline, continue: prints what to put where; prompt: a message for any agent, "
                        "which then sets itself up; nothing: the address, the model and the key")
    p.add_argument("--print", dest="text", action="store_true", help="opencode: do not write; print text to paste into a terminal of another machine")
    p.add_argument("--address", default=None, metavar="URL", help="the address that other machines use for this server, to be written into the text")
    p.add_argument("--show-key", action="store_true", help="show the key itself")
    p.add_argument("--global", dest="everywhere", action="store_true", help="for all projects: ~/.config/opencode/opencode.json")
    p.add_argument("--url", default=None, help="where Ember listens (default: the server that runs here, or http://localhost:8000)")
    p.add_argument("--model", default=None, help="which model to start with, when Ember serves several (default: the first)")
    p.set_defaults(func=cmd_connect)

    p = sub.add_parser("ps", help="which servers are running")
    p.set_defaults(func=cmd_ps)

    p = sub.add_parser("logs", help="what a server in the background says")
    p.add_argument("port", nargs="?", type=int, help="which one, when several are running")
    p.add_argument("-f", "--follow", action="store_true", help="go on showing new lines (Ctrl+C ends that, not the server)")
    p.add_argument("-n", "--lines", type=int, default=50, help="how many of the last lines (default: %(default)s)")
    p.add_argument("--totals", action="store_true", help="instead: all requests since the start in numbers, and the three that cost the most")
    p.set_defaults(func=cmd_logs)

    p = sub.add_parser("stop", help="stop a server")
    p.add_argument("port", nargs="?", type=int, help="which one, when several are running")
    p.add_argument("--all", action="store_true", help="all of them")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("restart", help="stop a server and start it again in the background, with the same command or with a settings file")
    p.add_argument("port", nargs="?", type=int, help="which one, when several are running")
    p.add_argument("--config", metavar="FILE", help="start it with this settings file instead (it is checked before the old one stops)")
    p.set_defaults(func=cmd_restart)

    p = sub.add_parser("config", help="print a short settings file, or check one")
    p.add_argument("--all", "-all", action="store_true", help="print every setting, explained")
    p.add_argument("file", nargs="?", metavar="FILE", help="check this file and show what it changes")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("bench", help="measure prefill/decode speed")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", default="float32", help="comma list, e.g. float32,bfloat16")
    p.add_argument("--threads", default=None, help="comma list, e.g. 4,8,12")
    p.add_argument("--prompt-lens", default="128,512,1024")
    p.add_argument("--gen-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-seq", type=int, default=4096)
    p.add_argument("--quant", default="auto", help="comma list, e.g. none,int8 (gguf files: gguf)")
    p.add_argument("--prefill", default="auto", help="comma list, e.g. w8a16,w8a8 (int8 only)")
    p.add_argument("--batch", default=None,
                   help="comma list of user counts, e.g. 1,2,4,8: decode throughput when batched")
    p.add_argument("--device", default="cpu",
                   help="cpu or cuda; on cuda use --dtype bfloat16 and --quant none or q4")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("quantize", help="make 4-bit weights for --quant q4")
    p.add_argument("model", nargs="?", metavar="MODEL", help="a name from huggingface.co (ORG/NAME) or a folder")
    p.add_argument("--model", dest="model_flag", default=None, metavar="MODEL", help="the same as a flag")
    p.add_argument("--device", default="auto", help="cpu or cuda (much faster); auto = cuda if there is one")
    p.add_argument("--by-layer", action=argparse.BooleanOptionalAction, default=None,
                   help="keep one layer at a time on the device (default: when the whole model does not fit)")
    p.add_argument("--dtype", default="float32", help="activations during calibration")
    p.add_argument("--method", default="search_w", choices=["rtn", "search", "search_w"])
    p.add_argument("--group", type=int, default=32)
    p.add_argument("--lm-head", action=argparse.BooleanOptionalAction, default=True,
                   help="the output layer in 4 bits too (Step 65: +0.6%% perplexity, 2.3x bf16 speed for one user)")
    p.add_argument("--calib-tokens", type=int, default=16384)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--out", default=None, help="default: ember/q4.safetensors in the model directory")
    p.set_defaults(func=cmd_quantize)

    p = sub.add_parser("ppl", help="perplexity on a text file (accuracy check)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--text", default=str(ROOT / "data/eval.txt") if (ROOT / "data/eval.txt").exists() else None)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--quant", default="auto", help="comma list, e.g. none,int8 (gguf files: gguf)")
    p.add_argument("--prefill", default="auto", help="comma list, e.g. w8a16,w8a8 (int8 only)")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_ppl)
    return ap


def main(argv=None):
    ap = parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        screen.banner(version())
        return ap.print_help()
    args = ap.parse_args(argv)
    args.argv = argv
    try:
        places.use(getattr(args, "models_dir", None))
        args.func(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (ModelError, settings.SettingsError) as e:
        sys.exit(f"ember: {e}")


if __name__ == "__main__":
    main()
