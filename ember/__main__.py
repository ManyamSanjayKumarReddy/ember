"""Command-line interface. MODEL: a name from huggingface.co (Qwen/Qwen2.5-1.5B-Instruct), a folder or a .gguf file.

    ember chat  MODEL                    interactive chat
    ember run   "prompt" --model MODEL   one-shot generation
    ember serve MODEL [--port 8000]      OpenAI-compatible API server
    ember bench [--dtype float32,bfloat16] [--threads 4,8] [--quant none,int8] [--prefill w8a16,w8a8]
    ember bench --device cuda --dtype bfloat16 --quant none,q4 [--batch 1,4,16,64]   on a GPU
    ember ppl   [--quant int8 --prefill w8a16,w8a8]  accuracy check (perplexity)
    ember quantize MODEL                 4-bit weights for --quant q4 (`serve` makes them itself when they are missing)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_IN_REPO = ROOT / "models/Qwen2.5-0.5B-Instruct"         # when working in Ember's own repo
DEFAULT_MODEL = os.environ.get("EMBER_MODEL") or (str(_IN_REPO) if _IN_REPO.exists() else None)
# Defaults a Docker image can set (Step 69), so `docker run … serve --model X` keeps them; flags still win.
DEFAULT_HOST = os.environ.get("EMBER_HOST", "127.0.0.1")
DEFAULT_DEVICE = os.environ.get("EMBER_DEVICE", "auto")
DEFAULT_DTYPE = os.environ.get("EMBER_DTYPE", "auto")


def no_model(cmd: str):
    from .hub import ModelError
    raise ModelError(f"which model? For example: ember {cmd} Qwen/Qwen2.5-1.5B-Instruct")


def model_default_params(model_dir: str):
    """Start from the sampling settings the model's authors recommend."""
    from .sampler import SamplingParams
    p = SamplingParams()
    gc_path = Path(model_dir) / "generation_config.json"
    if gc_path.exists():
        gc = json.loads(gc_path.read_text())
        for key in ("temperature", "top_k", "top_p", "repetition_penalty"):
            if key in gc:
                setattr(p, key, gc[key])
    return p


# What --model DIR,key=value can set for one of several models (Step 94)
PER_MODEL = ("quant", "dtype", "max-seq", "max-batch", "kv-cache-mb", "kv-ram-mb", "prefix-cache-mb", "sleep-after",
             "temperature", "top-k", "top-p", "min-p", "repetition-penalty", "max-tokens", "draft", "spec-k")


def add_common(ap: argparse.ArgumentParser, several: bool = False):
    if several:
        ap.add_argument("models", nargs="*", metavar="MODEL[,name=NAME][,OPTION=VALUE...]",
                        help="a name from huggingface.co (ORG/NAME), a folder or a .gguf file; several to serve them together "
                             "(requests name one in `model`). Options for that model alone: " + ", ".join(PER_MODEL))
        ap.add_argument("--model", action="append", default=None, metavar="MODEL...", help="the same as a flag, can be repeated")
    else:
        ap.add_argument("--model", default=None, help="a name from huggingface.co (ORG/NAME), a folder or a .gguf file")
    ap.add_argument("--dtype", default=DEFAULT_DTYPE, choices=["auto", "float32", "bfloat16", "float16"],
                    help="numbers the model computes with; auto = bfloat16 on a GPU, float32 on a CPU")
    ap.add_argument("--quant", default="auto", choices=["auto", "none", "int8", "gguf", "q4"],
                    help="int8 = 1-byte weights (4x less RAM, faster decode); gguf = keep a .gguf file's "
                         "own formats (e.g. 4-bit); q4 = our 4-bit GPU weights from ember/q4.safetensors "
                         "(made at the first start; for GPUs); none = as --dtype says; auto = on a GPU none, or q4 if that "
                         "does not fit; on a CPU int8; gguf for .gguf files")
    ap.add_argument("--prefill", default="auto", choices=["auto", "w8a16", "w8a8"],
                    help="int8 prompt processing: w8a8 = Rust AVX-VNNI (2-2.6x faster, +0.5%% perplexity), "
                         "w8a16 = exact; auto = w8a8 when the Rust module is installed")
    ap.add_argument("--max-seq", type=int, default=4096, help="max context length")
    ap.add_argument("--device", default=DEFAULT_DEVICE,
                    help="cpu or cuda; auto = cuda if there is a GPU and the model fits")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--prefix-cache-mb", type=int, default=512,
                    help="RAM for reusing KV caches across requests/turns (0 = off)")
    ap.add_argument("--kv-cache-mb", type=int, default=2048,
                    help="KV cache pool for running requests and the prefix cache (paged, Step 53); "
                         "memory is only used as it fills")
    ap.add_argument("--prefill-chunk", type=int, default=None,
                    help="prompt tokens processed per step (default: 8192 on cuda since Step 79, 256 on cpu)")
    ap.add_argument("--max-batch", type=int, default=None,
                    help="max requests processed together (continuous batching); default 128 on cuda, 8 on cpu")
    ap.add_argument("--draft", default="ngram",
                    help="who guesses the next tokens (speculative decoding, when it pays): 'ngram' (default: copies from the text), the "
                         "directory of a smaller model with the same tokenizer or of an EAGLE-3 / P-EAGLE head (both copy too), or 'none'")
    ap.add_argument("--spec-k", type=int, default=None,
                    help="max tokens guessed per speculative round (default: n-gram 15 on cuda, 8 on cpu; draft model 7, 4)")
    ap.add_argument("--fixed-k", action="store_true",
                    help="always guess --spec-k tokens (default: adapt k to the acceptance rate)")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--min-p", type=float)
    ap.add_argument("--repetition-penalty", type=float)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--stats", action="store_true", help="print speed after each reply")


def _sleep_after(text: str) -> float | None:
    """--sleep-after: seconds, or off."""
    if text == "off":
        return None
    try:
        s = float(text)
    except ValueError:
        s = -1
    if not 0 <= s < float("inf"):
        raise argparse.ArgumentTypeError("seconds, or off")
    return s


def per_model(args, parser: argparse.ArgumentParser) -> list[argparse.Namespace]:
    """One set of arguments per --model (Step 94)."""
    import copy
    out = []
    for spec in [*args.models, *(args.model or [])] or [DEFAULT_MODEL or no_model("serve")]:
        path, *options = spec.split(",")
        a = copy.copy(args)
        a.model, a.name = path, None
        for opt in options:
            key, eq, value = opt.partition("=")
            if key == "name" and value:
                a.name = value
                continue
            if key not in PER_MODEL or not eq:
                parser.error(f"--model {spec}: {opt!r} is not one of name=..., " + ", ".join(k + "=..." for k in PER_MODEL))
            act = parser._option_string_actions["--" + key]
            try:
                value = parser._get_values(act, [value])         # the option's own type and choices
            except argparse.ArgumentError as e:
                parser.error(f"--model {spec}: {e}")
            setattr(a, act.dest, value)
        out.append(a)
    return out


def make_q4(model_dir: str, device: str, dtype: str, *, method: str = "search_w", group: int = 32, lm_head: bool = True,
            calib_tokens: int = 16384, window: int = 512, out: str | None = None, by_layer: bool = False) -> Path:
    """Step 66: 4-bit weights (Step 62's weighted search on a calibration text), saved for later starts.
    by_layer (Step 113): for a model that does not fit on the device in 16 bits."""
    import time

    import torch
    from . import q4file
    from .engine import DTYPES
    from .model import Transformer
    from .quantize4 import calibration_ids, quantize_by_layer
    from .tokenizer import Tokenizer
    t0 = time.time()
    ids = calibration_ids(Tokenizer(model_dir), calib_tokens) if method != "rtn" else None
    print(f"Making 4-bit weights on {device}{', layer by layer' if by_layer else ''} (once; {len(ids or [])} calibration tokens) ...", file=sys.stderr)
    if by_layer:
        path = q4file.write(quantize_by_layer(model_dir, device, DTYPES[dtype], ids, group, window), model_dir, out, len(ids))
    else:
        model = Transformer.load(model_dir, dtype=DTYPES[dtype], device=device, max_seq=window, quant="none", kv_cache_mb=256)
        model.to_4bit(group, lm_head=lm_head, method=method, calib_ids=ids)
        path = q4file.save(model, model_dir, out, calib_tokens=len(ids or []))
        del model
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f} s", file=sys.stderr)
    if device == "cuda":
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return path


def prepare(args) -> None:
    """Step 113: a model's name becomes a path, `auto` a device and a format, and missing 4-bit weights are made."""
    from . import choose, eagle, q4file
    from .hub import resolve
    args.model, name = resolve(args.model)
    if name and not getattr(args, "name", None):
        args.name = name
    reserve, helper = 0, None
    if args.draft not in (None, "none", "ngram"):
        args.draft = resolve(args.draft)[0]
        if not args.draft.endswith(".gguf"):
            reserve = choose.sizes(args.draft)[args.quant == "q4"]
            helper = None if eagle.is_head(args.draft) else args.draft
    c = choose.choose(args.model, args.device, args.dtype, args.quant, args.kv_cache_mb, reserve=reserve)
    args.device, args.dtype, args.quant = c.device, c.dtype, c.quant
    print(f"{getattr(args, 'name', None) or Path(args.model).name}: {c.why}", file=sys.stderr)
    if c.quant == "q4":
        # float32 activations, as every 4-bit file so far (Step 66); bf16 where memory is short
        if c.make_q4:
            make_q4(args.model, c.device, c.dtype if c.by_layer else "float32", by_layer=c.by_layer)
        if helper and not q4file.default_path(helper, reading=True).exists():
            make_q4(helper, c.device, "float32")


def build(args, sleepable: bool = False):
    from .engine import Engine
    print(f"Loading {args.model} ...", file=sys.stderr)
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
    print(f"Loaded {eng.name}: {eng.model.weight_bytes() / 1e9:.2f} GB of weights, "
          f"{eng.cfg.n_layers} layers, context {eng.max_seq}"
          + (f"; drafter {Path(args.draft).name}, {eng.drafter.model.weight_bytes() / 1e9:.2f} GB" if eng.copier else ""), file=sys.stderr)
    return eng, p


def cmd_chat(args):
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
    import uvicorn
    from .lifecycle import ModelHost
    from .server import create_app
    models, hosts = per_model(args, args.parser), []
    for a in models:
        prepare(a)
    for a in models:
        # Step 93, on a CPU since Step 95, with its drafter since Step 110: a model sleeps when idle, unless --sleep-after off.
        if a.sleep_after == -1.0:
            a.sleep_after = 300.0
    share = [a for a in models if a.sleep_after is not None and a.kv_ram_mb is None]
    if len(share) > 1:                           # Step 94: one budget of RAM for conversations
        from .engine import free_ram_mb
        for a in share:
            a.kv_ram_mb = min(4096, free_ram_mb() // 4) // len(share)
            if a.device == "cpu":
                a.kv_ram_mb = min(a.kv_ram_mb, a.prefix_cache_mb)
    for i, a in enumerate(models):
        after = a.sleep_after

        def load(a=a, after=after):
            eng, params = build(a, sleepable=after is not None)
            if a.warmup if a.warmup is not None else a.device == "cuda":
                print("Warming up (compiling GPU kernels, recording CUDA graphs) ...", file=sys.stderr)
                print(f"Warm-up done in {eng.warmup():.1f} s", file=sys.stderr)
            return eng, params
        eng, params = load()
        host = ModelHost(eng, after, lambda load=load: load()[0], params)
        del eng                                  # the host holds it alone, so /unload can free it
        if i + 1 < len(models) and host.can_sleep and host.cuda:
            host.sleep()                         # room for loading the next one
        hosts.append(host)
        print(f"{host.name}: " + (f"sleeps after {after:g} s without requests (--sleep-after off: never)"
                                  if after is not None else "stays awake"), file=sys.stderr)
    print(f"OpenAI-compatible API at http://{args.host}:{args.port}/v1  (models: {', '.join(h.name for h in hosts)})",
          file=sys.stderr)
    if os.environ.get("EMBER_SYNC_DEBUG") == "1" and any(a.device == "cuda" for a in models):
        _sync_debug()
    app = create_app(hosts, limit_bytes=args.gpu_mb * 2**20 if args.gpu_mb else None, turn=args.turn,
                     ram_reserve=args.ram_reserve_mb * 2**20 if args.ram_reserve_mb is not None else None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_bench(args):
    import torch
    from . import bench
    from .engine import DTYPES
    from .model import Transformer
    from .hub import resolve
    from .sysinfo import print_benchmark_warnings
    print_benchmark_warnings()
    args.model = resolve(args.model or no_model("bench --model"))[0]
    lens = tuple(int(x) for x in args.prompt_lens.split(","))
    for dtype in args.dtype.split(","):
        from .engine import DEFAULT_THREADS
        for quant in args.quant.split(","):
            for threads in (args.threads or str(DEFAULT_THREADS)).split(","):
                torch.set_num_threads(int(threads))
                model = Transformer.load(args.model, dtype=DTYPES[dtype], max_seq=args.max_seq,
                                         quant=quant, device=args.device)
                for prefill in args.prefill.split(","):
                    prefill = model.set_prefill(prefill)
                    where = (f"threads={threads}" if args.device == "cpu"
                             else f"device={args.device} ({torch.cuda.get_device_name()})")
                    print(f"\n{model.cfg.model_type} {args.model.rstrip('/').split('/')[-1]} | "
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
    from .engine import DEFAULT_THREADS, DTYPES
    from .evaluate import perplexity
    from .model import Transformer
    from .hub import ModelError, resolve
    from .tokenizer import Tokenizer
    args.model = resolve(args.model or no_model("ppl --model"))[0]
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
            print(f"{Path(args.model).name} dtype={args.dtype} quant={quant} prefill={prefill}: "
                  f"perplexity {r['ppl']:.3f} over {r['tokens']} tokens "
                  f"(weights {model.weight_bytes() / 1e9:.2f} GB)")
        del model


def cmd_quantize(args):
    """Step 66: 4-bit weights saved next to the model, or in ~/.cache/ember/q4 for one from the Hub's cache."""
    from . import choose
    from .hub import ModelError, resolve
    path, _ = resolve(args.model or args.model_flag or DEFAULT_MODEL or no_model("quantize"))
    if path.endswith(".gguf"):
        raise ModelError("a .gguf file is packed already; quantize needs the original model")
    gpu = choose.find_gpu() if args.device in ("auto", "cuda") else None
    device = args.device if args.device != "auto" else "cpu" if isinstance(gpu, str) else "cuda"
    by_layer = args.by_layer
    if by_layer is None:                    # float32 activations need the model twice as large as bf16
        by_layer = isinstance(gpu, choose.Gpu) and device == "cuda" and \
            choose.sizes(path)[0] * (2 if args.dtype == "float32" else 1) + 2 * choose.OVERHEAD > gpu.free
    if by_layer and (args.method != "search_w" or not args.lm_head):
        raise ModelError("--by-layer knows only --method search_w with --lm-head")
    make_q4(path, device, args.dtype, method=args.method, group=args.group, lm_head=args.lm_head, calib_tokens=args.calib_tokens,
            window=args.window, out=args.out, by_layer=by_layer)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ember", description=__doc__.split(". ", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("chat", help="interactive chat")
    p.add_argument("model_name", nargs="?", metavar="MODEL", help="a name from huggingface.co (ORG/NAME), a folder or a .gguf file")
    add_common(p)
    p.add_argument("--system", help="system prompt")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("run", help="generate a reply to one prompt")
    add_common(p)
    p.add_argument("prompt")
    p.add_argument("--raw", action="store_true", help="no chat template (plain text completion)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("serve", help="OpenAI-compatible HTTP server")
    add_common(p, several=True)
    p.add_argument("--host", default=DEFAULT_HOST, help="use 0.0.0.0 to allow other devices")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=None,
                   help="run every step shape once before serving (default: on for cuda)")
    p.add_argument("--sleep-after", type=_sleep_after, default=-1.0,
                   help="seconds without requests before the model leaves the GPU for RAM (on a CPU: RAM for a file); "
                        "the next request wakes it. off = never, and nothing is set aside (default: 300)")
    p.add_argument("--kv-ram-mb", type=int, default=None,
                   help="RAM for cached conversations that leave the GPU (default: up to 4096 if the model can sleep, "
                        "on cpu up to --prefix-cache-mb, "
                        "else 0)")
    p.add_argument("--gpu-mb", type=int, default=None,
                   help="with several models: what the weights and KV pools of those awake at once may take "
                        "(default: all that is free)")
    p.add_argument("--ram-reserve-mb", type=int, default=None,
                   help="when less RAM than this is available, sleeping models move to files on disk, the longest "
                        "unused first (default: a tenth of the RAM; 0 = never)")
    p.add_argument("--turn", type=float, default=2.0,
                   help="with several busy models that do not fit together: seconds each holds the GPU while another "
                        "waits")
    p.set_defaults(func=cmd_serve, parser=p)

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

    args = ap.parse_args(argv)
    from .hub import ModelError
    try:
        args.func(args)
    except ModelError as e:
        sys.exit(f"ember: {e}")


if __name__ == "__main__":
    main()
