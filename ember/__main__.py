"""Command-line interface.

    python -m engine chat  [--model DIR]            interactive chat
    python -m engine run   "prompt" [--raw]         one-shot generation
    python -m engine serve [--port 8000]            OpenAI-compatible API server
    python -m engine bench [--dtype float32,bfloat16] [--threads 4,8] [--quant none,int8] [--prefill w8a16,w8a8]
    python -m engine bench --device cuda --dtype bfloat16 --quant none,q4 [--batch 1,4,16,64]   on a GPU
    python -m engine ppl   [--quant int8 --prefill w8a16,w8a8]  accuracy check (perplexity)
    python -m engine quantize --device cuda [--lm-head]  4-bit weights for --quant q4 (GPU)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = os.environ.get("ENGINE_MODEL", str(ROOT / "models/Qwen2.5-0.5B-Instruct"))
# Defaults a Docker image can set (Step 69), so `docker run … serve --model X` keeps them; flags still win.
DEFAULT_HOST = os.environ.get("EMBER_HOST", "127.0.0.1")
DEFAULT_DEVICE = os.environ.get("EMBER_DEVICE", "cpu")
DEFAULT_DTYPE = os.environ.get("EMBER_DTYPE", "float32")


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
        ap.add_argument("--model", action="append", default=None, metavar="DIR[,name=NAME][,OPTION=VALUE...]",
                        help="model directory or .gguf file; repeat it to serve several (requests name one in `model`). "
                             "Options for that model alone: " + ", ".join(PER_MODEL))
    else:
        ap.add_argument("--model", default=DEFAULT_MODEL, help="model directory or .gguf file")
    ap.add_argument("--dtype", default=DEFAULT_DTYPE, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--quant", default="auto", choices=["auto", "none", "int8", "gguf", "q4"],
                    help="int8 = 1-byte weights (4x less RAM, faster decode); gguf = keep a .gguf file's "
                         "own formats (e.g. 4-bit); q4 = our 4-bit GPU weights from ember/q4.safetensors "
                         "(make it with `quantize`; for --device cuda); auto = gguf for .gguf files, none otherwise")
    ap.add_argument("--prefill", default="auto", choices=["auto", "w8a16", "w8a8"],
                    help="int8 prompt processing: w8a8 = Rust AVX-VNNI (2-2.6x faster, +0.5%% perplexity), "
                         "w8a16 = exact; auto = w8a8 when the Rust module is installed")
    ap.add_argument("--max-seq", type=int, default=4096, help="max context length")
    ap.add_argument("--device", default=DEFAULT_DEVICE,
                    help="cpu, or cuda: the GPU path (Steps 55-66; float weights or --quant q4)")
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
    for spec in args.model or [DEFAULT_MODEL]:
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
    if os.environ.get("EMBER_SYNC_DEBUG") == "1" and args.device == "cuda":
        _sync_debug()
    app = create_app(hosts, limit_bytes=args.gpu_mb * 2**20 if args.gpu_mb else None, turn=args.turn,
                     ram_reserve=args.ram_reserve_mb * 2**20 if args.ram_reserve_mb is not None else None)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_bench(args):
    import torch
    from . import bench
    from .engine import DTYPES
    from .model import Transformer
    from .sysinfo import print_benchmark_warnings
    print_benchmark_warnings()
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
    from .tokenizer import Tokenizer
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
    """Step 66: 4-bit weights (Step 62's weighted search, calibrated on the repo's docs) saved next to the model."""
    import time

    import torch
    from . import q4file
    from .engine import DTYPES
    from .model import Transformer
    from .quantize4 import calibration_ids
    from .tokenizer import Tokenizer
    t0 = time.time()
    model = Transformer.load(args.model, dtype=DTYPES[args.dtype], device=args.device, max_seq=args.window,
                             kv_cache_mb=256)
    ids = calibration_ids(Tokenizer(args.model), args.calib_tokens) if args.method != "rtn" else None
    print(f"quantizing {Path(args.model).name} on {args.device}: method {args.method}, groups of {args.group}, "
          f"lm_head {'4-bit' if args.lm_head else 'kept'}, {len(ids or [])} calibration tokens ...", file=sys.stderr)
    model.to_4bit(args.group, lm_head=args.lm_head, method=args.method, calib_ids=ids)
    path = q4file.save(model, args.model, args.out, calib_tokens=len(ids or []))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f} s", file=sys.stderr)
    if args.device == "cuda":
        torch.cuda.empty_cache()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("chat", help="interactive chat")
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

    p = sub.add_parser("quantize", help="make 4-bit weights for --quant q4 (Step 66)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="cpu", help="cpu or cuda (much faster)")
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
    p.add_argument("--text", default=str(ROOT / "data/eval.txt"))
    p.add_argument("--dtype", default="float32")
    p.add_argument("--quant", default="auto", help="comma list, e.g. none,int8 (gguf files: gguf)")
    p.add_argument("--prefill", default="auto", help="comma list, e.g. w8a16,w8a8 (int8 only)")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=cmd_ppl)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
