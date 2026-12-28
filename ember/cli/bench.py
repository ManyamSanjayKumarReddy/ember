"""Benchmarking: measure prefill and decode speed reproducibly.

We call the model directly (not Engine.generate) so that stop tokens can't end
a run early, and use fixed random token IDs so every run does identical work.

On a GPU (2026-12-16) every timing waits for the GPU to finish (`_sync`), and decode
goes through forward_batch, the CUDA graph path the server uses, so the numbers
match gpu/check_*.py.
"""

from __future__ import annotations

import statistics
import time

import torch

from ..model.transformer import Transformer


def _sync(model: Transformer):
    """GPU work runs asynchronously: wait for it before reading the clock."""
    if model.device.type == "cuda":
        torch.cuda.synchronize()


def _prefill(model: Transformer, tokens: torch.Tensor, chunk: int):
    cache = model.new_cache(len(tokens) + 1)
    _sync(model)
    t = time.perf_counter()
    for s in range(0, len(tokens), chunk):
        model.forward(tokens[s:s + chunk], cache, start=s)
    _sync(model)
    return time.perf_counter() - t


def _decode(model: Transformer, n_tokens: int, context: int, batched: bool | None = None):
    """batched (default: on a GPU): one-user forward_batch steps, as the server decodes (CUDA graphs)."""
    if batched is None:
        batched = model.device.type == "cuda"
    cache = model.new_cache(context + n_tokens + 1)
    model.forward(torch.randint(0, model.cfg.vocab_size, (context,)), cache, start=0)
    tok = torch.tensor([0])
    if batched:                                       # warm-up: records this batch size's graph
        model.forward_batch([(tok, cache, cache.length)])
    _sync(model)
    t = time.perf_counter()
    for _ in range(n_tokens):
        if batched:
            logits = model.forward_batch([(tok, cache, cache.length)])
            tok = torch.tensor([int(logits[0].argmax())])
        else:
            logits = model.forward(tok, cache, start=cache.length)
            tok = logits[-1].argmax().view(1)
    _sync(model)
    return time.perf_counter() - t


def _decode_batch(model: Transformer, batch: int, n_steps: int, context: int):
    """B sequences decoding together: one forward_batch per step."""
    g = torch.Generator().manual_seed(batch)
    caches = [model.new_cache(context + n_steps + 1) for _ in range(batch)]
    for c in caches:
        model.forward(torch.randint(0, model.cfg.vocab_size, (context,), generator=g), c, start=0)
    toks = [torch.tensor([i]) for i in range(batch)]
    _sync(model)
    t = time.perf_counter()
    for _ in range(n_steps):
        # The next tokens are picked where the logits are, as the server does since Step 71 (until Step 74 the bench
        # copied all of them to the host: 39 MB per step at 64 users, and took the argmax on the CPU).
        logits = model.forward_batch([(tok, c, c.length) for tok, c in zip(toks, caches)], on_device=True)
        toks = [[i] for i in logits.argmax(-1).tolist()]
    _sync(model)
    return time.perf_counter() - t


def run_batch(model: Transformer, batches=(1, 2, 4, 8), n_steps=32, repeats=2, log=print):
    _decode_batch(model, 1, 4, 16)                      # warm-up
    log("  | users | ms per step | total tok/s | per-user tok/s |")
    log("  |---|---|---|---|")
    out = {}
    for b in batches:
        secs = min(_decode_batch(model, b, n_steps, 32) for _ in range(repeats))
        step_ms = secs / n_steps * 1000
        out[b] = b * n_steps / secs
        log(f"  | {b} | {step_ms:.1f} | {out[b]:.1f} | {n_steps / secs:.1f} |")
    return out


def run(model: Transformer, prompt_lens=(128, 512, 1024), gen_tokens=128,
        repeats=3, chunk=256, log=print) -> dict:
    gen = torch.Generator().manual_seed(0)
    results: dict = {"prefill": {}, "decode": {}}

    # Warm-up: the first calls allocate memory and pick kernels; don't time them.
    _decode(model, 4, 16)

    for n in prompt_lens:
        if n >= model.max_seq:
            continue
        tokens = torch.randint(0, model.cfg.vocab_size, (n,), generator=gen)
        secs = statistics.median(_prefill(model, tokens, chunk) for _ in range(repeats))
        results["prefill"][n] = n / secs
        log(f"  prefill {n:>5} tokens: {n / secs:8.1f} tok/s   ({secs * 1000:7.0f} ms)")

    secs = statistics.median(_decode(model, gen_tokens, 32) for _ in range(repeats))
    results["decode"] = gen_tokens / secs
    log(f"  decode  {gen_tokens:>5} tokens: {gen_tokens / secs:8.1f} tok/s   "
        f"({secs / gen_tokens * 1000:6.1f} ms/token)")

    gb = model.weight_bytes() / 1e9
    results["weights_gb"] = gb
    # Every decoded token reads every weight once: effective memory bandwidth.
    results["effective_gbps"] = gb * gen_tokens / secs
    log(f"  weights {gb:.2f} GB -> effective bandwidth during decode: "
        f"{results['effective_gbps']:.1f} GB/s")
    return results
