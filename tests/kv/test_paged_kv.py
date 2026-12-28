"""Paged KV cache tests (BUILD_LOG Steps 52-53).

- blocks are taken as a cache grows and all come back when it is dropped
- a shared block is copied before a write (copy-on-write): the other sharer's keys don't change,
  and the writer gets the same logits as with a fresh cache
- a tiny pool: the engine admits only as many requests as fit, the rest wait, all finish with the
  same text as alone, and every block comes back
- a request bigger than the whole pool is refused when submitted

Run:  python tests/kv/test_paged_kv.py
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember import Engine, SamplingParams  # noqa: E402
from ember.kv.blocks import BLOCK_SIZE  # noqa: E402
from ember.model.transformer import Transformer  # noqa: E402
from ember.model.tokenizer import Tokenizer  # noqa: E402

MODEL = os.environ.get("MODEL", str(ROOT / "models/SmolLM2-135M-Instruct"))
TEXT = next(p for p in (ROOT / "data/eval.txt", ROOT / "docs/concepts.md") if p.exists()).read_text()


def model():
    # int8 W8A16: decode steps run in the Rust layers, prompt chunks in PyTorch: both paths are used.
    m = Transformer.load(MODEL, quant="int8", max_seq=512, prefill="w8a16", kv_cache_mb=64)
    ids = torch.tensor(Tokenizer(MODEL).encode(TEXT[:4000], add_special_tokens=False)[:300])
    return m, ids


def feed(m, cache, ids, start, chunk=None):
    """Prompt chunk then one token at a time; returns the logits of every step after the chunk."""
    chunk = chunk or len(ids)
    m.forward(ids[start:start + chunk], cache, start)
    return torch.cat([m.forward(ids[i:i + 1], cache, i) for i in range(start + chunk, len(ids))])


def test_blocks_come_back():
    m, ids = model()
    pool = m.kv_pool()
    free0 = pool.n_free
    caches = [m.new_cache() for _ in range(3)]
    assert pool.n_free == free0, "an empty cache must not take blocks"
    for i, c in enumerate(caches):
        feed(m, c, ids[:37 + 20 * i], 0, chunk=30)
    used = free0 - pool.n_free
    want = sum(-(-(37 + 20 * i) // BLOCK_SIZE) for i in range(3))
    print(f"  3 caches of 37/57/77 positions hold {used} blocks (expected {want})")
    assert used == want
    del caches, c
    assert pool.n_free == free0, f"{free0 - pool.n_free} blocks leaked"


def test_copy_on_write():
    m, ids = model()
    pool = m.kv_pool()
    a = m.new_cache()
    m.forward(ids[:40], a, 0)                          # A: 40 positions, blocks 0..2
    k_before = pool.k[a.blocks].clone()

    b = a.copy_prefix(20, 512)                          # B shares A's first 2 blocks (positions 0..31)
    assert b.blocks == a.blocks[:2] and all(pool.refs[x] == 2 for x in b.blocks)
    other = ids[100:140]                                 # B continues with different tokens from 20
    tail_b = torch.cat([m.forward(other[i:i + 1], b, 20 + i) for i in range(12)])

    assert torch.equal(pool.k[a.blocks], k_before), "B's writes changed A's keys"
    assert b.blocks[0] == a.blocks[0] and b.blocks[1] != a.blocks[1], "only the written block is copied"
    # The same first 20 positions computed the same way (inside a 40-token chunk, then rolled
    # back), in unshared blocks: isolates the sharing. (A 20-token chunk would differ by ~5e-5:
    # a different matmul size adds floats in another order, as with any prefix reuse.)
    fresh = m.new_cache()
    m.forward(ids[:40], fresh, 0)
    fresh.length = 20
    tail_f = torch.cat([m.forward(other[i:i + 1], fresh, 20 + i) for i in range(12)])
    print(f"  shared prefix + copy-on-write vs fresh cache: max diff {(tail_b - tail_f).abs().max():.1e}; "
          f"A's keys unchanged")
    assert torch.equal(tail_b, tail_f)


def test_tiny_pool_admission():
    qs = ["What is the capital of France?", "Write a haiku about rain.", "List three colors.",
          "Why is the sky blue?"]
    params = SamplingParams(temperature=0, max_tokens=24)
    probe = Transformer.load(MODEL, quant="int8", max_seq=512, kv_cache_mb=1)
    block_mb = probe.kv_pool().block_bytes() / 2**20
    del probe
    # Each request needs at most 4 blocks (< 64 positions); a pool of 9 fits 2 at once, not 3.
    eng = Engine(MODEL, quant="int8", prefill="w8a16", max_batch=8, prefix_cache_mb=0,
                 kv_cache_mb=int(9 * block_mb) + 1)
    pool = eng.model.kv_pool()
    prompts = [eng.tokenizer.encode_chat([{"role": "user", "content": q}]) for q in qs]
    assert all(len(p) + 24 <= 4 * BLOCK_SIZE for p in prompts), [len(p) for p in prompts]
    alone = [eng.complete([{"role": "user", "content": q}], params)[0] for q in qs]
    seqs = [eng.new_sequence(p, params) for p in prompts]
    for s in seqs:
        eng.submit(s)
    most = 0
    while eng.has_work():
        eng.step()
        most = max(most, len(eng.running))
    texts = ["".join(c.text for c in s.drain()) for s in seqs]
    print(f"  pool of {pool.n_blocks} blocks: at most {most} requests ran at once; "
          f"{sum(a == t for a, t in zip(alone, texts))}/4 same text as alone; {pool.n_free} blocks free after")
    assert most == 2 and texts == alone and pool.n_free == pool.n_blocks


def test_oversized_request_refused():
    eng = Engine(MODEL, quant="int8", prefix_cache_mb=0, kv_cache_mb=1)
    seq = eng.new_sequence(eng.tokenizer.encode("hello"), SamplingParams(max_tokens=400))
    try:
        eng.submit(seq)
    except ValueError as e:
        print(f"  refused: {e}")
    else:
        raise AssertionError("expected a ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
