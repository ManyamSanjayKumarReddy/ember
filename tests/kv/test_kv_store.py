"""Step 92: cached conversations go to RAM when they leave the device, and come back unchanged.

Run:  python tests/kv/test_kv_store.py
"""
import os
import random
import sys
from pathlib import Path

from types import SimpleNamespace

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.model.config import ModelConfig  # noqa: E402,F401
from ember.engine.engine import Engine  # noqa: E402
from ember.kv.store import KVStore  # noqa: E402
from ember.kv.blocks import BLOCK_SIZE, BlockPool, KVCache  # noqa: E402
from ember.engine.sampler import SamplingParams  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PATH = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))


class _Cfg:
    n_kv_layers, n_kv_heads, head_dim = 2, 1, 4


def _value(tokens):
    """A number that depends on every token up to a position, as real keys do."""
    h = 7
    for t in tokens:
        h = (h * 31 + t + 1) % 1_000_003
    return float(h)


def test_random_conversations_keep_their_bytes():
    """Thousands of saves and restores between a small pool and a small store, with shared starts, partly filled last
    blocks and sleeps: whatever is reused must hold exactly what was written for those tokens."""
    rng = random.Random(0)
    from ember.kv.prefix_cache import PrefixCache

    class Model:
        cfg = SimpleNamespace(hybrid=False)
        def __init__(self):
            self.pool = BlockPool(_Cfg, 24, torch.float32, DEV)

        def kv_pool(self):
            return self.pool

        def new_cache(self, n=None):
            return KVCache(self.pool, n or 1000)
    m = Model()
    pc = PrefixCache(m, 12 * m.pool.block_bytes(), 40 * m.pool.block_bytes())
    chats, reused_total, moved = [[1, 2, 3]], 0, 0
    for step in range(1500):
        base = rng.choice(chats[-12:])
        prompt = base[:rng.randint(1, len(base))] if rng.random() < 0.3 else list(base)
        prompt += [rng.randint(0, 5) for _ in range(rng.randint(1, 40))]
        prompt = prompt[-1:] + prompt[1:] if rng.random() < 0.05 else prompt
        prompt = prompt[:BLOCK_SIZE * 9 + rng.randint(1, 15)]
        cache, n = pc.acquire(prompt, len(prompt))
        got = [cache.pool.k[cache.blocks[p // BLOCK_SIZE], 1, p % BLOCK_SIZE, 0, 0] for p in range(n)]
        want = [_value(prompt[:p + 1]) for p in range(n)]
        assert not n or torch.stack(got).tolist() == want, step
        got = [cache.pool.v[cache.blocks[p // BLOCK_SIZE], 0, p % BLOCK_SIZE, 0, 3] for p in range(n)]
        assert not n or torch.stack(got).tolist() == [-w for w in want], step
        cache.prepare_write(n, len(prompt))
        for p in range(n, len(prompt)):
            x = _value(prompt[:p + 1])
            cache.pool.k[cache.blocks[p // BLOCK_SIZE], :, p % BLOCK_SIZE] = x
            cache.pool.v[cache.blocks[p // BLOCK_SIZE], :, p % BLOCK_SIZE] = -x
        cache.length = len(prompt)
        pc.release(cache, prompt)
        pc.trim()
        chats.append(prompt)
        reused_total += n
        if rng.random() < 0.05:                                # sleep: the pool's contents are gone
            pc.put_away()
            assert m.pool.n_free == 24 and not m.pool.meta
            if DEV == "cuda":
                torch.cuda.synchronize()
            m.pool.k.fill_(float("nan"))
            m.pool.v.fill_(float("nan"))
    s = pc.store
    assert s.restored > 200 and s.saved > 500, (s.saved, s.restored)
    assert not any(m.pool.refs) and not any(s.host.refs)       # nothing leaked
    print(f"  1500 conversations, {reused_total} tokens reused, {s.saved} blocks saved, {s.restored} restored")


def _turns(e, convo, sleep_between):
    """Three turns of a chat; (texts, reused tokens per turn)."""
    out, reused, history = [], [], list(convo)
    for turn in range(3):
        history += [100 + turn, 200 + turn, 300 + turn] * 5
        seq = e.new_sequence(list(history), SamplingParams(temperature=0, max_tokens=10, ignore_eos=True))
        e.submit(seq)
        while not seq.done:
            e.step()
        out.append(list(seq.history[len(history):]))
        reused.append(seq.stats.cached_tokens)
        history = list(seq.history)
        if sleep_between:
            e.sleep()
    return out, reused


def test_next_turn_after_sleep():
    if not PATH.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    e = Engine(PATH, device=DEV, quant="none", max_batch=4, kv_cache_mb=64, sleepable=True)
    a, b = list(range(10, 210)), list(range(500, 620))
    want = _turns(e, a, False), _turns(e, b, False)
    e.prefix_cache.clear()
    assert e.prefix_cache.store.n_cached() == 0
    got = _turns(e, a, True), _turns(e, b, True)
    assert got == want, (got, want)
    assert want[0][1][1] > 200                                 # the second turn did reuse the first
    before = e.prefix_cache.store.restored
    _turns(e, a, False)                                        # only a's blocks return: b stays in RAM
    n = e.prefix_cache.store.restored - before
    assert 0 < n < e.prefix_cache.store.n_cached(), n
    print(f"  reused tokens per turn, with and without sleeping: {got[0][1]}")


def test_spill_while_awake():
    """A pool too small for all chats: without the store old chats are read again, with it they come back."""
    if not PATH.exists():
        return
    chats = [list(range(10 + 300 * i, 210 + 300 * i)) for i in range(6)]
    res = {}
    for ram in (0, 256):
        # SmolLM2: 0.7 MB per block in float32 -> room for ~2 of the 6 chats
        e = Engine(PATH, device=DEV, quant="none", max_batch=4, kv_cache_mb=24, kv_ram_mb=ram)
        texts, reused = [], 0
        for _ in range(2):
            for c in chats:
                seq = e.new_sequence(list(c), SamplingParams(temperature=0, max_tokens=6, ignore_eos=True))
                e.submit(seq)
                while not seq.done:
                    e.step()
                texts.append(list(seq.history))
                reused += seq.stats.cached_tokens
        res[ram] = texts, reused
        assert texts[:6] == texts[6:], ram
    assert res[0][0] == res[256][0]
    assert res[256][1] >= 6 * 199 > res[0][1], (res[0][1], res[256][1])
    print(f"  tokens reused on the second visit: {res[0][1]} without RAM, {res[256][1]} with it")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
