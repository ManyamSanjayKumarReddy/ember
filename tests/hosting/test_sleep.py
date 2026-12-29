"""Step 91: a model leaves the device and comes back at the same addresses.

On the laptop the weights' RAM is given back while asleep and a file stands behind the same addresses (Step 95). On a GPU the memory is really given back, and the CUDA graphs recorded
before sleeping are replayed after it.

Run:  python tests/hosting/test_sleep.py
"""
import os
import sys
import time
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.gpu import q4_marlin  # noqa: E402
from ember.engine.engine import Engine  # noqa: E402
from ember.gpu.memory import Arena  # noqa: E402
from ember.engine.sampler import SamplingParams  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PATH = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
GREEDY = dict(temperature=0, max_tokens=12, ignore_eos=True)


def _engine(**kw):
    return Engine(PATH, device=DEV, quant="none", max_batch=4, kv_cache_mb=64, sleepable=True, **kw)


def _run(e, prompts):
    seqs = [e.new_sequence(p, SamplingParams(**GREEDY)) for p in prompts]
    for s in seqs:
        e.submit(s)
    while not all(s.done for s in seqs):
        e.step()
    return [list(s.history) for s in seqs]


def _in_ram(arena):
    """CPU: bytes of the arena this process has in RAM."""
    at, total, on = arena.bytes.data_ptr(), 0, False
    for line in open("/proc/self/smaps"):
        x = line.split()
        if "-" in x[0] and not x[0].endswith(":"):
            a, b = (int(v, 16) for v in x[0].split("-"))
            on = a < at + arena.used and b > at           # what follows may be merged with a neighbour
        elif on and x[0] == "Rss:":
            total += int(x[1]) * 1024
    return total


def test_arena():
    a = Arena(3 * 2**20, DEV)
    x = a.place(torch.arange(1000, device=DEV))
    y = a.place(torch.full((300_000,), 1.5, device=DEV))
    ptrs = x.data_ptr(), y.data_ptr()
    for _ in range(3):
        a.unmap()
        assert a.mapped_bytes == 0
        a.map()
        x.copy_(torch.arange(1000))
        y.fill_(2.5)
        assert (x.data_ptr(), y.data_ptr()) == ptrs
        assert int(x.sum()) == 499_500 and float(y.sum()) == 750_000
    try:
        a.empty((2**29,), torch.uint8)
        raise AssertionError("placed more than the capacity")
    except RuntimeError:
        pass


def test_shuffle_kernel():
    """The one-pass Triton kernel writes exactly what the PyTorch shuffle does."""
    for N, K in ((32, 32), (64, 1536), (96, 544)):
        q = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=DEV)
        assert torch.equal(q4_marlin.shuffle_q(q), q4_marlin._shuffle_torch(q)), (N, K)


def test_same_text_after_waking():
    if not PATH.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    e = _engine()
    assert e.model.lm_head is e.model.embed                    # SmolLM2 ties them: still one matrix
    prompts = [list(range(10 + u, 10 + u + n)) for u, n in enumerate((5, 40, 17))]
    want = _run(e, prompts)
    before = e.model.sleeper.base.bytes[:e.model.sleeper.base.used].cpu().clone()
    for _ in range(2):
        e.sleep()
        assert e.asleep and not e.step()                       # nothing to do: stays asleep
        if DEV == "cpu":
            assert _in_ram(e.model.sleeper.base) == 0          # really gone
        assert _run(e, prompts) == want                        # the request itself wakes it
        assert not e.asleep
        assert torch.equal(e.model.sleeper.base.bytes[:e.model.sleeper.base.used].cpu(), before)


def test_leftovers_go_back_first():
    """Step 129: loading leaves freed memory with PyTorch (a 7B in 16 bits: 7 GB). It must be the GPU's again before an arena asks for its own."""
    if DEV != "cuda":
        return
    from ember.hosting import sleep
    kept, real = [], sleep.Arena

    def arena(*args):
        before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        kept.append(before - torch.cuda.memory_reserved())
        return real(*args)
    sleep.Arena = arena
    try:
        _engine()
    finally:
        sleep.Arena = real
    assert kept[0] == 0, f"{kept[0] / 2**20:.0f} MB were still with PyTorch"


def test_refuses_while_running():
    if not PATH.exists():
        return
    e = _engine()
    e.submit(e.new_sequence([10, 11, 12], SamplingParams(**GREEDY)))
    e.step()
    try:
        e.sleep()
        raise AssertionError("slept with a request running")
    except RuntimeError as err:
        assert "running" in str(err)


def test_q4_layouts_rebuilt():
    """GPU only: every derived 4-bit layout is bit-identical after waking, and no graph is recorded again."""
    if DEV != "cuda" or not PATH.exists():
        print("  skipped: needs a GPU")
        return
    from ember.gpu import q4 as gpu_q4
    from ember.model.transformer import Transformer
    m = Transformer.load(PATH, dtype=torch.bfloat16, device="cuda", kv_cache_mb=64)
    m.to_4bit(method="rtn")
    m.make_sleepable()
    ws = [w for L in m.layers for w in vars(L).values() if isinstance(w, gpu_q4.Q4Weight)]
    with torch.inference_mode():                               # as during the engine's steps
        n = sum(w.tiny_ready() for w in ws), sum(w.marlin_ready() for w in ws)
    assert max(n) > 0, n
    s = m.sleeper
    want = s.derived.bytes[:s.derived.used].cpu().clone()
    s.sleep()
    s.wake()
    assert torch.equal(s.derived.bytes[:s.derived.used].cpu(), want)
    print(f"  tinygemm / CUDA-kernel layouts rebuilt: {n}")


def _bytes(e):
    b = e.model.sleeper.base
    return b.bytes[:b.used].cpu().clone()


def test_deep_sleep():
    """Weights and conversations go through files; every kind of weight; then a failing disk."""
    if not PATH.exists():
        return
    from ember.hosting import host_memory
    kinds = [(PATH, "none")]
    if DEV == "cpu":
        gguf = ROOT / "models/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        kinds += [(PATH, "int8")] + ([(gguf, "auto")] if gguf.exists() else [])
    long = list(range(100, 400))
    for path, quant in kinds:
        plain = Engine(path, device=DEV, quant=quant, max_batch=4, kv_cache_mb=128)
        first = _run(plain, [long])
        del plain
        e = Engine(path, device=DEV, quant=quant, max_batch=4, kv_cache_mb=128, sleepable=True, kv_ram_mb=128)
        assert _run(e, [long]) == first                        # moving the weights changed nothing
        want, before, store = _run(e, [long]), _bytes(e), e.prefix_cache.store
        for i in range(3):
            e.sleep()
            e.deepen()
            assert e.sleep_ram_bytes() == 0 and e.model.sleeper.deep
            if DEV == "cpu":
                assert _in_ram(e.model.sleeper.base) == 0
            s = e.new_sequence(long, SamplingParams(**GREEDY))
            e.submit(s)
            while not s.done:
                e.step()
            assert [list(s.history)] == want, (quant, i)
            assert s.stats.cached_tokens == len(long) - 1      # the conversation came back from its file
            assert torch.equal(_bytes(e), before)
            if i == 1 and DEV == "cuda":
                e.to_ram()
                assert e.sleep_ram_bytes() > 0
        print(f"  {path.name} {quant}: {len(before) / 2**20:.0f} MB, same text and bytes")
    if DEV == "cuda":
        e.to_ram()                                             # so that the next deep sleep needs disk space again
        e.model.sleeper.image = None
    else:
        store.to_ram()
    e.sleep()
    real, host_memory.DISK_RESERVE = host_memory.DISK_RESERVE, 2**60
    try:
        e.deepen()
        raise AssertionError("slept on a full disk")
    except OSError:
        pass
    finally:
        host_memory.DISK_RESERVE = real
    assert _run(e, [long]) == want                             # sleeps on as before, and wakes
    if DEV == "cpu":                                           # the first sleep needs the disk already
        e = _engine()
        host_memory.DISK_RESERVE = 2**60
        try:
            e.sleep()
            raise AssertionError("slept on a full disk")
        except OSError:
            assert not e.asleep
        finally:
            host_memory.DISK_RESERVE = real
        _run(e, [long])


def test_failed_read_leaves_it_asleep():
    if DEV != "cuda" or not PATH.exists():
        print("  skipped: needs a GPU")
        return
    e = _engine()
    want = _run(e, [[10, 11, 12]])
    e.sleep()
    e.deepen()
    image, real = e.model.sleeper.image, e.model.sleeper.image.read

    def broken(offset, t):
        if offset > 2**26:
            raise OSError("read error")
        real(offset, t)
    image.read = broken
    try:
        e.wake()
        raise AssertionError("woke from a broken file")
    except OSError:
        assert e.asleep
    image.read = real
    assert _run(e, [[10, 11, 12]]) == want


def test_exact_pinned_ram():
    """Step 97: a model's copy takes its own size in RAM, not the next power of two, and without RAM it is a file."""
    if DEV != "cuda" or not PATH.exists():
        print("  skipped: needs a GPU")
        return
    import gc
    from ember.hosting import sleep
    from ember.gpu.memory import pinned
    from ember.hosting.host_memory import free_ram_mb
    n, before = 1100 * 2**20, free_ram_mb()                    # PyTorch would take 2 GB
    t = pinned(n)
    t.fill_(7)
    assert t.is_pinned() and 1000 < before - free_ram_mb() < 1300, before - free_ram_mb()
    x = t[100:200].to("cuda", non_blocking=True)
    del t
    gc.collect()
    # Linux gets pinned pages back a moment later: right after `del` 230-720 MB were still missing, 2 s later 0-30 (Step 100)
    end = time.time() + 5
    while abs(before - free_ram_mb()) >= 200 and time.time() < end:
        time.sleep(0.1)
    assert int(x.sum()) == 700 and abs(before - free_ram_mb()) < 200, before - free_ram_mb()
    want = _run(_engine(), [[10, 11, 12]])
    real, sleep.START_RESERVE = sleep.START_RESERVE, 2**50
    try:
        e = _engine()
    finally:
        sleep.START_RESERVE = real
    assert e.model.sleeper.host is None
    e.sleep()
    assert e.model.sleeper.deep
    assert _run(e, [[10, 11, 12]]) == want


def test_with_a_drafter():
    """Step 110: a draft model, or a head with its tap, sleeps with its model. After it, and after deep sleep, the same text and
    the same guesses, also for a conversation that was in RAM meanwhile (with its hidden states)."""
    sys.path.insert(0, str(ROOT / "tests/speculative"))
    from test_eagle import random_head
    prompt = [list(range(100, 160)), list(range(300, 345))]
    want = _run(_engine(prefix_cache_mb=32, kv_ram_mb=32), prompt)
    for draft in (str(PATH), random_head(576, 49152), random_head(576, 49152, parallel=True)):
        e = _engine(prefix_cache_mb=32, kv_ram_mb=32, draft=draft)
        e.adaptive, e.spec_k = False, 3
        made, real = [], e.drafter.propose

        def propose(seqs, ks):
            out = real(seqs, ks)
            made.append([list(g) for g in out])
            return out
        e.drafter.propose = propose
        first, seen = _run(e, prompt), []
        for deep in (False, True):
            again = _run(e, prompt)                     # starts from the cached prompt
            seen.append(list(made))
            assert again == first == want
            pool = e.drafter.model.kv_pool()
            assert pool.n_blocks <= e.model.kv_pool().n_blocks + 1 and len(e.model.sleeper.kvs) == 2
            e.sleep()
            if deep:
                e.deepen()
            restored = e.prefix_cache.store.restored
            made.clear()
            after = _run(e, prompt)
            assert e.prefix_cache.store.restored > restored, "the conversation did not come back from RAM"
            assert after == want and made == seen[-1][-len(made):], "other guesses after waking"
            made.clear()
        print(f"  {Path(draft).name}: the same text and {sum(len(g) for r in seen[0] for g in r)} guesses after sleep and deep sleep; "
              f"{e.model.sleeper.device_bytes() / 1e6:.0f} MB")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
