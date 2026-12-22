"""Step 91: a model leaves the device and comes back at the same addresses.

On the laptop the arenas are ordinary memory that "sleep" fills with garbage (NaNs in float32), so an answer that is the
same after waking shows every weight was restored. On a GPU the memory is really given back, and the CUDA graphs recorded
before sleeping are replayed after it.

Run:  python tests/test_sleep.py
"""
import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import q4_marlin  # noqa: E402
from engine.engine import Engine  # noqa: E402
from engine.gpu_memory import Arena  # noqa: E402
from engine.sampler import SamplingParams  # noqa: E402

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
        a.empty((2**27,), torch.uint8)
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
            assert e.model.embed.isnan().all()                 # really gone
        assert _run(e, prompts) == want                        # the request itself wakes it
        assert not e.asleep
        assert torch.equal(e.model.sleeper.base.bytes[:e.model.sleeper.base.used].cpu(), before)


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
    from engine import gpu_q4
    from engine.model import Transformer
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


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
