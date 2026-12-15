"""Step 56: the paged decode-attention kernel vs plain PyTorch.

On a machine with a GPU it runs the real kernel; without one it runs the same kernel in Triton's
interpreter on the CPU (exact, slow), so the kernel can be checked for free on the laptop.
"""

import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")   # must be set before the kernel is defined
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.gpu_attention import paged_decode_attention, reference  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BS = 16


def make_case(lens, H, KVH, D, dtype, layers=3, layer=1, seed=0, big=8.0):
    """A pool with more blocks than needed, each user's blocks scattered at random in it."""
    g = torch.Generator().manual_seed(seed)
    need = [-(-n // BS) for n in lens]
    n_blocks = sum(need) + 7
    k_pool = torch.randn(n_blocks, layers, BS, KVH, D, generator=g).to(dtype)
    v_pool = torch.randn(n_blocks, layers, BS, KVH, D, generator=g).to(dtype)
    perm = torch.randperm(n_blocks, generator=g)
    tables = torch.zeros(len(lens), max(need), dtype=torch.int32)
    used = 0
    for b, c in enumerate(need):
        tables[b, :c] = perm[used:used + c].int()
        used += c
    # Queries with some large scores, as in Qwen2.5 (Step 55): scale up a few heads.
    q = torch.randn(len(lens), H, D, generator=g)
    q[:, 0] *= big
    q = q.to(dtype)
    to = lambda t: t.to(DEV)
    return to(q), to(k_pool), to(v_pool), layer, to(tables), to(torch.tensor(lens, dtype=torch.int32))


def check(lens, H, KVH, D, dtype, bar, big=8.0):
    """Kernel and PyTorch's float32 reference are both measured against the exact answer (float64
    from the same inputs).
    float32: on a GPU the kernel's error grows with the size of the scores (Step 56: 7e-7, 4.7e-6,
    1.1e-5 with the big head x1, x4, x8; rounding of long q.k sums, not a bug, which would give ~0.1),
    so the bar is 2e-6 per unit of that scale. 16-bit: `bar`."""
    q, kp, vp, layer, tables, lens_t = make_case(lens, H, KVH, D, dtype, big=big)
    scale = D ** -0.5
    got = paged_decode_attention(q, kp, vp, layer, tables, lens_t, scale).double()
    exact = reference(q, kp, vp, layer, tables, lens_t, scale, acc=torch.float64)
    torch32 = reference(q, kp, vp, layer, tables, lens_t, scale).double()
    if dtype == torch.float32:
        bar = 2e-6 * max(1.0, big)
    else:
        exact = exact.to(dtype).double()     # the best a 16-bit output can be
    err = (got - exact).abs().max().item()
    err_torch = (torch32 - exact).abs().max().item()
    name = str(dtype).removeprefix("torch.")
    print(f"  lens {lens} heads {H}/{KVH} {name}, big head x{big:g}: kernel error {err:.2e} "
          f"(bar {bar:.1e}); PyTorch float32 error {err_torch:.2e}")
    assert err < bar, err


def test_error_grows_with_score_size():
    # Step 56's finding, kept as a test: the same long case with the big head x1, x4.
    check([1000, 3, 257], 12, 2, 128, torch.float32, None, big=1.0)
    check([1000, 3, 257], 12, 2, 128, torch.float32, None, big=4.0)


def test_lengths_float32():
    check([1, 15, 16, 17, 100], 12, 2, 128, torch.float32, None)


def test_long_and_mixed_float32():
    check([1000, 3, 257], 12, 2, 128, torch.float32, None)


def test_other_head_counts():
    check([40, 9], 14, 2, 64, torch.float32, None)    # G = 7
    check([33], 16, 16, 64, torch.float32, None)      # no GQA: G = 1


def test_float16():
    # The 16-bit branch of the kernel (16-bit products, float32 sums and softmax).
    check([1, 17, 100, 1000], 12, 2, 128, torch.float16, 1e-2)


def test_bfloat16():
    if DEV == "cpu":
        # Triton 3.3's interpreter gets tl.dot wrong for bf16 inputs (a 16x16 bf16 matmul comes out
        # ~1e10 off, while bf16 loads/stores are fine), so bf16 is checked on the GPU only;
        # test_float16 covers the same code path here.
        print("  skipped in the interpreter (its bf16 tl.dot is broken); runs on the GPU")
        return
    check([1, 17, 100, 1000], 12, 2, 128, torch.bfloat16, 1e-2)


def test_rejects_bad_input():
    q, kp, vp, layer, tables, lens_t = make_case([5], 12, 2, 128, torch.float32)
    for bad in (dict(tables=tables.long()), dict(lens=lens_t.long()), dict(q=q[..., :64])):
        args = dict(q=q, k_pool=kp, v_pool=vp, layer=layer, tables=tables, lens=lens_t, scale=1.0)
        args.update(bad)
        try:
            paged_decode_attention(**args)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad input {list(bad)}")


def test_model_decode_matches_reference_path():
    """In the model: decode steps of 3 users with the kernel vs the Step 55 per-user PyTorch path,
    starting from the same caches (the second set shares their blocks: copy-on-write)."""
    path = Path(os.environ.get("SMOLLM", Path(__file__).resolve().parent.parent / "models/SmolLM2-135M-Instruct"))
    if not path.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from engine.model import Transformer
    m = Transformer.load(path, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    prompts = [list(range(10, 10 + n)) for n in (5, 16, 23)]
    caches, ref_caches, nxt = [], [], []
    for p in prompts:
        c = m.new_cache()
        nxt.append(int(m.forward(torch.tensor(p), c, 0)[0].argmax()))
        caches.append(c)
        ref_caches.append(c.copy_prefix(len(p), m.max_seq))
    pos, worst = [len(p) for p in prompts], 0.0
    for _ in range(12):   # crosses the block boundary at 16 and 32
        m.attention_kernel = "on"
        got = m.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, caches, pos)])
        m.attention_kernel = "off"
        want = m.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, ref_caches, pos)])
        worst = max(worst, (got - want).abs().max().item())
        assert (got.argmax(-1) == want.argmax(-1)).all()
        nxt, pos = [int(x) for x in want.argmax(-1)], [s + 1 for s in pos]
    m.attention_kernel = "auto"
    print(f"  3 users x 12 decode steps: max |logit diff| {worst:.2e} (bar 1e-3), same tokens")
    assert worst < 1e-3


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
