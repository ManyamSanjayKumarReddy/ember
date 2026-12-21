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
from engine.gpu_attention import (paged_decode_attention, paged_prefill_attention, prefill_tiles,  # noqa: E402
                                  reference)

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



def _bar(dtype, big):
    return 2e-6 * max(1.0, big) if dtype == torch.float32 else 1e-2


def _err(got, exact, dtype):
    """float32: largest absolute error. bf16: largest error relative to max(1, |exact|), so the 1e-2 bar allows one
    bf16 step at any size (an output in [2, 4) that rounds the other way is off by 2^-6 = 0.0156: seen on the L4 in
    Step 68 for the 300-row tiled case; a flat 1e-2 only allowed half a step there)."""
    d = (got - exact).abs()
    return (d if dtype == torch.float32 else d / exact.abs().clamp(min=1.0)).max().item()


def test_splits():
    """Step 68: the positions split over S programs per (row, KV head), merged by _combine: every S against float64,
    lengths where some shares are empty (1, 15 with S = 16) and long ones (3,000)."""
    dtypes = [torch.float32] + ([torch.bfloat16] if DEV == "cuda" else [])
    for dtype in dtypes:
        q, kp, vp, layer, tables, lens_t = make_case([1, 15, 300, 3000], 12, 2, 128, dtype)
        exact = reference(q, kp, vp, layer, tables, lens_t, 128 ** -0.5, acc=torch.float64)
        if dtype != torch.float32:
            exact = exact.to(dtype).double()
        for S, nb in ((1, 1), (2, 1), (4, 1), (16, 1), (1, 4), (4, 2), (16, 4)):     # Step 83: nb blocks per step
            got = paged_decode_attention(q, kp, vp, layer, tables, lens_t, 128 ** -0.5, splits=S, nb=nb).double()
            err = _err(got, exact, dtype)
            print(f"  {str(dtype).removeprefix('torch.')} S={S:2d} nb={nb}: max |err| {err:.2e} "
                  f"(bar {_bar(dtype, 8.0):.1e})")
            assert err <= _bar(dtype, 8.0), (S, nb, err)


def prefill_case(seqs, H, KVH, D, dtype, seed=1):
    """Rows for prompt chunks: seqs = [(start, T), ...]; each sequence's rows share its block table, lengths
    start+1..start+T (the causal mask). Returns q, pools, layer, per-row tables and lens, tiles."""
    lens = []
    for start, T in seqs:
        lens += [start + T] * T                  # make_case sizes each sequence's table by its full length
    q, kp, vp, layer, tables, _ = make_case(lens, H, KVH, D, dtype, seed=seed)
    r, row_lens = 0, []
    for start, T in seqs:
        tables[r:r + T] = tables[r]              # one table per sequence
        row_lens += list(range(start + 1, start + T + 1))
        r += T
    tiles = torch.tensor(prefill_tiles([T for _, T in seqs], G=H // KVH) + [(0, 0)] * 3, dtype=torch.int32).to(DEV)
    return q, kp, vp, layer, tables, torch.tensor(row_lens, dtype=torch.int32).to(DEV), tiles


def test_prefill_tiled():
    """Step 68: the tiled prompt kernel against float64, per row: one sequence from 0, one from 37 (a chunk after a
    prefix), a 1-row "decode" tile, GQA 6:1, 7:1 and none; three empty tiles (graph padding) do nothing."""
    import engine.gpu_attention as ga
    dtypes = [torch.float32] + ([torch.bfloat16] if DEV == "cuda" else [])
    cases = [([(0, 300 if DEV == "cuda" else 40), (37, 21), (90, 1)], 12, 2, 128),
             ([(5, 19)], 14, 2, 64), ([(0, 17)], 16, 16, 64)]
    # Step 68b: tile rows and positions per step of the loop: Step 68's (16 = one pool block), the L4 sweep's two
    # winners (16, 64 is the default) and 8 x 64. (16 x 128 needs 128 KB of shared memory in float32: over the L4's 99.)
    shapes = [(8, 16), (8, 64), (16, 32), (16, 64)] if DEV == "cuda" else [(8, 16), (16, 64)]
    saved = ga.PREFILL_TM, ga.PREFILL_BN, ga.PREFILL_PACK
    ga.PREFILL_PACK = False                      # Step 68's layout (Step 87's packed one: test_prefill_fa2_switches)
    for (ga.PREFILL_TM, ga.PREFILL_BN), dtype, (seqs, H, KVH, D) in (
            (sh, dt, c) for sh in shapes for dt in dtypes for c in cases):
        print(f"  TM {ga.PREFILL_TM:2d} BN {ga.PREFILL_BN:3d}:", end="")
        q, kp, vp, layer, tables, lens_t, tiles = prefill_case(seqs, H, KVH, D, dtype)
        got = paged_prefill_attention(q, kp, vp, layer, tables, lens_t, tiles, D ** -0.5).double()
        exact = reference(q, kp, vp, layer, tables, lens_t, D ** -0.5, acc=torch.float64)
        if dtype != torch.float32:
            exact = exact.to(dtype).double()
        err = _err(got, exact, dtype)
        print(f" {str(dtype).removeprefix('torch.')} seqs {seqs} H {H}/{KVH} D {D}: max |err| {err:.2e} "
              f"(bar {_bar(dtype, 8.0):.1e})")
        assert err <= _bar(dtype, 8.0), err
    ga.PREFILL_TM, ga.PREFILL_BN, ga.PREFILL_PACK = saved


def test_prefill_fa2_switches():
    """Step 87: the prompt kernel with packed (row, head) slots, unmasked steps below the diagonal and exp2, each
    alone and together, against float64 (same cases as test_prefill_tiled, prompts long enough for unmasked steps)."""
    import engine.gpu_attention as ga
    dtypes = [torch.float32] + ([torch.bfloat16] if DEV == "cuda" else [])
    cases = [([(0, 300 if DEV == "cuda" else 40), (37, 21), (90, 1), (200, 70)], 12, 2, 128),
             ([(5, 19), (150, 33)], 14, 2, 64), ([(0, 17), (64, 40)], 16, 16, 64)]
    saved = (ga.PREFILL_M, ga.PREFILL_BN, ga.PREFILL_PACK, ga.PREFILL_SPLIT, ga.PREFILL_EXP2)
    sw = [(True, False, False), (False, True, False), (False, False, True), (True, True, True)]
    sizes = [(128, 64), (64, 32)] if DEV == "cuda" else [(64, 32)]
    for (ga.PREFILL_PACK, ga.PREFILL_SPLIT, ga.PREFILL_EXP2), (ga.PREFILL_M, ga.PREFILL_BN), dtype, (seqs, H, KVH, D) \
            in ((a, b, c, d) for a in sw for b in sizes for c in dtypes for d in cases):
        if ga.PREFILL_PACK and H // KVH > ga.PREFILL_M:
            continue
        if dtype == torch.float32 and ga.PREFILL_M * D > 128 * 64:    # float32 shared memory on the L4
            continue
        q, kp, vp, layer, tables, lens_t, tiles = prefill_case(seqs, H, KVH, D, dtype)
        got = paged_prefill_attention(q, kp, vp, layer, tables, lens_t, tiles, D ** -0.5).double()
        exact = reference(q, kp, vp, layer, tables, lens_t, D ** -0.5, acc=torch.float64)
        if dtype != torch.float32:
            exact = exact.to(dtype).double()
        err = _err(got, exact, dtype)
        print(f"  pack {ga.PREFILL_PACK:d} split {ga.PREFILL_SPLIT:d} exp2 {ga.PREFILL_EXP2:d} M {ga.PREFILL_M} "
              f"BN {ga.PREFILL_BN} {str(dtype).removeprefix('torch.')} H {H}/{KVH} D {D}: max |err| {err:.2e}")
        assert err <= _bar(dtype, 8.0), err
    (ga.PREFILL_M, ga.PREFILL_BN, ga.PREFILL_PACK, ga.PREFILL_SPLIT, ga.PREFILL_EXP2) = saved


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
