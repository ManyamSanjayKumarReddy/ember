"""Step 82: Ember's Marlin-style 4-bit kernel (ember/kernels/q4_marlin.cu).

Laptop (no GPU): the shuffled layout decodes back (map from the PTX manual), and a NumPy model of the kernel, written
line by line from the CUDA code (its shared-memory loads, ldmatrix, the mma fragment maps, the per-group scaling,
split-K), gives the dequantised product. GPU: the real kernel against the dequantised matrix in float64, and the model.

    python tests/gpu/test_q4_marlin.py            # SMOLLM=path for the model check (GPU)
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.gpu import q4_marlin as qm  # noqa: E402

SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))


def _parts(N, K, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    qn = torch.randint(0, 16, (N, K), generator=g, dtype=torch.uint8)
    q = (qn[:, 0::2] | (qn[:, 1::2] << 4)).contiguous()
    s = (torch.rand(N, K // 32, generator=g) * 0.02 + 0.001).half()
    m = (-torch.rand(N, K // 32, generator=g) * 0.1).half()
    w = (qn.reshape(N, K // 32, 32).double() * s.double()[..., None] + m.double()[..., None]).reshape(N, K)
    return q.to(device), s.to(device), m.to(device), w.to(device)


def test_layout():
    for N, K in ((64, 128), (96, 256), (2048, 1536)):
        q, *_ = _parts(N, K)
        qn = torch.stack([q & 15, q >> 4], dim=-1).reshape(N, K).long()
        assert torch.equal(qm.unshuffle_q(qm.shuffle_q(q)), qn), (N, K)
    print("  shuffled words decode back to the nibbles (PTX B fragment map)")


# ----------------------------------------------------------------------------- the kernel, in NumPy
def _bf16(a):
    """Round float32 to bf16 (nearest even), kept in float32."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def _mma(a_regs, b_regs, d):
    """mma.m16n8k16 for one warp, from the PTX manual's fragment maps. a_regs [32 lanes, 4 regs, 2 halves],
    b_regs [32, 2, 2], d [32, 4] (added to, float32)."""
    A = np.zeros((16, 16), np.float32)
    B = np.zeros((16, 8), np.float32)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for r in range(4):
            row = g + 8 * (r % 2)
            col = 2 * t + 8 * (r // 2)
            A[row, col:col + 2] = a_regs[lane, r]
        for r in range(2):
            k = 2 * t + 8 * r
            B[k:k + 2, g] = b_regs[lane, r]
    C = A.astype(np.float64) @ B.astype(np.float64)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        d[lane, 0] += C[g, 2 * t]
        d[lane, 1] += C[g, 2 * t + 1]
        d[lane, 2] += C[g + 8, 2 * t]
        d[lane, 3] += C[g + 8, 2 * t + 1]


def _dequant(w, i):
    v = (int(w) >> (4 * i)) & 0x000F000F
    return np.array([v & 0xFFFF, v >> 16], np.float32)        # 128+q minus 128: q itself


def emulate(x, words, scales, bias, N, cfg, split):
    """The CUDA kernel step by step (one thread block at a time, warps and lanes in loops)."""
    MT, NT, _, GPC, WM, WN, FOLD = qm.CONFIGS[cfg]
    assert (WM, WN, FOLD) == (1, 4, False), "the model covers the Step 82 layout (1 x 4 warps, scale after the mma)"
    WARPS = 4
    BM, BN, KC = 16 * MT, WARPS * NT * 8, 32 * GPC
    SLICES, WPS = BN // 32, 4 // NT
    APAD = KC + 8
    M, K = x.shape
    NG, NCH = K // 32, K // KC
    per = -(-NCH // split)
    W = words.reshape(-1, 4).view(np.uint32).reshape(words.shape)        # [N/32, NG, 32, 4]
    Sp = scales.astype(np.float32)                                         # [NG, N/2, 4]
    xs = x.reshape(M, NG, 32).sum(-1, dtype=np.float32)
    out = np.zeros((M, N), np.float32)
    for nb in range(-(-N // BN)):
        for sb in range(-(-NCH // per)):
            for mb in range(-(-M // BM)):
                m0, cb, ce = mb * BM, sb * per, min(NCH, sb * per + per)
                acc = np.zeros((WARPS, 32, MT, NT, 4), np.float32)
                for c in range(cb, ce):
                    # the stage, as `load` fills it (zeros where the copy is not valid)
                    As = np.zeros((BM, APAD), np.float32)
                    rows = slice(m0, min(M, m0 + BM))
                    As[:rows.stop - m0, :KC] = x[rows, c * KC:(c + 1) * KC]
                    Ws = np.zeros((SLICES, GPC, 32, 4), np.uint32)
                    for sl in range(SLICES):
                        gs = nb * SLICES + sl
                        if gs * 32 < N:
                            Ws[sl] = W[gs, c * GPC:(c + 1) * GPC]
                    Ss = np.zeros((GPC, BN // 2, 4), np.float32)
                    for j in range(BN // 4):
                        pair = nb * (BN // 2) + 2 * j
                        if pair * 2 < N:
                            Ss[:, 2 * j:2 * j + 2] = Sp[c * GPC:(c + 1) * GPC, pair:pair + 2]
                    Xs = np.zeros((BM, GPC), np.float32)
                    Xs[:rows.stop - m0] = xs[rows, c * GPC:(c + 1) * GPC]
                    Af = As.reshape(-1)
                    for warp in range(WARPS):
                        slice_local, word_off = warp // WPS, (warp % WPS) * NT
                        if (nb * SLICES + slice_local) * 32 >= N:
                            continue
                        for gi in range(GPC):
                            tmp = np.zeros((32, MT, NT, 4), np.float32)
                            for kk in range(2):
                                a_regs = np.zeros((MT, 32, 4, 2), np.float32)
                                for a in range(MT):       # ldmatrix.x4: matrix i's row addresses from lanes 8i..8i+7
                                    addr = [(a * 16 + (L & 15)) * APAD + gi * 32 + kk * 16 + (L >> 4) * 8
                                            for L in range(32)]
                                    for lane in range(32):
                                        for i in range(4):
                                            base = addr[8 * i + lane // 4] + 2 * (lane % 4)
                                            a_regs[a, lane, i] = Af[base:base + 2]
                                for b in range(NT):
                                    b_regs = np.zeros((32, 2, 2), np.float32)
                                    for lane in range(32):
                                        w = Ws[slice_local, gi, lane, word_off + b]
                                        b_regs[lane, 0] = _dequant(w, 2 * kk)
                                        b_regs[lane, 1] = _dequant(w, 2 * kk + 1)
                                    for a in range(MT):
                                        d = tmp[:, a, b]
                                        _mma(a_regs[a], b_regs, d)
                                        tmp[:, a, b] = d
                            for lane in range(32):
                                g, t = lane >> 2, lane & 3
                                for b in range(NT):
                                    s0, s1, mm0, mm1 = Ss[gi, slice_local * 16 + (word_off + b) * 4 + t]
                                    for a in range(MT):
                                        x0, x1 = Xs[a * 16 + g, gi], Xs[a * 16 + g + 8, gi]
                                        T = tmp[lane, a, b]
                                        acc[warp, lane, a, b] += [s0 * T[0] + mm0 * x0, s1 * T[1] + mm1 * x0,
                                                                  s0 * T[2] + mm0 * x1, s1 * T[3] + mm1 * x1]
                for warp in range(WARPS):
                    slice_local, word_off = warp // WPS, (warp % WPS) * NT
                    sl = nb * SLICES + slice_local
                    if sl * 32 >= N:
                        continue
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        for a in range(MT):
                            for b in range(NT):
                                col = sl * 32 + (word_off + b) * 8 + 2 * t
                                for e, (r, cc) in enumerate(((g, 0), (g, 1), (g + 8, 0), (g + 8, 1))):
                                    row = m0 + a * 16 + r
                                    if row < M:
                                        out[row, col + cc] += acc[warp, lane, a, b, e]
    if bias is not None:
        out += bias
    return out      # (the CUDA kernel writes one slice per split and the caller adds them: same sum)


def test_emulated_kernel():
    """Every configuration, with and without split-K, a partial column block (N = 96) and partial rows."""
    N, K, M = 96, 256, 20
    q, s, m, w = _parts(N, K, seed=1)
    words = qm.shuffle_q(q).numpy()
    scales = qm.shuffle_scales(s, m).numpy()
    rng = np.random.default_rng(2)
    x = _bf16(rng.standard_normal((M, K)).astype(np.float32))
    bias = _bf16(rng.standard_normal(N).astype(np.float32) * 0.1)
    ref = x.astype(np.float64) @ w.numpy().T + bias
    old = [c for c in range(len(qm.CONFIGS)) if qm.CONFIGS[c][4:] == (1, 4, False)]
    for cfg in old:
        for split in (1, 2):
            if not qm.fits(cfg, K):
                continue
            y = emulate(x, words, scales, bias, N, cfg, split)
            err = np.abs(y - ref).max() / np.abs(ref).max()
            assert err < 1e-5, (cfg, split, err)
    print(f"  NumPy model of the kernel = dequantised product, {len(old)} configurations x split 1, 2")


# ----------------------------------------------------------------------------- the real kernel (GPU)
def test_gpu_matrices():
    if not torch.cuda.is_available():
        print("  skipped: no GPU")
        return
    why = qm.available()
    assert why is None, why
    from ember.gpu.q4 import Q4Weight, q4_unpack
    torch.manual_seed(0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for N, K in ((2048, 1536), (1536, 1536), (17920, 1536), (1536, 8960), (96, 256), (4096, 512), (1536, 576)):
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        qw = Q4Weight(w, 32, "rtn")
        ref_w = qw.dequantize(torch.float64)
        parts = (qm.shuffle_q(qw.q), qm.shuffle_scales(qw.scale, qw.min))
        b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.1
        worst = 0.0
        for M in (1, 17, 64, 100, 128, 257, 1100):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            for bias in (b, None):
                ref = x.double() @ ref_w.T + (bias.double() if bias is not None else 0)
                scale = ref.abs().max().item()
                unpack = torch.nn.functional.linear(x, q4_unpack(qw, x.dtype), bias).double()
                e_unpack = (unpack - ref).abs().max().item() / scale
                for cfg in range(len(qm.CONFIGS)):
                    if not qm.fits(cfg, K):
                        continue
                    for split in sorted({1, qm.default_split(M, N, K, cfg, sms)}):
                        y = qm.mm(x, parts, N, bias, cfg, split).double()
                        e = (y - ref).abs().max().item() / scale
                        worst = max(worst, e)
                        # Step 89: folded configurations round s and m to bf16 too, then each weight once (as
                        # unpack does): up to ~2x unpack's rounding, still ~100x below the 4-bit error itself
                        lim = max(3 * e_unpack, 2e-3) if qm.folded(cfg) else max(e_unpack, 1e-3)
                        assert e <= lim and e < (1e-2 if qm.folded(cfg) else 5e-3), (N, K, M, cfg, split, e, e_unpack)
        print(f"  {N}x{K}: worst error {worst:.2e} of max |y| (unpack + cuBLAS on the last case: {e_unpack:.2e})")


def test_gpu_model():
    """SmolLM 4-bit, last-token logits of 128 sequences of 8 tokens, our kernel forced on vs off, each against the same 4-bit weights run in float32 (the truth up to bf16's own rounding elsewhere): "on" must
    be no further from it than "off", on average (Step 82: comparing the two bf16 paths with each other, or the max
    over 32 rows, measures mostly bf16 noise from the rest of the model)."""
    if not torch.cuda.is_available() or not SMOLLM.exists():
        print("  skipped: no GPU or no SmolLM2-135M-Instruct")
        return
    from ember import Engine
    from ember.gpu import q4 as gpu_q4
    eng = Engine(SMOLLM, dtype="bfloat16", device="cuda", quant="none", prefix_cache_mb=0)
    eng.model.to_4bit(32, method="rtn")
    ref_eng = Engine(SMOLLM, dtype="float32", device="cuda", quant="none", prefix_cache_mb=0)
    for L, R in zip(eng.model.layers, ref_eng.model.layers):      # the very same 4-bit weights
        for name, w in vars(L).items():
            if isinstance(w, gpu_q4.Q4Weight):
                setattr(R, name, w)

    def logits(e):
        e.model._graphs = None            # steps of <= 512 rows replay a recorded graph: record this mode's own
        torch.manual_seed(1)
        seqs = [(torch.randint(100, 20000, (8,)), e.model.new_cache(64), 0) for _ in range(128)]
        y = e.model.forward_batch(seqs).float().clone()      # 1,024 rows: eager (graphs stop at 512); 128 logit rows
        for _, c, _ in seqs:
            c.free()
        return y

    out = {}
    calls0 = gpu_q4.marlin_calls[0]
    for mode in ("off", "on"):
        gpu_q4.marlin = mode
        out[mode] = logits(eng)
    # the kernel inside a recorded CUDA graph (how the server runs it) = the same 256-row step run eagerly
    def step32():
        torch.manual_seed(1)
        seqs = [(torch.randint(100, 20000, (8,)), eng.model.new_cache(64), 0) for _ in range(32)]
        y = eng.model.forward_batch(seqs).float().clone()
        for _, c, _ in seqs:
            c.free()
        return y
    g_diff = {}
    for mode in ("off", "on"):
        gpu_q4.marlin = mode
        eng.model._graphs = None
        graphed = step32()
        eng.model.cuda_graphs = "off"
        eager = step32()
        eng.model.cuda_graphs = "auto"
        g_diff[mode] = (graphed - eager).abs().max().item()
    print(f"  the graph-recorded step vs the eager one (other fused ops): max |logit diff| ours {g_diff['on']:.3f}, "
          f"before Step 82 {g_diff['off']:.3f}")
    assert g_diff["on"] <= g_diff["off"] + 1e-3, g_diff      # Step 82b: deterministic split-K
    gpu_q4.marlin = "off"
    ref = logits(ref_eng)
    gpu_q4.marlin = "auto"
    calls = gpu_q4.marlin_calls[0] - calls0
    print(f"  calls to our kernel: {calls}")
    assert calls > 0, "the model never used the kernel"
    err = {m: (out[m] - ref).abs().mean().item() for m in out}
    worst = {m: (out[m] - ref).abs().max().item() for m in out}
    agree = {m: (out[m].argmax(-1) == ref.argmax(-1)).float().mean().item() for m in out}
    print(f"  SmolLM 4-bit, 128 x 8 tokens ({ref.shape[0]} logit rows), against float32 (logits up to "
          f"{ref.abs().max():.1f}): ours mean |diff| {err['on']:.4f} (max {worst['on']:.3f}), same top "
          f"{agree['on']:.1%}; before Step 82 {err['off']:.4f} (max {worst['off']:.3f}), {agree['off']:.1%}")
    assert err["on"] <= 1.1 * err["off"] and agree["on"] >= agree["off"] - 0.02, (err, agree)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
