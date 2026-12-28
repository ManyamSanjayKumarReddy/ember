"""Step 59: the fused small-op kernels vs the PyTorch ops they replace, and the fused decode step in the model.

On a machine with a GPU: real kernels, float32 and bf16. On the laptop: Triton's interpreter, float32 (exact, slow).

Bars (BUILD_LOG Step 59): float32 max |diff| <= 1e-5 x the values' scale; bf16 at most one bf16 step (2^-7
relative) and on < 1% of values. KV writes land in the right block and slot, and nothing else in the pool changes.

Run:  python tests/gpu/test_fused_ops.py
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")   # must be set before the kernels are defined
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.gpu.fused import add_rms_norm, rope_kv_write, silu_mul  # noqa: E402
from ember.model.layers import apply_rope, rms_norm  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.float32, torch.bfloat16] if DEV == "cuda" else [torch.float32]
SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))


def close(name, got, want, dtype):
    got, want = got.float(), want.float()
    diff = (got - want).abs()
    scale = want.abs().max().item() or 1.0
    if dtype == torch.float32:
        ok = diff.max().item() <= 1e-5 * scale
        detail = f"max |diff| {diff.max().item():.2e} (bar {1e-5 * scale:.1e})"
    else:
        step = want.abs().clamp_min(1e-30) * 2.0 ** -7       # one bf16 step at each value
        off = (diff > 0).float().mean().item()
        ok = bool((diff <= step * 1.01).all()) and off < 0.01
        detail = f"{off * 100:.3f}% of values differ, worst {(diff / step).max().item():.2f} bf16 steps"
    print(f"  {name} {str(dtype).removeprefix('torch.')}: {detail}")
    assert ok, name


def test_add_rms_norm():
    g = torch.Generator().manual_seed(0)
    for dtype in DTYPES:
        for rows, d in ((1, 1536), (5, 576), (64, 1536)):
            x = (torch.randn(rows, d, generator=g) * 3).to(dtype).to(DEV)
            delta = torch.randn(rows, d, generator=g).to(dtype).to(DEV)
            w = (torch.rand(d, generator=g) + 0.5).to(dtype).to(DEV)
            x_out, y = add_rms_norm(x, delta, w, 1e-6)
            want_x = x + delta
            close(f"add_rms_norm x [{rows},{d}]", x_out, want_x, dtype)
            close(f"add_rms_norm y [{rows},{d}]", y, rms_norm(want_x, w, 1e-6), dtype)
            x_same, y0 = add_rms_norm(x, None, w, 1e-6)
            assert x_same is x
            close(f"rms_norm alone [{rows},{d}]", y0, rms_norm(x, w, 1e-6), dtype)


def test_rope_kv_write():
    g = torch.Generator().manual_seed(1)
    for dtype in DTYPES:
        for rows, H, KVH, D in ((1, 12, 2, 128), (5, 9, 3, 64), (16, 12, 2, 128)):
            blocks, layers, layer, BS = 3 * rows + 4, 3, 1, 16
            qkv = torch.randn(rows, (H + 2 * KVH) * D, generator=g).to(dtype).to(DEV)
            pos = torch.randint(0, 4000, (rows,), generator=g)
            ang = pos[:, None].double() * (1e4 ** (-torch.arange(0, D, 2).double() / D))[None]
            cos, sin = ang.cos().float().to(DEV), ang.sin().float().to(DEV)
            kp = torch.randn(blocks, layers, BS, KVH, D, generator=g).to(dtype).to(DEV)
            vp = torch.randn_like(kp)
            wb = torch.randperm(blocks, generator=g)[:rows].to(DEV)          # distinct blocks
            ws = torch.randint(0, BS, (rows,), generator=g).to(DEV)
            k_before, v_before = kp.clone(), vp.clone()

            q = rope_kv_write(qkv, cos, sin, kp, vp, layer, wb, ws, H, KVH)

            q_ref, k_ref, v_ref = qkv.split([H * D, KVH * D, KVH * D], dim=-1)
            q_ref = apply_rope(q_ref.reshape(rows, H, D), cos, sin)
            k_ref = apply_rope(k_ref.reshape(rows, KVH, D), cos, sin)
            want_k, want_v = k_before.clone(), v_before.clone()
            want_k[wb, layer, ws] = k_ref
            want_v[wb, layer, ws] = v_ref.reshape(rows, KVH, D)
            close(f"rope q [{rows},{H},{D}]", q, q_ref, dtype)
            close(f"rope k into the pool [{rows},{KVH},{D}]", kp[wb, layer, ws], k_ref, dtype)
            assert torch.equal(vp[wb, layer, ws], v_ref.reshape(rows, KVH, D)), "v must be copied exactly"
            # Nothing else in the pool changed.
            mask = torch.ones(blocks, layers, BS, dtype=torch.bool, device=DEV)
            mask[wb, layer, ws] = False
            assert torch.equal(kp[mask], k_before[mask]) and torch.equal(vp[mask], v_before[mask])


def test_silu_mul():
    g = torch.Generator().manual_seed(2)
    for dtype in DTYPES:
        for rows, I in ((1, 8960), (5, 1536), (64, 8960), (3, 1000)):
            gu = (torch.randn(rows, 2 * I, generator=g) * 3).to(dtype).to(DEV)
            gate, up = gu.chunk(2, dim=-1)
            close(f"silu_mul [{rows},{I}]", silu_mul(gu), F.silu(gate) * up, dtype)


def test_model_fused_step():
    """Fused graph step vs the Step 57 step vs per-user PyTorch, 1/3/5 users, crossing a block boundary."""
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from ember.model.transformer import Transformer
    m = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    assert m.layers[0].q_norm is None
    steps = 20 if DEV == "cuda" else 10
    modes = {"fused": ("on", "on", "on"), "graph": ("on", "on", "off"), "torch": ("off", "off", "off")}
    for users in (1, 3, 5):
        prompts = [list(range(10 + u, 10 + u + n)) for u, n in enumerate((5, 16, 23, 1, 31)[:users])]
        sets, nxt = {k: [] for k in modes}, []
        for p in prompts:
            c = m.new_cache()
            nxt.append(int(m.forward(torch.tensor(p), c, 0)[0].argmax()))
            sets["fused"].append(c)
            sets["graph"].append(c.copy_prefix(len(p), m.max_seq))
            sets["torch"].append(c.copy_prefix(len(p), m.max_seq))
        pos, worst = [len(p) for p in prompts], {"graph": 0.0, "torch": 0.0}
        for _ in range(steps):
            out = {}
            for name, (kernel, graphs, fused) in modes.items():
                m.attention_kernel, m.cuda_graphs, m.fused_ops = kernel, graphs, fused
                out[name] = m.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, sets[name], pos)])
            for ref in worst:
                worst[ref] = max(worst[ref], (out["fused"] - out[ref]).abs().max().item())
                assert (out["fused"].argmax(-1) == out[ref].argmax(-1)).all(), ref
            nxt, pos = [int(x) for x in out["torch"].argmax(-1)], [s + 1 for s in pos]
        print(f"  {users} users x {steps} steps: fused vs Step 57 step {worst['graph']:.2e}, "
              f"vs PyTorch {worst['torch']:.2e} (bar 1e-3), same tokens")
        assert max(worst.values()) < 1e-3
    m.attention_kernel, m.cuda_graphs, m.fused_ops = "auto", "auto", "auto"


def test_sum_parts():
    """Step 101: the parts of a split product, their bias and the conversion in one kernel."""
    from ember.gpu.fused import sum_parts
    for S, M, N in ((2, 1, 64), (4, 1, 3584), (8, 3, 1536), (5, 2, 1504)):
        g = torch.Generator().manual_seed(S)
        parts, b = torch.randn(S, M, N, generator=g).to(DEV), torch.randn(N, generator=g).to(DEV)
        for bias in (None, b):
            for dtype in DTYPES:
                bb = bias.to(dtype) if bias is not None else None
                want = parts[0].clone()
                for p in parts[1:]:
                    want += p
                want = (want + bb.float() if bb is not None else want).to(dtype)
                got = sum_parts(parts, bb, dtype)
                assert got.shape == (M, N) and torch.equal(got, want), (S, M, N, dtype)


def test_group_sums():
    """Step 88: the 4-bit matmul's group sums (Triton) against PyTorch's float32 sums."""
    if not torch.cuda.is_available():
        print("  (no GPU)")
        return
    from ember.gpu.fused import group_sums
    for M, K in ((1, 1536), (128, 1536), (128, 8960), (37, 256)):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ref = x.view(M, -1, 32).sum(-1, dtype=torch.float32)
        got = group_sums(x, 32)
        err = float((got - ref).abs().max())
        assert err <= 1e-5, (M, K, err)
    print("  group sums: within 1e-5 of PyTorch's (float32 adds in another order)")


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
