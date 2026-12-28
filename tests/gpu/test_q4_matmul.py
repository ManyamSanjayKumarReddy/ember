"""Step 63: the 4-bit matmul for several rows (several users, prompts) vs float64 on the dequantized weights,
and in the model: 3 users' 4-bit graph steps and a prompt, vs per-user PyTorch on the same weights dequantized.

Bars (BUILD_LOG Step 63): float32 <= 1e-5 relative; bf16 <= 1.5x cuBLAS's error on the same weights dequantized
to bf16 (+ a small floor); the model in float32: same tokens, max |logit diff| <= 1e-3.
On the laptop: Triton's interpreter, float32, smaller shapes.

Run:  python tests/gpu/test_q4_matmul.py
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.gpu.q4 import Q4Weight, q4_matmul  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.float32, torch.bfloat16] if DEV == "cuda" else [torch.float32]
SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
if DEV == "cuda":
    CASES = [(M, N, K) for M in (2, 3, 16, 64, 300) for N, K in ((2048, 1536), (1536, 8960), (17920, 1536))]
    CASES += [(5, 37, 96)]
else:
    CASES = [(2, 96, 128), (3, 37, 96), (17, 64, 256), (40, 50, 192)]


def test_kernel():
    g = torch.Generator().manual_seed(0)
    for dtype in DTYPES:
        for M, N, K in CASES:
            for group in (16, 32, 128):
                if K % group:
                    continue
                w = Q4Weight((torch.randn(N, K, generator=g) / K ** 0.5).to(DEV), group, "rtn")
                x = torch.randn(M, K, generator=g).to(dtype).to(DEV)
                b = torch.randn(N, generator=g).to(dtype).to(DEV)
                for bias, version in ((None, 2), (b, 2), (None, 4), (b, 4)):
                    exact = F.linear(x.double(), w.dequantize(torch.float64), None if bias is None else b.double())
                    ours = (q4_matmul(x, w, bias, version).double() - exact).abs().max().item()
                    scale = exact.abs().max().item()
                    if dtype == torch.float32:
                        ok, bar = ours <= 1e-5 * scale, f"1e-5 x {scale:.2f}"
                    else:
                        cub = (F.linear(x, w.dequantize(dtype), bias).double() - exact).abs().max().item()
                        ok, bar = ours <= 1.5 * cub + 1e-3 * scale, f"1.5 x cuBLAS {cub:.2e}"
                    if bias is not None and group == 32:
                        print(f"  M={M} [{N},{K}] G={group} {str(dtype).removeprefix('torch.')} v{version}"
                              f": error {ours:.2e} "
                              f"(bar {bar})")
                    assert ok, (M, N, K, group, dtype, version, ours)


def test_model():
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from ember.model.transformer import Transformer
    m = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV).to_4bit(32, method="rtn")
    ref = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    for L4, L in zip(m.layers, ref.layers):
        for n in ("wqkv", "wo", "w_gate_up", "w_down"):
            setattr(L, n, getattr(L4, n).dequantize(torch.float32))
    m.attention_kernel = m.cuda_graphs = m.fused_ops = m.gemv = "on"
    ref.attention_kernel = ref.cuda_graphs = ref.fused_ops = ref.gemv = "off"
    # a prompt: forward() with many rows goes through q4_matmul
    prompt = list(range(10, 10 + (300 if DEV == "cuda" else 40)))
    got = m.forward(torch.tensor(prompt), m.new_cache(), 0, all_logits=True)
    want = ref.forward(torch.tensor(prompt), ref.new_cache(), 0, all_logits=True)
    d = (got - want).abs().max().item()
    print(f"  prompt of {len(prompt)} tokens: max |logit diff| {d:.2e} (bar 1e-3), "
          f"same top token at {int((got.argmax(-1) == want.argmax(-1)).sum())}/{len(prompt)} positions")
    assert d < 1e-3
    # 3 users' decode steps (recorded size 4) through q4_matmul
    prompts = [list(range(10 + u, 10 + u + n)) for u, n in enumerate((5, 16, 23))]
    cs, rcs, nxt = [], [], []
    for p in prompts:
        c, rc = m.new_cache(), ref.new_cache()
        nxt.append(int(ref.forward(torch.tensor(p), rc, 0)[0].argmax()))
        m.forward(torch.tensor(p), c, 0)
        cs.append(c)
        rcs.append(rc)
    pos, worst = [len(p) for p in prompts], 0.0
    for _ in range(12 if DEV == "cuda" else 4):
        got = m.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, cs, pos)])
        want = ref.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, rcs, pos)])
        worst = max(worst, (got - want).abs().max().item())
        assert (got.argmax(-1) == want.argmax(-1)).all()
        nxt, pos = [int(x) for x in want.argmax(-1)], [s + 1 for s in pos]
    print(f"  3 users, 4-bit graph steps: max |logit diff| {worst:.2e} (bar 1e-3), same tokens")
    assert worst < 1e-3


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
