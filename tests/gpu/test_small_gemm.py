"""Step 78: the thin matmul for 2-16 rows (ember/gpu/gemv.py: gemm_small) vs float64, and in the model: decode steps
of 3 and 5 users (recorded sizes 4 and 8) with it on vs off (cuBLAS).

Bars: float32 <= 1e-5 relative; 16-bit <= 1.5x cuBLAS's error (+ a small floor); the model in float32: same tokens,
max |logit diff| <= 1e-3. On the laptop: Triton's interpreter, float32 and fp16, smaller shapes.

Run:  python tests/gpu/test_small_gemm.py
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
from ember.gpu.gemv import gemm_small  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.float32, torch.bfloat16] if DEV == "cuda" else [torch.float32, torch.float16]
SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
if DEV == "cuda":
    CASES = [(M, N, K) for M in (2, 3, 8, 16) for N, K in ((2048, 1536), (1536, 8960), (17920, 1536))] + [(5, 37, 96)]
else:
    CASES = [(2, 96, 128), (3, 37, 96), (8, 64, 384), (16, 50, 200)]


def test_kernel():
    g = torch.Generator().manual_seed(0)
    for dtype in DTYPES:
        for M, N, K in CASES:
            w = (torch.randn(N, K, generator=g) / K ** 0.5).to(dtype).to(DEV)
            x = torch.randn(M, K, generator=g).to(dtype).to(DEV)
            b = torch.randn(N, generator=g).to(dtype).to(DEV)
            for bias in (None, b):
                exact = F.linear(x.double(), w.double(), None if bias is None else bias.double())
                ours = (gemm_small(x, w, bias).double() - exact).abs().max().item()
                scale = exact.abs().max().item()
                if dtype == torch.float32:
                    ok, bar = ours <= 1e-5 * scale, f"1e-5 x {scale:.2f}"
                else:
                    ref = F.linear(x.float(), w.float(), None if bias is None else bias.float()).to(dtype)
                    cub = (ref.double() - exact).abs().max().item()
                    ok, bar = ours <= 1.5 * cub + 1e-3 * scale, f"1.5 x reference {cub:.2e}"
                if bias is not None:
                    print(f"  M={M} [{N},{K}] {str(dtype).removeprefix('torch.')}: error {ours:.2e} (bar {bar})")
                assert ok, (M, N, K, dtype, ours)


def test_model():
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from ember.model.transformer import Transformer
    m = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    ref = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    m.attention_kernel = m.cuda_graphs = m.fused_ops = "on"
    ref.attention_kernel = ref.cuda_graphs = ref.fused_ops = "on"
    m.small_gemm, ref.small_gemm = "on", "off"
    for users in (3, 5):
        prompts = [list(range(10 + u, 10 + u + n)) for u, n in enumerate((5, 16, 23, 9, 31)[:users])]
        cs, rcs, nxt = [], [], []
        for p in prompts:
            c, rc = m.new_cache(), ref.new_cache()
            nxt.append(int(ref.forward(torch.tensor(p), rc, 0)[0].argmax()))
            m.forward(torch.tensor(p), c, 0)
            cs.append(c)
            rcs.append(rc)
        pos, worst = [len(p) for p in prompts], 0.0
        for _ in range(12 if DEV == "cuda" else 3):
            got = m.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, cs, pos)])
            want = ref.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, rcs, pos)])
            worst = max(worst, (got - want).abs().max().item())
            assert (got.argmax(-1) == want.argmax(-1)).all()
            nxt, pos = [int(x) for x in want.argmax(-1)], [s + 1 for s in pos]
        print(f"  {users} users, decode steps, small_gemm on vs off: max |logit diff| {worst:.2e} (bar 1e-3), "
              f"same tokens")
        assert worst < 1e-3
    for x in (m, ref):
        x.free_caches() if hasattr(x, "free_caches") else None


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
