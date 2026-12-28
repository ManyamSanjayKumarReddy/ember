"""Step 60: our matrix-vector kernel vs cuBLAS (PyTorch's F.linear), both against float64 from the same inputs.

Bars (BUILD_LOG Step 60): bf16 error <= 1.5x cuBLAS's (+ a tiny floor), float32 <= 1e-5 relative; and in the model,
one user's fused step with the kernel vs without: same tokens, max |logit diff| <= 1e-3 (float32).
On the laptop: Triton's interpreter, float32.

Run:  python tests/gpu/test_gemv.py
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
from ember.gpu.gemv import gemv  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.float32, torch.bfloat16] if DEV == "cuda" else [torch.float32]
SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
# Qwen2.5-1.5B (q/k/v, o, gate+up, down), SmolLM2 (q/k/v, down), odd sizes (K not a multiple of any block).
SHAPES = [(2048, 1536), (1536, 1536), (17920, 1536), (1536, 8960), (960, 576), (576, 1536), (37, 1000), (5, 7)]
if DEV == "cuda":
    SHAPES.append((151936, 1536))   # lm_head


def test_matches_cublas():
    g = torch.Generator().manual_seed(0)
    for dtype in DTYPES:
        for N, K in SHAPES:
            for bias in (False, True):
                w = (torch.randn(N, K, generator=g) / K ** 0.5).to(dtype).to(DEV)
                x = torch.randn(1, K, generator=g).to(dtype).to(DEV)
                b = torch.randn(N, generator=g).to(dtype).to(DEV) if bias else None
                exact = F.linear(x.double(), w.double(), b.double() if bias else None)
                ours = (gemv(x, w, b).double() - exact).abs().max().item()
                cublas = (F.linear(x, w, b).double() - exact).abs().max().item()
                scale = exact.abs().max().item()
                if dtype == torch.float32:
                    ok, bar = ours <= 1e-5 * scale, f"1e-5 x {scale:.2f}"
                else:
                    ok, bar = ours <= 1.5 * cublas + 1e-6 * scale, "1.5x cuBLAS"
                print(f"  [{N},{K}] {str(dtype).removeprefix('torch.')} bias={bias}: error {ours:.2e}, "
                      f"cuBLAS {cublas:.2e} (bar {bar})")
                assert ok, (N, K, dtype, bias)


def test_rejects_bad_input():
    w = torch.zeros(4, 8, device=DEV)
    for x, ww in ((torch.zeros(1, 7, device=DEV), w), (torch.zeros(1, 8, device=DEV, dtype=torch.float64), w),
                  (torch.zeros(1, 4, device=DEV), w.t())):
        try:
            gemv(x, ww)
        except ValueError:
            continue
        raise AssertionError("accepted bad input")


def test_model_step():
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from ember.model.transformer import Transformer
    m = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    m.attention_kernel, m.cuda_graphs, m.fused_ops = "on", "on", "on"
    c = m.new_cache()
    prompt = list(range(10, 33))       # 23 tokens: the decode crosses the block boundary at 32
    tok = int(m.forward(torch.tensor(prompt), c, 0)[0].argmax())
    ref = c.copy_prefix(len(prompt), m.max_seq)
    pos, worst = len(prompt), 0.0
    for _ in range(20 if DEV == "cuda" else 12):
        m.gemv = "on"
        got = m.forward_batch([(torch.tensor([tok]), c, pos)])
        m.gemv = "off"
        want = m.forward_batch([(torch.tensor([tok]), ref, pos)])
        worst = max(worst, (got - want).abs().max().item())
        assert int(got.argmax()) == int(want.argmax())
        tok, pos = int(want.argmax()), pos + 1
    m.attention_kernel = m.cuda_graphs = m.fused_ops = m.gemv = "auto"
    print(f"  1 user, gemv on vs off: max |logit diff| {worst:.2e} (bar 1e-3), same tokens")
    assert worst < 1e-3


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
