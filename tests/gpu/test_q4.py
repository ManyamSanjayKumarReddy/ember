"""Step 61: 4-bit GPU weights: the format, the kernel, and one user's 4-bit decode step in the model.

- format: q in 0..15, packing (even k low nibble), every weight within half a step (s/2) of the original
- kernel vs float64 on the dequantized weights: float32 <= 1e-5 relative; bf16 <= 1.5x cuBLAS's error on the same
  weights dequantized to bf16 (+ a tiny floor). Groups 32/64/128, odd sizes, with and without bias.
- model: the 4-bit fused graph step vs the per-user PyTorch path on the *same* weights dequantized to float32:
  float32, same tokens, max |logit diff| <= 1e-3.
On the laptop: Triton's interpreter, float32.

Run:  python tests/gpu/test_q4.py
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
from ember.gpu.q4 import Q4Weight, q4_gemv  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.float32, torch.bfloat16] if DEV == "cuda" else [torch.float32]
SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
SHAPES = [(2048, 1536), (1536, 8960), (960, 576), (37, 96), (5, 1024)]
if DEV == "cuda":
    SHAPES += [(17920, 1536), (151936, 1536)]


def test_format():
    g = torch.Generator().manual_seed(0)
    for group in (32, 64, 128):
        w = torch.randn(64, 384, generator=g) * torch.rand(64, 1, generator=g)
        w[3, :group] = 0.25                                   # a constant group
        q = Q4Weight(w.to(DEV), group)
        assert q.q.dtype == torch.uint8 and q.q.shape == (64, 192)
        assert q.scale.shape == (64, 384 // group) and q.scale.dtype == torch.float16
        lo, hi = (q.q & 15).long(), (q.q >> 4).long()
        assert lo.max() <= 15 and hi.max() <= 15
        d = q.dequantize().cpu()
        step = q.scale.float().cpu().repeat_interleave(group, dim=1)
        err = (d - w).abs()
        # half a step, plus fp16 rounding of the minimum
        assert (err <= step / 2 + 1e-3 * w.abs().max()).all(), err.max()
        assert torch.allclose(d[3, :group], torch.full((group,), 0.25), atol=1e-3)
        # the packing: weight k = 2j is the low nibble of byte j
        s0, m0 = q.scale[0, 0].float().cpu(), q.min[0, 0].float().cpu()
        assert torch.isclose(d[0, 0], lo[0, 0].cpu().float() * s0 + m0) and torch.isclose(
            d[0, 1], hi[0, 0].cpu().float() * s0 + m0)
        normal = torch.ones(64, dtype=torch.bool)
        normal[3] = False                                     # row 3 holds the constant group (scale 1)
        print(f"  group {group}: max |w - dequantized| {err[normal].max():.3e}, "
              f"max half step {step[normal].max() / 2:.3e}")


def test_kernel():
    g = torch.Generator().manual_seed(1)
    for dtype in DTYPES:
        for N, K in SHAPES:
            for group in (32, 64, 128):
                if K % group:
                    continue
                w = Q4Weight((torch.randn(N, K, generator=g) / K ** 0.5).to(DEV), group)
                x = torch.randn(1, K, generator=g).to(dtype).to(DEV)
                for bias in (False, True):
                    b = torch.randn(N, generator=g).to(dtype).to(DEV) if bias else None
                    exact = F.linear(x.double(), w.dequantize(torch.float64), b.double() if bias else None)
                    ours = (q4_gemv(x, w, b).double() - exact).abs().max().item()
                    scale = exact.abs().max().item()
                    if dtype == torch.float32:
                        ok, bar = ours <= 1e-5 * scale, f"1e-5 x {scale:.2f}"
                    else:
                        cublas = (F.linear(x, w.dequantize(dtype), b).double() - exact).abs().max().item()
                        ok, bar = ours <= 1.5 * cublas + 1e-3 * scale, f"1.5 x cuBLAS {cublas:.2e}"
                    if bias or (N, K) == SHAPES[0]:
                        print(f"  [{N},{K}] G={group} {str(dtype).removeprefix('torch.')} bias={bias}: "
                              f"error {ours:.2e} (bar {bar})")
                    assert ok, (N, K, group, dtype, bias, ours)


def test_model_step():
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from ember.model.transformer import Transformer
    m = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV).to_4bit(32, method="rtn")
    ref = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    for L4, L in zip(m.layers, ref.layers):        # the reference runs the same weights, dequantized
        for name in ("wqkv", "wo", "w_gate_up", "w_down"):
            setattr(L, name, getattr(L4, name).dequantize(torch.float32))
    m.attention_kernel = m.cuda_graphs = m.fused_ops = m.gemv = "on"
    ref.attention_kernel = ref.cuda_graphs = ref.fused_ops = ref.gemv = "off"
    prompt = list(range(10, 34))
    c, rc = m.new_cache(), ref.new_cache()
    tok = int(ref.forward(torch.tensor(prompt), rc, 0)[0].argmax())
    m.forward(torch.tensor(prompt), c, 0)
    pos, worst = len(prompt), 0.0
    for _ in range(16 if DEV == "cuda" else 6):
        got = m.forward_batch([(torch.tensor([tok]), c, pos)])
        want = ref.forward_batch([(torch.tensor([tok]), rc, pos)])
        worst = max(worst, (got - want).abs().max().item())
        assert int(got.argmax()) == int(want.argmax())
        tok, pos = int(want.argmax()), pos + 1
    print(f"  1 user, 4-bit graph step vs PyTorch on the dequantized weights: max |logit diff| {worst:.2e} "
          f"(bar 1e-3), same tokens; 4-bit weights {m.weight_bytes() / 1e6:.0f} MB vs {ref.weight_bytes() / 1e6:.0f}")
    assert worst < 1e-3


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
