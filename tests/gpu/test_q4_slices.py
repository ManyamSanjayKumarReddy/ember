"""Step 100: the Triton kernels that read our CUDA kernel's weight order (ember/gpu/q4_slices.py).

    python tests/gpu/test_q4_slices.py          # laptop: Triton's interpreter
"""
import os
import sys
from pathlib import Path

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cpu":
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.gpu import q4_marlin as qm  # noqa: E402
from ember.gpu.q4 import Q4Weight, q4_unpack  # noqa: E402
from ember.gpu.q4_slices import CONFIGS, slices_mm, slices_unpack  # noqa: E402

SHAPES = ((96, 256), (64, 576), (320, 64)) + (((2048, 1536), (1536, 8960), (17920, 1536)) if DEV == "cuda" else ())


def _weight(N, K, seed=0):
    torch.manual_seed(seed)
    w = Q4Weight(torch.randn(N, K, dtype=torch.bfloat16, device=DEV) * 0.02, 32, "rtn")
    return w, (qm.shuffle_q(w.q), qm.shuffle_scales(w.scale, w.min))


def test_unpack():
    """Bit for bit what the kernel for rows of packed bytes writes."""
    for N, K in SHAPES:
        w, parts = _weight(N, K)
        for dtype in (torch.bfloat16, torch.float32):
            a = slices_unpack(parts, torch.empty(N, K, dtype=dtype, device=DEV))
            b = q4_unpack(w, dtype, torch.empty(N, K, dtype=dtype, device=DEV))
            assert torch.equal(a, b), (N, K, dtype)


def test_products():
    """1-8 rows, with and without bias, against the product in float64: only the final rounding to bf16 is lost."""
    lim = 1.01 * 2**-8 if DEV == "cuda" else 2**-7          # rounding to bf16; Triton's interpreter cuts the bits off
    configs = [None] + ([(c.kwargs["BLOCK_S"], c.kwargs["BLOCK_G"], c.num_warps) for c in CONFIGS] if DEV == "cuda" else [(1, 4, 4)])
    for N, K in SHAPES:
        w, parts = _weight(N, K, 1)
        W, b = w.dequantize(torch.float64), torch.randn(N, dtype=torch.bfloat16, device=DEV)
        for M in ((1, 2, 3, 8) if DEV == "cuda" else (1, 3)):
            x = torch.randn(M, K, dtype=torch.bfloat16, device=DEV)
            for bias in (None, b):
                ref = x.double() @ W.T + (0 if bias is None else bias.double())
                for c in configs:
                    y = slices_mm(x, parts, N, bias, c)
                    assert y.shape == (M, N)
                    err = ((y.double() - ref).abs() / ref.abs().clamp(min=ref.abs().max() / 100)).max().item()
                    assert err < lim, (N, K, M, c, err)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
