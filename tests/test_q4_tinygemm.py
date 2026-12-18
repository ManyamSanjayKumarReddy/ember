"""Step 80c: tinygemm (PyTorch's int4 kernel on a pre-shuffled weight layout) computes the same product as our 4-bit
format. GPU only (bf16).

    python tests/test_q4_tinygemm.py        # SMOLLM=path for the model check
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import gpu_q4  # noqa: E402
from engine.gpu_q4 import Q4Weight, q4_matmul, q4_unpack  # noqa: E402

SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))


def test_matrices():
    torch.manual_seed(0)
    for N, K in ((2048, 1536), (17920, 1536), (1536, 8960), (960, 576)):
        for group in ((32, 128) if K % 128 == 0 else (32,)):
            w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
            qw = Q4Weight(w, group, "rtn")
            assert qw.tiny_ready(), (N, K, group)
            ref_w = qw.dequantize(torch.float64)
            b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.1
            for M in (2, 8, 32, 128):
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                ref = x.double() @ ref_w.T + b.double()
                tiny = qw.tiny_mm(x, b).double()
                ours = q4_matmul(x, qw, b).double() if M <= 64 else \
                    torch.nn.functional.linear(x, q4_unpack(qw, x.dtype), b).double()
                scale = ref.abs().max().item()
                e_tiny, e_ours = (tiny - ref).abs().max().item() / scale, (ours - ref).abs().max().item() / scale
                print(f"  {N}x{K} g{group} M={M}: tinygemm {e_tiny:.2e}, ours {e_ours:.2e} (max error / max |y|)")
                # tinygemm keeps scales and zeros in bf16 (ours: fp16), ~1.6x our rounding error on the L4; both are
                # far below 4-bit quantization's own error (a few % of |y|)
                assert e_tiny <= 2.5 * e_ours + 2e-3 and e_tiny < 1e-2, (e_tiny, e_ours)


def test_model():
    """The same model, tinygemm forced on vs off: last-token logits of 32 sequences of 8 tokens (256 rows: the
    largest row count tinygemm is tried at)."""
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from engine import Engine
    eng = Engine(SMOLLM, dtype="bfloat16", device="cuda", quant="none", prefix_cache_mb=0)
    eng.model.to_4bit(32, method="rtn")
    torch.manual_seed(1)
    out = {}
    for mode in ("off", "on"):
        gpu_q4.tinygemm = mode
        eng.model._graphs = None          # Step 82: each mode records its own CUDA graph (else "on" replays "off")
        torch.manual_seed(1)
        seqs = [(torch.randint(100, 20000, (8,)), eng.model.new_cache(64), 0) for _ in range(32)]
        out[mode] = eng.model.forward_batch(seqs).float()
        for _, c, _ in seqs:
            c.free()
    gpu_q4.tinygemm = "auto"
    diff = (out["on"] - out["off"]).abs().max().item()
    agree = (out["on"].argmax(-1) == out["off"].argmax(-1)).float().mean().item()
    print(f"  SmolLM 4-bit, 32 x 8 tokens: max |logit diff| {diff:.3f} (logits up to {out['off'].abs().max():.1f}), "
          f"same top token {agree:.0%}")
    assert diff < 1.0 and agree >= 0.75


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
