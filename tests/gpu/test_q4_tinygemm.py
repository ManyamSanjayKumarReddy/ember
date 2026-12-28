"""Step 80c: tinygemm (PyTorch's int4 kernel on a pre-shuffled weight layout) computes the same product as our 4-bit
format. GPU only (bf16).

    python tests/gpu/test_q4_tinygemm.py        # SMOLLM=path for the model check
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.gpu import q4 as gpu_q4  # noqa: E402
from ember.gpu.q4 import Q4Weight, q4_matmul, q4_unpack  # noqa: E402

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
    """A whole model with tinygemm forced on, and with our kernel: neither may be further from float32 than PyTorch's own bf16
    product on the same 4-bit weights. (Until Stage 12 the two kernels were compared with each other, largest difference below 1.0:
    that is less than what bf16's rounding alone does to this model.) Last-token logits of 32 sequences of 8 tokens."""
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    from ember import Engine
    from ember.model.transformer import Transformer
    eng = Engine(SMOLLM, dtype="bfloat16", device="cuda", quant="none", prefix_cache_mb=0)
    eng.model.to_4bit(32, method="rtn")

    def dense(dtype):                     # the 4-bit weights, written out as ordinary matrices
        m = Transformer.load(SMOLLM, dtype=dtype, quant="none", kv_cache_mb=64, device="cuda")
        for q4, layer in zip(eng.model.layers, m.layers):
            for n in ("wqkv", "wo", "w_gate_up", "w_down"):
                setattr(layer, n, getattr(q4, n).dequantize(dtype))
        m.attention_kernel = m.cuda_graphs = m.fused_ops = m.gemv = "off"
        return m

    def run(m, seed):
        torch.manual_seed(seed)
        seqs = [(torch.randint(100, 20000, (8,)), m.new_cache(64), 0) for _ in range(32)]
        out = m.forward_batch(seqs).float()
        for _, c, _ in seqs:
            c.free()
        return out

    exact, plain = dense(torch.float32), dense(torch.bfloat16)
    far, agree, seeds = {"ours": 0.0, "tinygemm": 0.0, "PyTorch bf16": 0.0}, {"ours": 1.0, "tinygemm": 1.0}, (1, 2, 3)
    try:
        for seed in seeds:
            ref = run(exact, seed)
            out = {"PyTorch bf16": run(plain, seed)}
            for name, mode in (("ours", "off"), ("tinygemm", "on")):
                gpu_q4.tinygemm = mode
                eng.model._graphs = None  # Step 82: each mode records its own CUDA graph (else "on" replays "off")
                out[name] = run(eng.model, seed)
                agree[name] = min(agree[name], (out[name].argmax(-1) == ref.argmax(-1)).float().mean().item())
            for name, o in out.items():
                far[name] += (o - ref).abs().mean().item() / len(seeds)
    finally:
        gpu_q4.tinygemm = "auto"
    print("  SmolLM 4-bit, mean |logit - float32|: " + ", ".join(f"{k} {v:.4f}" for k, v in far.items())
          + f"; same top token at least {min(agree.values()):.0%}")
    for name in ("ours", "tinygemm"):
        assert far[name] <= 1.25 * far["PyTorch bf16"] and agree[name] >= 0.75, (name, far, agree)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
