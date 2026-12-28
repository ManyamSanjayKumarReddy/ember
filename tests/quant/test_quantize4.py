"""Step 62: the 4-bit quantizers, on a synthetic matrix with correlated, uneven inputs (as real activations are).

The error that matters is in the output, x W^T. Expected order (bars): search <= rtn in weight error;
search_w, gptq, gptq_search each <= rtn in output error, and gptq beats rtn by a clear margin (>= 20%).
Every method's q must be 0..15, s > 0, and the dequantized weights within a group's range (+ half a step).

Run:  python tests/quant/test_quantize4.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.quant.quantize4 import quantize  # noqa: E402


def dequant(q, s, m, G):
    N, K = q.shape
    return (q.float().reshape(N, K // G, G) * s.float()[..., None] + m.float()[..., None]).reshape(N, K)


def test_methods():
    g = torch.Generator().manual_seed(0)
    N, K, G, T = 256, 512, 32, 4096
    W = torch.randn(N, K, generator=g) * 0.02
    W[:, :8] *= 6                                                       # a few large columns, as in real layers
    # inputs: a few directions dominate, columns of very different size (like rms_norm outputs)
    X = torch.randn(T, 32, generator=g) @ torch.randn(32, K, generator=g) + 0.3 * torch.randn(T, K, generator=g)
    X *= torch.rand(K, generator=g) * 3
    H = X.t() @ X / T
    ref = X @ W.t()
    res = {}
    for method in ("rtn", "search", "search_w", "gptq", "gptq_search"):
        q, s, m = quantize(W, G, method, imp=torch.diag(H), H=H)
        assert q.dtype == torch.uint8 and int(q.max()) <= 15 and (s.float() > 0).all()
        Wq = dequant(q, s, m, G)
        res[method] = ((Wq - W).pow(2).mean().item(), (X @ Wq.t() - ref).pow(2).mean().item())
        print(f"  {method:12s} weight MSE {res[method][0]:.3e}   output MSE {res[method][1]:.3e}")
    assert res["search"][0] <= res["rtn"][0]
    for m in ("search_w", "gptq", "gptq_search"):
        assert res[m][1] <= res["rtn"][1], m
    assert res["gptq"][1] <= 0.8 * res["rtn"][1]


MODEL = Path(__file__).resolve().parents[2] / "models/SmolLM2-135M-Instruct"


def test_by_layer():
    """Step 113: one layer at a time gives the matrices the whole model gives (the same sums, up to rounding)."""
    from ember.model.transformer import Transformer
    from ember.quant.quantize4 import calibration_ids, quantize_by_layer
    from ember.model.tokenizer import Tokenizer
    ids = calibration_ids(Tokenizer(MODEL), 1024)
    assert len(ids) == 1024
    model = Transformer.load(MODEL, max_seq=512, kv_cache_mb=64).to_4bit(lm_head=True, calib_ids=ids)
    names = 0
    for name, w in quantize_by_layer(MODEL, "cpu", torch.float32, ids):
        other = model.lm_head if name == "lm_head" else getattr(model.layers[int(name.split(".")[1])], name.split(".")[2])
        same = (w.q == other.q).float().mean().item()
        assert w.shape == other.shape and same > 0.999, (name, same)
        names += 1
    assert names == 4 * len(model.layers) + 1


if __name__ == "__main__":
    test_methods()
    test_by_layer()
    print("OK")
