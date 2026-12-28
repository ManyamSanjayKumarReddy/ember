"""Step 100: 4-bit weights that lie on the GPU once, in our CUDA kernel's layout.

    python tests/gpu/test_q4_single.py          # needs a GPU, our CUDA kernel and SmolLM2-135M-Instruct (SMOLLM=path)
"""
import os
import sys
from pathlib import Path

import torch

os.environ.setdefault("EMBER_AUTOTUNE", "0")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.gpu import q4 as gpu_q4  # noqa: E402
from ember.gpu import q4_marlin  # noqa: E402

SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))


def _weight(N, K):
    torch.manual_seed(N + K)
    return gpu_q4.Q4Weight(torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02, 32, "rtn")


def test_back_to_the_file():
    """The one layout holds everything: q, scale and min come back bit by bit."""
    for N, K in ((96, 256), (2048, 1536)):
        w = _weight(N, K)
        want, dense = w.packed(), w.dequantize()
        w.to_single()
        assert w.q is None and all(torch.equal(a, b) for a, b in zip(want, w.packed()))
        assert torch.equal(dense, w.dequantize()) and w.nbytes == sum(t.nbytes for t in want)


def test_every_kernel():
    """Each way to run it, and the way chosen by itself, against the product in float64."""
    for N, K in ((2048, 1536), (1536, 8960)):
        w = _weight(N, K)
        W = w.dequantize(torch.float64)
        w.to_single()
        for rows in (1, 3, 16, 100, 1500):
            x = torch.randn(rows, K, dtype=torch.bfloat16, device="cuda")
            ref = x.double() @ W.T
            for pick in (None, "unpack", (12, 1), (0, 4)) + (("slices",) if rows <= 8 else ()):
                w._single_pick = (lambda x, b, pick=pick: pick) if pick else gpu_q4.Q4Weight._single_pick.__get__(w)
                err = (w(x).double() - ref).abs().max().item() / ref.abs().max().item()
                assert err < 1e-2, (N, K, rows, pick, err)


def test_model():
    """The same replies as with all layouts, as far as bf16 lets two kernels agree: same first tokens, and the logits as close to
    float32's as before."""
    from ember import Engine
    out, logits = {}, {}
    for mode in ("before", "one", "float32"):
        e = Engine(SMOLLM, dtype="float32" if mode == "float32" else "bfloat16", device="cuda", quant="none", prefix_cache_mb=0)
        e.model.to_4bit(32, method="rtn")
        if mode == "one":
            ws = [w for L in e.model.layers for w in vars(L).values() if isinstance(w, gpu_q4.Q4Weight)]
            assert ws and all(q4_marlin.supports(w.shape, 32) for w in ws), [w.shape for w in ws]
            for w in ws:
                w.to_single()
        got = []
        for n in (1, 2, 5, 16, 40):
            torch.manual_seed(n)
            seqs = [(torch.randint(100, 20000, (8,)), e.model.new_cache(64), 0) for _ in range(n)]
            e.model.forward_batch(seqs)
            y = e.model.forward_batch([(torch.tensor([50 + i]), c, 8) for i, (_, c, _) in enumerate(seqs)])
            got.append(y.float().clone())
        logits[mode] = torch.cat(got)
        out[mode] = logits[mode].argmax(-1)
    err = {m: (logits[m] - logits["float32"]).abs().mean().item() for m in ("before", "one")}
    same = {m: (out[m] == out["float32"]).float().mean().item() for m in ("before", "one")}
    print(f"  mean |logit - float32's|: before {err['before']:.4f}, one layout {err['one']:.4f}; same first token {same}")
    assert err["one"] < 1.15 * err["before"] and same["one"] >= same["before"] - 0.05


if __name__ == "__main__":
    if not torch.cuda.is_available() or q4_marlin.available() is not None:
        sys.exit("skipped: needs a GPU and our CUDA kernel")
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
