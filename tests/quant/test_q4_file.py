"""Steps 64b-66: unpacking a 4-bit matrix once (for prompts), the output layer in 4 bits, the 4-bit file.

- test_unpack: `q4_unpack` vs `dequantize` (the same q*s + m in float32, rounded once; a fused multiply-add may
  differ in the last float32 bit, so: float32 within 1e-6 relative, bf16 within one bf16 step and >= 99% identical;
  the "identical" bar on the GPU only: Triton's interpreter truncates float32 -> bf16 instead of rounding).
- test_many_rows: a Q4Weight called with >= unpack_from rows (unpack + cuBLAS) and fewer (q4_matmul) vs float64.
- test_lm_head: to_4bit(lm_head=True) with calibration: lm_head is 4-bit (weighted search on its own inputs),
  the tied embedding is untouched, the model still predicts like its dequantized copy.
- test_file: quantize -> save -> load(quant="q4"): bit-identical q, scale, min; identical logits; a file made for
  another model is refused.
On the laptop: Triton's interpreter for the kernels, the CPU reference path (dequantize + matmul) for the models.

Run:  python tests/quant/test_q4_file.py
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import ember.gpu.q4 as gq  # noqa: E402
from ember.gpu.q4 import Q4Weight, q4_unpack  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
SHAPES = [(2048, 1536), (1536, 8960), (37, 96)] if DEV == "cuda" else [(37, 96), (64, 256), (5, 1024)]


def test_unpack():
    g = torch.Generator().manual_seed(0)
    for N, K in SHAPES:
        for group in (16, 32, 128):
            if K % group:
                continue
            w = Q4Weight((torch.randn(N, K, generator=g) / K ** 0.5).to(DEV), group, "rtn")
            for dtype in (torch.float32, torch.bfloat16):
                got, want = q4_unpack(w, dtype, out=torch.empty(N, K, dtype=dtype, device=DEV)), w.dequantize(dtype)
                d = (got.float() - want.float()).abs()
                same = (got == want).float().mean().item()
                if dtype == torch.float32:
                    ok = (d <= 1e-6 * want.float().abs() + 1e-12).all().item()
                else:   # Triton's interpreter truncates float32 -> bf16 (the GPU rounds to nearest): bar on the GPU only
                    ok = (d <= 2 ** -7 * want.float().abs() + 1e-12).all().item() and (same >= 0.99 or DEV == "cpu")
                if group == 32:
                    print(f"  [{N},{K}] G={group} {str(dtype).removeprefix('torch.')}: max diff {d.max().item():.1e}, "
                          f"{same:.2%} identical")
                assert ok, (N, K, group, dtype, d.max().item(), same)
    # the shared scratch buffer: one per shape, reused
    w = Q4Weight(torch.randn(64, 128).to(DEV), 32, "rtn")
    a = q4_unpack(w)
    assert q4_unpack(w).data_ptr() == a.data_ptr()


def test_many_rows():
    g = torch.Generator().manual_seed(1)
    N, K = (2048, 1536) if DEV == "cuda" else (48, 128)
    w = Q4Weight((torch.randn(N, K, generator=g) / K ** 0.5).to(DEV), 32, "rtn")
    b = torch.randn(N, generator=g).to(DEV)
    old = gq.unpack_from, gq.unpack_small_from
    assert w.unpacks(32, torch.bfloat16) and not w.unpacks(16, torch.bfloat16)        # fits in the L2: from 32
    big = Q4Weight.from_packed(torch.zeros(17920, 768, dtype=torch.uint8), torch.ones(17920, 48, dtype=torch.float16),
                               torch.zeros(17920, 48, dtype=torch.float16), 32)          # w_gate_up: 55 MB in bf16
    assert big.unpacks(256, torch.bfloat16) and not big.unpacks(128, torch.bfloat16)
    try:
        for unpack_from, rows in ((4, 6), (0, 6), (4, 3)):      # unpack + cuBLAS / q4_matmul / q4_matmul
            gq.unpack_from = gq.unpack_small_from = unpack_from
            x = torch.randn(rows, K, generator=g).to(DEV)
            exact = F.linear(x.double(), w.dequantize(torch.float64), b.double())
            d = (w(x, b).double() - exact).abs().max().item()
            print(f"  {rows} rows, unpack_from={unpack_from}: error {d:.1e} (bar 1e-5 x {exact.abs().max():.1f})")
            assert d <= 1e-5 * exact.abs().max().item()
    finally:
        gq.unpack_from, gq.unpack_small_from = old


def _smollm(**kw):
    from ember.model.transformer import Transformer
    return Transformer.load(SMOLLM, dtype=torch.float32, kv_cache_mb=64, device=DEV, **kw)


def _cpu_reference_path():
    """On the laptop the models use the CPU reference path (dequantize + matmul), not the interpreter (hours)."""
    if DEV == "cpu":
        gq.INTERPRET = False


def test_lm_head():
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    _cpu_reference_path()
    from ember.quant.quantize4 import calibration_ids
    from ember.model.tokenizer import Tokenizer
    m = _smollm()
    embed = m.embed
    assert m.lm_head is m.embed                         # SmolLM2 ties them
    m.to_4bit(32, lm_head=True, method="search_w", calib_ids=calibration_ids(Tokenizer(SMOLLM), 1024))
    assert isinstance(m.lm_head, Q4Weight) and m.lm_head.method == "search_w"
    assert m.embed is embed and m.embed.dtype == torch.float32
    ref = _smollm()
    for L4, L in zip(m.layers, ref.layers):
        for n in ("wqkv", "wo", "w_gate_up", "w_down"):
            setattr(L, n, getattr(L4, n).dequantize(torch.float32))
    ref.lm_head = m.lm_head.dequantize(torch.float32)
    prompt = torch.tensor(list(range(10, 50)))
    got = m.forward(prompt, m.new_cache(), 0, all_logits=True)
    want = ref.forward(prompt, ref.new_cache(), 0, all_logits=True)
    d = (got - want).abs().max().item()
    print(f"  lm_head 4-bit ({m.lm_head.nbytes / 1e6:.1f} MB): vs dequantized copy max |logit diff| {d:.1e} (bar 1e-3)")
    assert d < 1e-3


def test_file():
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    _cpu_reference_path()
    from ember.quant import q4file
    m = _smollm().to_4bit(32, lm_head=True, method="rtn")
    with tempfile.TemporaryDirectory() as tmp:
        path = q4file.save(m, SMOLLM, Path(tmp) / "q4.safetensors")
        meta = q4file.read_meta(path)
        print(f"  {path.stat().st_size / 1e6:.1f} MB, metadata {meta}")
        assert meta["group"] == "32" and meta["method"] == "rtn" and meta["lm_head"] == "1"
        m2 = _smollm(quant="q4", q4_file=path)
        pairs = [(getattr(L, n), getattr(L2, n)) for L, L2 in zip(m.layers, m2.layers)
                 for n in ("wqkv", "wo", "w_gate_up", "w_down")] + [(m.lm_head, m2.lm_head)]
        for a, b in pairs:
            assert isinstance(b, Q4Weight) and a.shape == b.shape and a.group == b.group
            assert torch.equal(a.q, b.q) and torch.equal(a.scale, b.scale) and torch.equal(a.min, b.min)
        assert m2.embed.dtype == torch.float32 and torch.equal(m2.embed, m.embed)
        prompt = torch.tensor(list(range(10, 40)))
        got = m2.forward(prompt, m2.new_cache(), 0, all_logits=True)
        want = m.forward(prompt, m.new_cache(), 0, all_logits=True)
        assert torch.equal(got, want)
        print(f"  loaded: {len(pairs)} matrices bit-identical, same logits; weights {m2.weight_bytes() / 1e6:.0f} MB "
              f"(float32 model {_smollm().weight_bytes() / 1e6:.0f} MB)")
        other = Path(tmp) / "other"
        other.mkdir()
        shutil.copy(SMOLLM / "config.json", other / "config.json")
        with open(other / "config.json", "a") as f:
            f.write("\n")
        try:
            q4file.load(path, other)
        except ValueError as e:
            print(f"  another model's directory: refused ({e})")
        else:
            raise AssertionError("a file made for another model was accepted")


def test_default_path():
    """Step 71's fixes: written to ember/q4.safetensors (out of model loaders' way); the old name still reads."""
    from ember.quant import q4file
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        assert q4file.default_path(d) == d / "ember" / "q4.safetensors"
        assert q4file.default_path(d, reading=True) == d / "ember" / "q4.safetensors"     # neither exists
        (d / "ember-q4.safetensors").write_bytes(b"")
        assert q4file.default_path(d, reading=True) == d / "ember-q4.safetensors"         # only the old one
        (d / "ember").mkdir()
        (d / "ember" / "q4.safetensors").write_bytes(b"")
        assert q4file.default_path(d, reading=True) == d / "ember" / "q4.safetensors"     # the new one wins
    print("  writes ember/q4.safetensors; reads the old ember-q4.safetensors when it's the only one")


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
