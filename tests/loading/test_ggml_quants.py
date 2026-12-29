"""Our unpacking of llama.cpp's weight formats (ember/loading/ggml_quants.py) must give
bit-identical float32 values to llama.cpp's Python reference (the `gguf` package).

Blocks are random bytes, so every bit pattern of every field gets exercised; only
the float16 scale fields are set to sane values (random bits could be NaN/inf).
Run:  python tests/loading/test_ggml_quants.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.loading.ggml_quants import dequantize  # noqa: E402
from ember.loading.gguf import GGML_TYPES  # noqa: E402

try:
    import gguf as ref
except ImportError:
    ref = None
needs_ref = pytest.mark.skipif(ref is None, reason="needs llama.cpp's `gguf` package (pip install gguf)")

# Byte ranges of each format's float16 fields (per block).
F16_FIELDS = {"Q8_0": [(0, 2)], "Q4_0": [(0, 2)], "Q4_1": [(0, 2), (2, 4)], "Q5_0": [(0, 2)],
              "Q4_K": [(0, 2), (2, 4)], "Q5_K": [(0, 2), (2, 4)], "Q6_K": [(208, 210)]}


def random_tensor(name: str, rows: int, blocks_per_row: int, rng) -> tuple[np.ndarray, int]:
    tid = next(i for i, t in GGML_TYPES.items() if t.name == name)
    t = GGML_TYPES[tid]
    raw = rng.integers(0, 256, size=(rows * blocks_per_row, t.nbytes), dtype=np.uint8)
    for a, b in F16_FIELDS.get(name, []):
        raw[:, a:b] = (rng.standard_normal(len(raw)) * 0.01).astype(np.float16).view(np.uint8).reshape(-1, 2)
    return raw.reshape(rows, -1), tid


@needs_ref
def test_formats_bit_exact():
    rng = np.random.default_rng(0)
    for name in F16_FIELDS:
        raw, tid = random_tensor(name, rows=7, blocks_per_row=3, rng=rng)
        ours = dequantize(raw, tid)
        theirs = ref.quants.dequantize(raw, ref.GGMLQuantizationType(tid))
        assert ours.shape == theirs.shape == (7, 3 * GGML_TYPES[tid].block), (name, ours.shape, theirs.shape)
        assert ours.dtype == np.float32
        same = ours.view(np.uint32) == theirs.astype(np.float32).view(np.uint32)
        assert same.all(), f"{name}: {(~same).sum()} of {same.size} values differ, first at {np.argwhere(~same)[0]}"
        bits = 8 * GGML_TYPES[tid].nbytes / GGML_TYPES[tid].block
        print(f"  {name:5s} ({bits:.2f} bits/weight): {ours.size} values bit-identical to llama.cpp")


def test_float_formats():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 64)).astype(np.float32)
    assert np.array_equal(dequantize(x.view(np.uint8), 0), x)
    h = x.astype(np.float16)
    assert np.array_equal(dequantize(h.view(np.uint8), 1), h.astype(np.float32))
    bf = (x.view(np.uint32) >> 16).astype(np.uint16)              # truncate to bfloat16
    assert np.array_equal(dequantize(bf.view(np.uint8), 30).view(np.uint32), (bf.astype(np.uint32) << 16))
    print("  F32, F16, BF16 ok")


RUST_FORMATS = ("Q8_0", "Q4_K", "Q6_K")


def test_rust_unpacking_bit_exact():
    """Rust's unpacking (used by its 4-bit kernels) vs ours above (= llama.cpp), bit for bit."""
    from ember.kernels import rust
    if rust() is None or not hasattr(rust(), "dequantize"):
        print("  (ember_rs not built: skipping the Rust checks)")
        return
    rng = np.random.default_rng(2)
    for name in RUST_FORMATS:
        raw, tid = random_tensor(name, rows=9, blocks_per_row=4, rng=rng)
        a, b = rust().dequantize(raw, tid), dequantize(raw, tid)
        assert (a.view(np.uint32) == b.view(np.uint32)).all(), name
    # and every tensor of the real files we have
    from ember.loading.gguf import GGUFFile
    for path in sorted((Path(__file__).resolve().parents[2] / "models/gguf").glob("*.gguf")):
        if "-of-" in path.name and "-00001-of-" not in path.name:
            continue   # parts 2..n of a split model are read through part 1
        g, n = GGUFFile(path), 0
        for t in g.tensors.values():
            if t.type.name in RUST_FORMATS:
                raw = t.raw()
                assert (rust().dequantize(raw, t.type_id).view(np.uint32)
                        == dequantize(raw, t.type_id).view(np.uint32)).all(), t.name
                n += 1
        print(f"  Rust unpacking bit-identical on {n} tensors of {path.name}")


def test_rust_quant_linear():
    from ember.kernels import rust
    if rust() is None or not hasattr(rust(), "quant_linear"):
        return
    rng = np.random.default_rng(3)
    for name in RUST_FORMATS:
        raw, tid = random_tensor(name, rows=37, blocks_per_row=512 // GGML_TYPES[next(
            i for i, t in GGML_TYPES.items() if t.name == name)].block, rng=rng)
        w = dequantize(raw, tid).astype(np.float64)
        for m in (1, 4, 20):
            x = rng.standard_normal((m, w.shape[1])).astype(np.float32)
            out = rust().quant_linear(x, raw, tid)
            ref = x.astype(np.float64) @ w.T
            err = np.abs(out - ref).max() / np.abs(ref).max()
            assert err < 1e-5, (name, m, err)
    print(f"  Rust quant_linear matches float64 matmul ({', '.join(RUST_FORMATS)}; 1, 4, 20 rows)")


if __name__ == "__main__":
    if ref is None:
        print("SKIP: pip install gguf (llama.cpp's reference implementation)")
        sys.exit(0)
    test_formats_bit_exact()
    test_float_formats()
    test_rust_unpacking_bit_exact()
    test_rust_quant_linear()
    print("OK")
