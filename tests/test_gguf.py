"""Our GGUF reader (engine/gguf.py) must read exactly what llama.cpp's own reader
(the `gguf` package, used here only as a reference) reads.

Run:  python tests/test_gguf.py [file.gguf ...]     (default: every file in models/gguf/)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.gguf import GGML_TYPES, GGUFFile  # noqa: E402

try:
    import gguf as ref
except ImportError:
    ref = None


def test_type_sizes_match_llama_cpp():
    for tid, t in GGML_TYPES.items():
        block, nbytes = ref.GGML_QUANT_SIZES[ref.GGMLQuantizationType(tid)]
        assert (t.block, t.nbytes) == (block, nbytes), (t.name, block, nbytes)
        assert ref.GGMLQuantizationType(tid).name == t.name, (tid, t.name)
    print(f"  {len(GGML_TYPES)} tensor formats: same block sizes as llama.cpp")


def _same(a, b) -> bool:
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return np.isclose(a, b, rtol=0, atol=0) or (np.isnan(a) and np.isnan(b))
    return a == b


def check_file(path: Path):
    ours, theirs = GGUFFile(path), ref.GGUFReader(path)
    print(" ", ours.summary())

    # Metadata: the reference also lists the header fields (GGUF.version etc.) as fields.
    ref_meta = {k: f.contents() for k, f in theirs.fields.items() if not k.startswith("GGUF.")}
    assert set(ours.metadata) == set(ref_meta), set(ours.metadata) ^ set(ref_meta)
    for k, v in ours.metadata.items():
        assert _same(v, ref_meta[k]), (k, str(v)[:80], str(ref_meta[k])[:80])

    # Tensors: names, shapes, formats, where the bytes are, and the bytes themselves.
    assert [t.name for t in theirs.tensors] == list(ours.tensors)
    for rt in theirs.tensors:
        t = ours.tensors[rt.name]
        assert t.shape == tuple(int(d) for d in reversed(rt.shape)), (rt.name, t.shape, rt.shape)
        assert t.type_id == int(rt.tensor_type), rt.name
        assert (t.offset, t.nbytes) == (int(rt.data_offset), int(rt.n_bytes)), rt.name
        assert t.raw().tobytes() == rt.data.tobytes(), rt.name
    print(f"  {len(ours.metadata)} metadata values and {len(ours.tensors)} tensors identical to llama.cpp's reader")
    ours.close()


if __name__ == "__main__":
    if ref is None:
        print("SKIP: pip install gguf (llama.cpp's reader, used as the reference)")
        sys.exit(0)
    test_type_sizes_match_llama_cpp()
    files = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "models/gguf").glob("*.gguf"))
    if not files:
        print("  (no .gguf files in models/gguf: only the format table was checked)")
    for f in files:
        check_file(f)
    print("OK")
