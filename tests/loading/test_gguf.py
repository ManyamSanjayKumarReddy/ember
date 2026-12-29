"""Our GGUF reader (ember/loading/gguf.py) must read exactly what llama.cpp's own reader
(the `gguf` package, used here only as a reference) reads.

Run:  python tests/loading/test_gguf.py [file.gguf ...]     (default: every file in models/gguf/)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.loading.gguf import GGML_TYPES, GGUFFile  # noqa: E402

try:
    import gguf as ref
except ImportError:
    ref = None
needs_ref = pytest.mark.skipif(ref is None, reason="needs llama.cpp's `gguf` package (pip install gguf)")


@needs_ref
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
    ours = GGUFFile(path)
    # The reference reads one file at a time: for a split model, read every part.
    theirs = [ref.GGUFReader(p) for p in [path] + [part.path for part in ours.parts]]
    print(" ", ours.summary())

    # Metadata (part 1's): the reference also lists the header fields (GGUF.version etc.) as fields.
    ref_meta = {k: f.contents() for k, f in theirs[0].fields.items() if not k.startswith("GGUF.")}
    assert set(ours.metadata) == set(ref_meta), set(ours.metadata) ^ set(ref_meta)
    for k, v in ours.metadata.items():
        assert _same(v, ref_meta[k]), (k, str(v)[:80], str(ref_meta[k])[:80])

    # Tensors: names, shapes, formats, where the bytes are, and the bytes themselves.
    ref_tensors = [rt for r in theirs for rt in r.tensors]
    assert [rt.name for rt in ref_tensors] == list(ours.tensors)
    for rt in ref_tensors:
        t = ours.tensors[rt.name]
        assert t.shape == tuple(int(d) for d in reversed(rt.shape)), (rt.name, t.shape, rt.shape)
        assert t.type_id == int(rt.tensor_type), rt.name
        assert (t.offset, t.nbytes) == (int(rt.data_offset), int(rt.n_bytes)), rt.name
        assert t.raw().tobytes() == rt.data.tobytes(), rt.name
    files = f" from {len(theirs)} files" if len(theirs) > 1 else ""
    print(f"  {len(ours.metadata)} metadata values and {len(ours.tensors)} tensors{files} identical to llama.cpp's reader")
    ours.close()


def _write(path: Path, tensors: dict, **split):
    w = ref.GGUFWriter(path, "qwen2", **split)
    w.add_block_count(2)
    w.add_string("general.name", "tiny split test")
    for name, a in tensors.items():
        w.add_tensor(name, a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


@needs_ref
def test_split_model_reads_like_one_file():
    """llama.cpp's own writer splits a tiny model into 3 parts: it must read back exactly like the unsplit file."""
    rng = np.random.default_rng(0)
    tensors = {f"blk.{i}.w": rng.standard_normal((3 + i, 32)).astype(np.float32) for i in range(5)}
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _write(d / "whole.gguf", tensors)
        _write(d / "tiny.gguf", tensors, split_max_tensors=2)      # -> tiny-0000k-of-00003.gguf
        parts = sorted(d.glob("tiny-*.gguf"))
        assert [p.name for p in parts] == [f"tiny-{i:05d}-of-00003.gguf" for i in (1, 2, 3)], parts

        whole, split = GGUFFile(d / "whole.gguf"), GGUFFile(parts[0])
        assert len(split.parts) == 2 and split.metadata["split.count"] == 3
        assert list(split.tensors) == list(whole.tensors) == list(tensors)
        for name, a in tensors.items():
            assert np.array_equal(split.tensors[name].raw().view(np.float32), a), name
        assert split.get("block_count") == 2 and split.metadata["general.name"] == "tiny split test"
        check_file(parts[0])

        # Opening a later part directly says which file to open instead.
        try:
            GGUFFile(parts[1])
            raise AssertionError("opening part 2 should fail")
        except ValueError as e:
            assert "tiny-00001-of-00003.gguf" in str(e), e
        # A missing part is reported, not silently skipped.
        parts[2].unlink()
        try:
            GGUFFile(parts[0])
            raise AssertionError("a missing part should fail")
        except FileNotFoundError as e:
            assert "part 3 of 3" in str(e), e
        whole.close(); split.close()
    print("  a 3-part split model reads exactly like the same model in one file; bad splits are refused")


if __name__ == "__main__":
    if ref is None:
        print("SKIP: pip install gguf (llama.cpp's reader, used as the reference)")
        sys.exit(0)
    test_type_sizes_match_llama_cpp()
    test_split_model_reads_like_one_file()
    # Parts 2..n of a split model are read through part 1.
    files = [Path(p) for p in sys.argv[1:]] or [
        p for p in sorted((ROOT / "models/gguf").glob("*.gguf")) if "-of-" not in p.name or "-00001-of-" in p.name]
    if not files:
        print("  (no .gguf files in models/gguf: only the format table was checked)")
    for f in files:
        check_file(f)
    print("OK")
