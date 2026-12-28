"""Reading GGUF files (llama.cpp / Ollama's model format), from scratch.

File layout (all numbers little-endian):

    magic "GGUF" | version u32 | tensor count u64 | metadata count u64
    metadata:     key (string) | value type u32 | value          (repeated)
    tensor infos: name (string) | n_dims u32 | dims u64 x n_dims | ggml type u32 | offset u64
    padding to `general.alignment` (default 32)
    tensor data:  each tensor at data_start + offset

A string is a u64 byte length followed by UTF-8 bytes. Dims are listed innermost
first (ggml's "ne" order), so a weight matrix [rows, cols] appears as (cols, rows).

The file is memory-mapped: opening a 4 GB model reads only the header; a
tensor's bytes are loaded by the OS when something first touches them.

Split models (llama.cpp's `gguf-split`): a big model can come as several files named
`<name>-00001-of-00003.gguf`, `-00002-of-00003.gguf`, ... Each part is a complete GGUF
file holding some of the tensors (offsets relative to its own data section); part 1
also holds all the metadata, and every part has `split.no` (0-based), `split.count`
and `split.tensors.count`. Opening part 1 opens the rest and merges their tensors.
"""

from __future__ import annotations

import mmap
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"

# Metadata value types -> (struct format, numpy dtype) for the fixed-size ones.
_SCALAR = {
    0: ("<B", np.uint8), 1: ("<b", np.int8), 2: ("<H", np.uint16), 3: ("<h", np.int16),
    4: ("<I", np.uint32), 5: ("<i", np.int32), 6: ("<f", np.float32), 7: ("<?", np.bool_),
    10: ("<Q", np.uint64), 11: ("<q", np.int64), 12: ("<d", np.float64),
}
_STRING, _ARRAY = 8, 9


@dataclass(frozen=True)
class GGMLType:
    name: str
    block: int     # weights per block
    nbytes: int    # bytes per block


# Tensor formats: id -> (weights per block, bytes per block). Bits per weight = 8 * nbytes / block.
GGML_TYPES = {
    0: GGMLType("F32", 1, 4),
    1: GGMLType("F16", 1, 2),
    2: GGMLType("Q4_0", 32, 2 + 16),             # f16 scale, 32 x 4 bits
    3: GGMLType("Q4_1", 32, 2 + 2 + 16),         # f16 scale, f16 min, 32 x 4 bits
    6: GGMLType("Q5_0", 32, 2 + 4 + 16),
    7: GGMLType("Q5_1", 32, 2 + 2 + 4 + 16),
    8: GGMLType("Q8_0", 32, 2 + 32),             # f16 scale, 32 x int8
    9: GGMLType("Q8_1", 32, 4 + 4 + 32),
    10: GGMLType("Q2_K", 256, 16 + 64 + 2 + 2),
    11: GGMLType("Q3_K", 256, 32 + 64 + 12 + 2),
    12: GGMLType("Q4_K", 256, 2 + 2 + 12 + 128),  # f16 d, f16 dmin, 8 x (6-bit scale, 6-bit min), 256 x 4 bits
    13: GGMLType("Q5_K", 256, 2 + 2 + 12 + 32 + 128),
    14: GGMLType("Q6_K", 256, 128 + 64 + 16 + 2), # 256 x (4 low + 2 high bits), 16 x int8 scales, f16 d
    15: GGMLType("Q8_K", 256, 4 + 256 + 32),
    30: GGMLType("BF16", 1, 2),
}


@dataclass
class GGUFTensor:
    name: str
    shape: tuple[int, ...]   # numpy order (outermost first), e.g. (rows, cols)
    type_id: int
    offset: int              # absolute position of the first byte in the file
    nbytes: int
    _buf: memoryview
    _mm: mmap.mmap | None = None

    @property
    def type(self) -> GGMLType:
        return GGML_TYPES[self.type_id]

    @property
    def n_elements(self) -> int:
        return int(np.prod(self.shape))

    def raw(self) -> np.ndarray:
        """The tensor's bytes, uint8, no copy. For a matrix: [rows, bytes per row]."""
        a = np.frombuffer(self._buf, dtype=np.uint8, count=self.nbytes, offset=self.offset)
        return a.reshape(*self.shape[:-1], -1)

    def release(self) -> None:
        """Tell the OS we won't read this tensor's file pages again (after copying it, e.g. repacking):
        they leave this process's memory now instead of whenever the OS needs RAM. Safe even if they
        are read later: they are then loaded from the file again."""
        if self._mm is not None:
            page = mmap.PAGESIZE
            start = self.offset // page * page
            self._mm.madvise(mmap.MADV_DONTNEED, start, self.offset + self.nbytes - start)


_SPLIT_NAME = re.compile(r"^(?P<stem>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")


class GGUFFile:
    def __init__(self, path: str | Path, _part_of_split: bool = False):
        self.path = Path(path)
        self.parts: list[GGUFFile] = []   # the other files of a split model, if any
        with open(self.path, "rb") as f:
            self._mmap = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._buf = memoryview(self._mmap)
        self._pos = 0

        if self._read(4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        self.version = self._scalar(4)
        if self.version not in (2, 3):
            raise ValueError(f"GGUF version {self.version} not supported (2 and 3 are)")
        n_tensors, n_kv = self._scalar(10), self._scalar(10)

        self.metadata: dict[str, object] = {}
        for _ in range(n_kv):
            key = self._string()
            self.metadata[key] = self._value(self._scalar(4))

        infos = []
        for _ in range(n_tensors):
            name = self._string()
            dims = [self._scalar(10) for _ in range(self._scalar(4))]
            type_id, offset = self._scalar(4), self._scalar(10)
            infos.append((name, dims, type_id, offset))

        self.alignment = int(self.metadata.get("general.alignment", 32))
        self.data_start = -(-self._pos // self.alignment) * self.alignment   # round up

        self.tensors: dict[str, GGUFTensor] = {}
        for name, dims, type_id, offset in infos:
            if type_id not in GGML_TYPES:
                raise ValueError(f"{name}: unknown ggml type {type_id}")
            t = GGML_TYPES[type_id]
            n = int(np.prod(dims))
            if dims[0] % t.block:
                raise ValueError(f"{name}: row length {dims[0]} isn't a multiple of {t.name}'s block {t.block}")
            self.tensors[name] = GGUFTensor(name, tuple(reversed(dims)), type_id,
                                            self.data_start + offset, n // t.block * t.nbytes, self._buf,
                                            self._mmap)

        if not _part_of_split:
            self._open_split_parts()

    def _open_split_parts(self) -> None:
        count = int(self.metadata.get("split.count", 1))
        if count <= 1:
            return
        no = int(self.metadata.get("split.no", 0))
        m = _SPLIT_NAME.match(self.path.name)
        if no != 0:
            first = f"{m['stem']}-00001-of-{m['count']}.gguf" if m else "the -00001-of- file"
            raise ValueError(f"{self.path.name} is part {no + 1} of {count} of a split model: open {first}")
        if not m or int(m["count"]) != count:
            raise ValueError(f"{self.path.name}: split into {count} parts, but the name isn't <name>-00001-of-{count:05d}.gguf")
        try:
            for i in range(1, count):
                part_path = self.path.with_name(f"{m['stem']}-{i + 1:05d}-of-{count:05d}.gguf")
                if not part_path.exists():
                    raise FileNotFoundError(f"missing part {i + 1} of {count}: {part_path}")
                part = GGUFFile(part_path, _part_of_split=True)
                self.parts.append(part)
                if int(part.metadata.get("split.no", -1)) != i or int(part.metadata.get("split.count", 0)) != count:
                    raise ValueError(f"{part_path.name}: says it is part {part.metadata.get('split.no')} "
                                     f"of {part.metadata.get('split.count')}, expected {i} of {count}")
                for name, t in part.tensors.items():
                    if name in self.tensors:
                        raise ValueError(f"tensor {name} is in more than one part")
                    self.tensors[name] = t
            expected = int(self.metadata.get("split.tensors.count", len(self.tensors)))
            if len(self.tensors) != expected:
                raise ValueError(f"split model has {len(self.tensors)} tensors across its parts, header says {expected}")
        except Exception:
            self.close()
            raise

    # ------------------------------------------------------------- parsing
    def _read(self, n: int) -> bytes:
        b = self._buf[self._pos:self._pos + n]
        if len(b) < n:
            raise ValueError("unexpected end of file")
        self._pos += n
        return bytes(b)

    def _scalar(self, vtype: int):
        fmt, _ = _SCALAR[vtype]
        (v,) = struct.unpack_from(fmt, self._buf, self._pos)
        self._pos += struct.calcsize(fmt)
        return v

    def _string(self) -> str:
        return self._read(self._scalar(10)).decode("utf-8", errors="replace")

    def _value(self, vtype: int):
        if vtype == _STRING:
            return self._string()
        if vtype == _ARRAY:
            etype, count = self._scalar(4), self._scalar(10)
            if etype in _SCALAR:   # numbers: read them all at once
                dt = np.dtype(_SCALAR[etype][1]).newbyteorder("<")
                a = np.frombuffer(self._buf, dtype=dt, count=count, offset=self._pos).copy()
                self._pos += a.nbytes
                return a.tolist()
            return [self._value(etype) for _ in range(count)]
        return self._scalar(vtype)

    # ------------------------------------------------------------- helpers
    def arch(self) -> str:
        return str(self.metadata["general.architecture"])

    def get(self, key: str, default=None):
        """Architecture-specific metadata: get("block_count") -> metadata["qwen2.block_count"]."""
        return self.metadata.get(f"{self.arch()}.{key}", default)

    def summary(self) -> str:
        counts: dict[str, int] = {}
        nbytes = 0
        for t in self.tensors.values():
            counts[t.type.name] = counts.get(t.type.name, 0) + 1
            nbytes += t.nbytes
        n = sum(t.n_elements for t in self.tensors.values())
        files = f" (+{len(self.parts)} more parts)" if self.parts else ""
        return (f"{self.path.name}{files}: GGUF v{self.version}, {self.arch()}, {len(self.tensors)} tensors "
                f"({', '.join(f'{v} {k}' for k, v in sorted(counts.items()))}), "
                f"{n / 1e9:.2f}B weights in {nbytes / 1e9:.2f} GB = {8 * nbytes / n:.2f} bits/weight")

    def close(self) -> None:
        for part in self.parts:
            part.close()
        self.parts = []
        self._buf.release()
        self._mmap.close()
