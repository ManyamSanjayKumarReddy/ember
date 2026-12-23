"""Step 82: Ember's Marlin-style 4-bit matmul (CUDA, ember/kernels/q4_marlin.cu).

`shuffle(q, scale, min)` rearranges a Q4Weight's parts once into the kernel's layout (the CUDA file's header gives
the map); `mm(x, parts, bias, cfg, split)` multiplies. Which configuration and split-K to use is chosen by timing
(ember/gpu_q4.py, `Q4Weight._marlin_wins`).

Step 85: shipped prebuilt, in ember/kernels/prebuilt/ (or $EMBER_KERNELS_DIR). Since Step 116 the file does not depend on
PyTorch's or Python's version: the .cu files are compiled against a stand-in for PyTorch's headers (kernels/standalone), and called
with ctypes. It is used when it was made from these sources; otherwise (the source tree) it is built on first use with nvcc
(~1 min) and kept in ~/.cache/ember. nvcc: $CUDA_HOME's, /usr/local/cuda-<PyTorch's version>'s, or the one in the PATH.
"""
from __future__ import annotations

import ctypes
import functools
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent / "kernels" / "q4_marlin.cu"
SOURCES = [SRC, SRC.with_name("mxfp4_mm.cu")]             # one module; Step 106 added gpt-oss's experts
NAME = "ember_q4_marlin"
STANDALONE = SRC.with_name("standalone")
FLAGS = ["-O3", "-std=c++17", "--expt-relaxed-constexpr", "-shared",
         "-Xcompiler", "-fPIC,-fvisibility=hidden"]
# Step 85: the GPUs the prebuilt file covers (mma.sync bf16 and cp.async need 8.0+); +PTX lets newer GPUs JIT it.
PREBUILT_ARCHS = "8.0;8.6;8.9;9.0+PTX"

# (MT, NT, STAGES, GPC, WM, WN, FOLD) per configuration id, as in the CUDA file's switch: a warp holds 16*MT rows x
# 8*NT columns, a block WM x WN warps (rows per block 16*MT*WM, columns 8*NT*WN); chunk = 32*GPC k; FOLD: scales
# applied to the weights before the mma (Step 89; no group sums needed).
CONFIGS = [(1, 4, 4, 4, 1, 4, False), (2, 4, 4, 4, 1, 4, False), (4, 4, 3, 4, 1, 4, False),
           (4, 2, 4, 4, 1, 4, False), (8, 2, 3, 2, 1, 4, False),
           (4, 4, 2, 2, 1, 4, False), (8, 2, 2, 2, 1, 4, False), (2, 4, 2, 4, 1, 4, False),   # Step 82b: 2 stages
           # Step 89: folded scales, 8 warps as 2 x 4 or 4 x 2 (and 4-warp ones like the above)
           (4, 4, 3, 2, 2, 4, True), (4, 4, 2, 2, 2, 4, True), (2, 4, 3, 4, 2, 4, True), (4, 4, 3, 4, 1, 4, True),
           (2, 4, 4, 4, 1, 4, True), (4, 2, 4, 4, 1, 4, True), (8, 2, 3, 2, 1, 4, True), (4, 4, 2, 2, 4, 2, True),
           (4, 4, 2, 4, 2, 4, True), (2, 4, 3, 2, 2, 4, True)]
GROUP = 32
ONE_SUM = os.environ.get("EMBER_ONE_SUM", "1") != "0"      # Step 101: a split product's parts summed by one kernel of ours


def block_rows(cfg: int) -> int:
    MT, _, _, _, WM, _, _ = CONFIGS[cfg]
    return 16 * MT * WM


def block_cols(cfg: int) -> int:
    _, NT, _, _, _, WN, _ = CONFIGS[cfg]
    return 8 * NT * WN


def folded(cfg: int) -> bool:
    return CONFIGS[cfg][6]


def _cuda_home() -> str | None:
    if os.environ.get("CUDA_HOME"):
        return os.environ["CUDA_HOME"]
    want = Path(f"/usr/local/cuda-{torch.version.cuda}")
    return str(want) if want.exists() else None


def source_sha256() -> str:
    import hashlib
    return hashlib.sha256(b"".join(f.read_bytes() for f in (*SOURCES, SRC.with_name("tensor_core.cuh")))).hexdigest()


def binding_sha256() -> str:
    """Of the stand-in headers and the exported functions."""
    import hashlib
    return hashlib.sha256(b"".join(f.read_bytes() for f in sorted(STANDALONE.rglob("*")) if f.is_file())).hexdigest()


def prebuilt_dir() -> Path:
    return Path(os.environ.get("EMBER_KERNELS_DIR") or Path(__file__).resolve().parent / "kernels" / "prebuilt")


def _prebuilt() -> Path | None:
    """The shipped file, if it was made from these sources."""
    so, meta = prebuilt_dir() / f"{NAME}.so", prebuilt_dir() / f"{NAME}.json"
    if not so.exists() or not meta.exists():
        return None
    m = json.loads(meta.read_text())
    return so if (m.get("source_sha256"), m.get("binding_sha256")) == (source_sha256(), binding_sha256()) else None


def nvcc_command(archs: str, out: str, nvcc: str = "nvcc", folder: Path = SRC.parent) -> list[str]:
    """archs: "8.0;8.9;9.0+PTX" as PyTorch's TORCH_CUDA_ARCH_LIST; +PTX: newer GPUs can compile it themselves."""
    gen = []
    for arch in archs.split(";"):
        n = arch.removesuffix("+PTX").replace(".", "")
        gen += ["-gencode", f"arch=compute_{n},code=sm_{n}"]
        if arch.endswith("+PTX"):
            gen += ["-gencode", f"arch=compute_{n},code=compute_{n}"]
    files = [*(f.name for f in SOURCES), "standalone/exports.cu"]
    return [nvcc, *FLAGS, *gen, "-I", f"{folder}/standalone", "-I", str(folder), *(f"{folder}/{f}" for f in files), "-o", out]


def build(out: Path, archs: str | None = None) -> None:
    """Compile with nvcc. No GPU needed with archs."""
    home = _cuda_home()
    nvcc = f"{home}/bin/nvcc" if home else shutil.which("nvcc")
    if not nvcc or not Path(nvcc).exists():
        raise RuntimeError("no prebuilt CUDA kernels for this source, and no nvcc to build them")
    if archs is None:
        archs = "{}.{}".format(*torch.cuda.get_device_capability())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp.so")
    p = subprocess.run(nvcc_command(archs, str(tmp), nvcc), capture_output=True, text=True)
    if p.returncode or os.environ.get("EMBER_BUILD_VERBOSE") == "1":
        print(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError(f"nvcc failed: {p.stderr[-300:]}")
    tmp.replace(out)


_TYPES = {torch.bfloat16: 0, torch.float32: 1, torch.int64: 2}
_NONE = (0, 0, 3, -1, 1, 0, 0, 0, 0)
_PAD = ((0, 0, 0, 0), (0, 0, 0), (0, 0), (0,), ())
_PACK = {n: struct.Struct(f"{9 * n}q").pack for n in (5, 6, 7, 9)}


_streams: dict[tuple, int] = {}


def _stream(device: int) -> int:
    """The handle of PyTorch's current stream. torch.cuda.current_stream() takes 15 us, its number 0.2 us, and PyTorch never frees
    its streams: the handle is kept by number."""
    key = torch._C._cuda_getCurrentStream(device)
    if key not in _streams:
        _streams[key] = torch.cuda.current_stream(device).cuda_stream
    return _streams[key]


def _args(*tensors: torch.Tensor | None):
    """PyTorch's current stream (while a graph is recorded: the graph's) and the tensors as the C functions take them (EmberTensor in
    kernels/standalone/torch/extension.h). One flat list of numbers: ctypes structures took 20 us per call."""
    n = []
    for t in tensors:
        if t is None:
            n += _NONE
        else:
            shape = t.shape
            d = len(shape)
            n += (t.data_ptr(), d, _TYPES.get(t.dtype, 3), t.get_device(), t.is_contiguous(), *shape, *_PAD[d])
    return _stream(tensors[0].get_device()), _PACK[len(tensors)](*n)


class _Kernels:
    """The library's functions, with the arguments the PyTorch extension had before Step 116."""

    def __init__(self, path: Path):
        lib = ctypes.CDLL(str(path))
        P, I, D, B = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int32
        for name, kinds in (("mm", (I, I)), ("mx_mm", (D, I, B)), ("mx_mv", (D, I, B)), ("mx_sort", (I,))):
            f = getattr(lib, "ember_" + name)
            f.argtypes, f.restype = [P, P, *kinds], ctypes.c_char_p
            setattr(self, "_" + name, f)

    @staticmethod
    def _ok(error: bytes | None) -> None:
        if error is not None:
            raise RuntimeError(error.decode(errors="replace"))

    def mm(self, x, xsum, words, scales, bias, out, cfg, split):
        self._ok(self._mm(*_args(x, xsum, words, scales, bias, out), cfg, split))

    def mx_mm(self, x, q, e, b, y, tiles, from_, to, p, limit, cfg, glu):
        self._ok(self._mx_mm(*_args(x, q, e, b, y, tiles, from_, to, p), limit, cfg, glu))

    def mx_mv(self, x, q, e, b, y, experts, p, limit, top_k, glu):
        self._ok(self._mx_mv(*_args(x, q, e, b, y, experts, p), limit, top_k, glu))

    def mx_sort(self, which, order, token, counts, first, top_k):
        self._ok(self._mx_sort(*_args(which, order, token, counts, first), top_k))


@functools.cache
def ext() -> _Kernels:
    """The prebuilt kernels when they fit these sources, else built now (first call only)."""
    path = _prebuilt()
    if path is None:
        from .kernels import cache_dir
        arch = "{}{}".format(*torch.cuda.get_device_capability())
        path = cache_dir() / "kernels" / f"cuda-{source_sha256()[:12]}-{binding_sha256()[:12]}-{arch}.so"
        if not path.exists():
            build(path)
    return _Kernels(path)


def source() -> str:
    """Where ext() came from, for logs and tests: 'prebuilt' or 'jit'."""
    return "prebuilt" if _prebuilt() is not None else "jit"


@functools.cache
def available() -> str | None:
    """None if the kernel can run here, else why not."""
    if not torch.cuda.is_available():
        return "no GPU"
    if torch.cuda.get_device_capability() < (8, 0):
        return "needs a GPU with bf16 tensor cores (compute capability 8.0+)"
    try:
        ext()
    except Exception as e:          # no nvcc, compile error, ...
        return f"could not build: {e!r}"[:500]
    return None


def supports(shape: tuple[int, int], group: int) -> bool:
    N, K = shape
    return group == GROUP and N % 32 == 0 and K % 64 == 0


def fits(cfg: int, K: int) -> bool:
    """Configuration cfg walks K in chunks of 32*GPC."""
    return K % (32 * CONFIGS[cfg][3]) == 0


# ----------------------------------------------------------------------------- the layout
def _pair_k() -> torch.Tensor:
    """[4 (t), 8 (slot)]: the k (within a group of 32) that lane-in-group t keeps in each nibble slot."""
    out = torch.empty(4, 8, dtype=torch.long)
    for t in range(4):
        P = (2 * t, 2 * t + 8, 16 + 2 * t, 24 + 2 * t)
        for i in range(4):
            out[t, i], out[t, i + 4] = P[i], P[i] + 1
    return out


def shuffle_q(q: torch.Tensor, rows: int = 2048, out: torch.Tensor | None = None) -> torch.Tensor:
    """The packed 4-bit matrix in our kernel's order (see `_shuffle_torch`), into `out` if given. On a GPU one Triton
    kernel reads and writes every byte once (Step 91)."""
    if q.device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        w = _shuffle_torch(q, rows)
        return w if out is None else out.copy_(w)
    from .gpu_q4 import _shuffle_kernel          # here: ember.build_kernels imports this module without Triton
    N, KP = q.shape
    NG = KP // 16
    if out is None:
        out = torch.empty(N // 32, NG, 32, 4, dtype=torch.int32, device=q.device)
    _shuffle_kernel[(N // 32, -(-NG // 16))](q, out, NG, KP, BLOCK_G=16, num_warps=4)
    return out


def _shuffle_torch(q: torch.Tensor, rows: int = 2048) -> torch.Tensor:
    """q: uint8 [N, K/2] (Ember's packing: even k in the low nibble) -> int32 [N/32, K/32, 32 lanes, 4 words].
    Done `rows` rows at a time: the int64 working copy of lm_head whole is 1.7 GiB, more than is free once the KV
    pool is set up (Step 83's scoreboard ran out of memory here). Slices of 32 rows are independent."""
    if q.shape[0] > rows:
        return torch.cat([_shuffle_q(q[i:i + rows]) for i in range(0, q.shape[0], rows)])
    return _shuffle_q(q)


def _shuffle_q(q: torch.Tensor) -> torch.Tensor:
    N, KP = q.shape
    K = 2 * KP
    qn = torch.stack([q & 15, q >> 4], dim=-1).reshape(N, K).to(torch.int64)
    NG = K // GROUP
    # [N/32, 4 (word j), 8 (lane/4), NG, 32 (k in group)]
    Q = qn.reshape(N // 32, 4, 8, NG, GROUP)
    Q = Q.permute(0, 3, 2, 1, 4)                         # [N/32, NG, 8 (g), 4 (j), 32]
    idx = _pair_k().to(q.device).reshape(-1)              # 32 = 4 (t) x 8 (slot)
    Q = Q.index_select(-1, idx).reshape(N // 32, NG, 8, 4, 4, 8)       # [.., g, j, t, slot]
    Q = Q.permute(0, 1, 2, 4, 3, 5)                       # [N/32, NG, g, t, j, slot]: lane = 4g + t
    shifts = (4 * torch.arange(8, device=q.device, dtype=torch.int64))
    words = (Q << shifts).sum(-1)                         # [N/32, NG, 8, 4, 4] in 0 .. 2^32-1
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return words.reshape(N // 32, NG, 32, 4).contiguous()


def shuffle_scales(scale: torch.Tensor, mn: torch.Tensor) -> torch.Tensor:
    """fp16 [N, K/32] each -> fp16 [K/32, N/2, 4]: (s[2p], s[2p+1], m[2p], m[2p+1]) per column pair p."""
    s, m = scale.T.contiguous(), mn.T.contiguous()       # [NG, N]
    return torch.stack([s[:, 0::2], s[:, 1::2], m[:, 0::2], m[:, 1::2]], dim=-1).contiguous()


def unshuffle_q(words: torch.Tensor) -> torch.Tensor:
    """The inverse map, written from the PTX manual's B fragment of mma.m16n8k16 (not from shuffle_q), for the
    layout test: words [N/32, NG, 32, 4] -> nibbles [N, K]. Lane l, word j, register i (pair (lo, hi)):
    column n = 8j + l/4 of the slice, k = 16*(i/2) + 8*(i%2) + 2*(l%4) + (0 for lo, 1 for hi)."""
    S, NG = words.shape[:2]
    w = words.to(torch.int64) & 0xFFFFFFFF
    out = torch.empty(S * 32, NG * GROUP, dtype=torch.int64, device=words.device)
    for lane in range(32):
        for j in range(4):
            n = torch.arange(S, device=words.device) * 32 + 8 * j + lane // 4
            word = w[:, :, lane, j]                       # [S, NG]
            for i in range(4):
                v = (word >> (4 * i)) & 0x000F000F
                k = 16 * (i // 2) + 8 * (i % 2) + 2 * (lane % 4)
                ks = torch.arange(NG, device=words.device) * GROUP
                out[n[:, None], (ks + k)[None, :]] = v & 15
                out[n[:, None], (ks + k + 1)[None, :]] = v >> 16
    return out


# ----------------------------------------------------------------------------- the call
def default_split(M: int, N: int, K: int, cfg: int, sms: int) -> int:
    """Split-K so that the grid has about two blocks per SM, keeping >= 2 chunks per block."""
    GPC = CONFIGS[cfg][3]
    blocks = -(-N // block_cols(cfg)) * -(-M // block_rows(cfg))
    chunks = K // (32 * GPC)
    split = 1
    while blocks * split < 2 * sms and chunks // (2 * split) >= 2:
        split *= 2
    return split


@functools.cache
def _no_sums(device) -> torch.Tensor:
    return torch.empty(0, dtype=torch.float32, device=device)


def mm(x: torch.Tensor, parts: tuple, N: int, b: torch.Tensor | None, cfg: int, split: int) -> torch.Tensor:
    """x bf16 [..., K] times the shuffled weight `parts` = (words, scales): bf16 [..., N]."""
    words, scales = parts
    K = x.shape[-1]
    x2 = x.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    if folded(cfg):                             # Step 89: the kernel does not read them
        xsum = _no_sums(x2.device)
    elif x2.is_cuda:                            # Step 88: one small Triton kernel, not PyTorch's generic reduce
        from .gpu_fused import group_sums
        xsum = group_sums(x2, GROUP)
    else:
        xsum = x2.view(M, K // GROUP, GROUP).sum(-1, dtype=torch.float32)
    if split > 1:
        GPC = CONFIGS[cfg][3]
        chunks = K // (32 * GPC)
        per = -(-chunks // split)
        slices = -(-chunks // per)             # as the kernel's grid: every slice is written
        out = torch.empty(slices, M, N, dtype=torch.float32, device=x.device)
        ext().mm(x2, xsum, words, scales, None, out, cfg, split)
        if ONE_SUM:                             # Step 101
            from .gpu_fused import sum_parts
            y = sum_parts(out, b)
        else:
            y = out.sum(0)                      # a fixed order: the same result every run
            y = (y + b.float()).to(torch.bfloat16) if b is not None else y.to(torch.bfloat16)
    else:
        y = torch.empty(M, N, dtype=torch.bfloat16, device=x.device)
        ext().mm(x2, xsum, words, scales, b, y, cfg, 1)
    return y.reshape(*x.shape[:-1], N)
