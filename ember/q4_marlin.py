"""Step 82: Ember's Marlin-style 4-bit matmul (CUDA, engine/kernels/q4_marlin.cu).

`shuffle(q, scale, min)` rearranges a Q4Weight's parts once into the kernel's layout (the CUDA file's header gives
the map); `mm(x, parts, bias, cfg, split)` multiplies. Which configuration and split-K to use is chosen by timing
(engine/gpu_q4.py, `Q4Weight._marlin_wins`).

Step 85: the images ship it prebuilt (`python -m engine.build_kernels`, in Dockerfile.cuda's `kernels` stage), in
engine/kernels/prebuilt/ (or $EMBER_KERNELS_DIR), with the torch version it was built against. That file is used when
the running torch is the same version; otherwise, or when there is none, the kernel is built on first use with PyTorch's
JIT loader (nvcc and ninja needed; ~1 min, then cached in ~/.cache/torch_extensions). nvcc must match the CUDA version
PyTorch was built for: if CUDA_HOME is not set, Ember uses /usr/local/cuda-<that version> when it exists (the score
image also has SGLang's CUDA 13.0 at /usr/local/cuda).
"""
from __future__ import annotations

import functools
import importlib.util
import json
import os
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent / "kernels" / "q4_marlin.cu"
SOURCES = [SRC, SRC.with_name("mxfp4_mm.cu")]             # one module; Step 106 added gpt-oss's experts
NAME = "ember_q4_marlin"
FLAGS = ["-O3", "-std=c++17", "--expt-relaxed-constexpr"]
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


def prebuilt_dir() -> Path:
    return Path(os.environ.get("EMBER_KERNELS_DIR") or Path(__file__).resolve().parent / "kernels" / "prebuilt")


def _load_prebuilt():
    """The shipped module, if there is one built against this exact torch (the C++ ABI is per torch version)."""
    d = prebuilt_dir()
    so, meta = d / f"{NAME}.so", d / f"{NAME}.json"
    if not so.exists() or not meta.exists():
        return None
    m = json.loads(meta.read_text())
    if m.get("torch") != torch.__version__ or m.get("source_sha256") != source_sha256():
        return None                  # another torch (ABI), or the .cu changed since it was built
    spec = importlib.util.spec_from_file_location(NAME, so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(out: Path | None = None, archs: str | None = None, verbose: bool = False):
    """Compile with PyTorch's JIT loader; into `out` (the prebuilt directory) when given. No GPU needed with archs."""
    home = _cuda_home()
    if home:
        os.environ["CUDA_HOME"] = home
        os.environ["PATH"] = f"{home}/bin:" + os.environ.get("PATH", "")
    import torch.utils.cpp_extension as ce
    if home:
        ce.CUDA_HOME = home          # read when the module was imported; may have been imported before
    if archs:
        os.environ["TORCH_CUDA_ARCH_LIST"] = archs
    else:
        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    kw = {}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        kw["build_directory"] = str(out)
    return ce.load(name=NAME, sources=[str(f) for f in SOURCES], verbose=verbose, extra_cuda_cflags=FLAGS, **kw)


@functools.cache
def ext():
    """The compiled module: the prebuilt one when it matches this torch, else built now (first call only)."""
    return _load_prebuilt() or build(verbose=os.environ.get("EMBER_BUILD_VERBOSE") == "1")


def source() -> str:
    """Where ext() came from, for logs and tests: 'prebuilt' or 'jit'."""
    return "prebuilt" if _load_prebuilt() is not None else "jit"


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
    from .gpu_q4 import _shuffle_kernel          # here: engine.build_kernels imports this module without Triton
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
