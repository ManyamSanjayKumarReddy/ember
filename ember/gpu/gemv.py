"""Matrix-vector product for one user's decode step (BUILD_LOG Step 60).

y = x @ W.T (+ b) for x [1, K] and W [N, K] (F.linear's layout: each output is one row of W). The work is reading W
once: 1.5 B weights per step for Qwen2.5-1.5B, a few multiply-adds per byte, so the speed is set by memory
bandwidth. One Triton program owns BLOCK_N rows; it walks them BLOCK_K columns at a time, multiplies by the matching
piece of x in float32 and keeps a running [BLOCK_N, BLOCK_K] sum, then adds across columns at the end. The weights are
loaded with "evict first": nothing else this step will read them again, so they should not push x out of the cache.

Block sizes and warps are autotuned per (N, K) on first use: on a GPU that is during the CUDA graph's warm-up, never
inside a recording. Step 61's 4-bit kernel is this loop with the unpacking added.

Debug without a GPU: TRITON_INTERPRET=1 (set before importing); a fixed configuration is used then.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from . import autotune as autotune_cache

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
AUTOTUNE = os.environ.get("EMBER_AUTOTUNE", "1") != "0"     # 0: a fixed configuration (tests)

CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=3)
           for bn in (4, 8, 16, 32) for bk in (256, 512) for w in (4, 8)]


@triton.jit
def _gemv(x_ptr, w_ptr, b_ptr, y_ptr, N, K: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_N: tl.constexpr,
          BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    r_ok = rows < N
    w_rows = w_ptr + rows.to(tl.int64)[:, None] * K
    acc = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        c_ok = cols < K
        x = tl.load(x_ptr + cols, mask=c_ok, other=0.0).to(tl.float32)
        w = tl.load(w_rows + cols[None, :], mask=r_ok[:, None] & c_ok[None, :], other=0.0,
                    eviction_policy="evict_first")
        acc += w.to(tl.float32) * x[None, :]
    y = tl.sum(acc, axis=1)
    if HAS_BIAS:
        y += tl.load(b_ptr + rows, mask=r_ok, other=0.0).to(tl.float32)
    tl.store(y_ptr + rows, y.to(y_ptr.dtype.element_ty), mask=r_ok)


# Made on first use on a GPU: Triton's autotuner needs a GPU driver when it is created.
_gemv_tuned = None


def gemv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    """x: [1, K]; w: [N, K] contiguous, x's dtype; b: [N] or None. Returns [1, N] in w's dtype."""
    N, K = w.shape
    if x.numel() != K or x.dtype != w.dtype or not w.is_contiguous():
        raise ValueError("gemv needs x [1, K] and a contiguous w [N, K] of the same dtype")
    x = x.reshape(K).contiguous()
    y = torch.empty(1, N, dtype=w.dtype, device=w.device)
    bias = b if b is not None else w
    if INTERPRET or w.device.type != "cuda" or not AUTOTUNE:
        _gemv[(triton.cdiv(N, 16),)](x, w, bias, y, N, K, HAS_BIAS=b is not None, BLOCK_N=16, BLOCK_K=256)
    else:
        global _gemv_tuned
        if _gemv_tuned is None:
            _gemv_tuned = triton.autotune(configs=CONFIGS, key=["N", "K"])(_gemv)
            autotune_cache.attach("gemv", _gemv_tuned)         # earlier runs' choices on this GPU (Step 71)
        _gemv_tuned[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)](x, w, bias, y, N, K, HAS_BIAS=b is not None)
    return y


def tuned_configs() -> dict:
    """The configuration autotuning chose for each (N, K) seen so far (for the logs)."""
    return {str(k[:2]): str(v) for k, v in getattr(_gemv_tuned, "cache", {}).items()} if _gemv_tuned else {}


# ----------------------------------------------------------------------------- Step 78: a few rows (2-16 users)
# x [M, K] with M <= 16: the weights are still read once per step, so the speed is still set by memory, but cuBLAS's
# kernels for such thin products reach less of the bandwidth than Step 60's loop does for one row. Same loop, with the
# rows (padded to 16) multiplied on the tensor cores: tl.dot([16, BLOCK_K] x [BLOCK_K, BLOCK_N]).
SMALL_CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=st)
                 for bn in (16, 32, 64) for bk in (128, 256) for w in (4,) for st in (3, 4, 5)]


@triton.jit
def _gemm_small(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K: tl.constexpr, HAS_BIAS: tl.constexpr, IEEE: tl.constexpr,
                BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rm = tl.arange(0, 16)
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok, n_ok = rm < M, rn < N
    w_rows = w_ptr + rn.to(tl.int64)[:, None] * K
    acc = tl.zeros([16, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        c_ok = cols < K
        x = tl.load(x_ptr + rm[:, None] * K + cols[None, :], mask=m_ok[:, None] & c_ok[None, :], other=0.0)
        w = tl.load(w_rows + cols[None, :], mask=n_ok[:, None] & c_ok[None, :], other=0.0,
                    eviction_policy="evict_first")
        if IEEE:
            acc += tl.dot(x, tl.trans(w), input_precision="ieee")
        else:
            acc += tl.dot(x, tl.trans(w))
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(y_ptr.dtype.element_ty),
             mask=m_ok[:, None] & n_ok[None, :])


_small_tuned = None


def gemm_small(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    """x: [M, K] with M <= 16; w: [N, K] contiguous, x's dtype; b: [N] or None. Returns [M, N]."""
    N, K = w.shape
    M = x.shape[0]
    if x.dim() != 2 or M > 16 or x.shape[1] != K or x.dtype != w.dtype or not w.is_contiguous():
        raise ValueError("gemm_small needs x [M <= 16, K] and a contiguous w [N, K] of the same dtype")
    x = x.contiguous()
    y = torch.empty(M, N, dtype=w.dtype, device=w.device)
    bias = b if b is not None else w
    ieee = w.dtype == torch.float32
    if INTERPRET or w.device.type != "cuda" or not AUTOTUNE:
        _gemm_small[(triton.cdiv(N, 32),)](x, w, bias, y, M, N, K, HAS_BIAS=b is not None, IEEE=ieee,
                                          BLOCK_N=32, BLOCK_K=128)
    else:
        global _small_tuned
        if _small_tuned is None:
            _small_tuned = triton.autotune(configs=SMALL_CONFIGS, key=["N", "K"])(_gemm_small)
            autotune_cache.attach("gemm_small", _small_tuned)
        _small_tuned[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)](x, w, bias, y, M, N, K, HAS_BIAS=b is not None,
                                                                       IEEE=ieee)
    return y


timings_small: dict = {}     # key -> (gemm_small µs, cuBLAS µs) of the choices timed in this process


def small_wins(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> bool:
    """Step 78: gemm_small or cuBLAS for this (shape, rows)? Both are timed (as CUDA graph replays) the first time
    the pair is met outside a graph recording; the faster is kept, on disk too (like Step 72's 4-bit choice).
    Not yet timed (e.g. inside a recording): cuBLAS."""
    import torch.nn.functional as F
    from .q4 import _time
    M = 1 << (x.shape[0] - 1).bit_length()        # by power-of-2 bucket: a new row count met while serving (6, 9, ...)
    key = f"{w.shape[0]}x{w.shape[1]}/{M}/{str(w.dtype).split('.')[-1]}"   # must not stop it to time (Step 79b)
    table = autotune_cache.table("gemm_small_or_cublas")
    if key in table:
        return table[key] == "small"
    if INTERPRET or not AUTOTUNE:
        return True               # tests (interpreter, or EMBER_AUTOTUNE=0 on a GPU): always ours
    if w.device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return False
    ours = _time(lambda: gemm_small(x, w, b))
    cub = _time(lambda: F.linear(x, w, b))
    table[key] = "small" if ours < cub else "cublas"
    timings_small[key] = (round(ours * 1e3, 1), round(cub * 1e3, 1))
    return table[key] == "small"
