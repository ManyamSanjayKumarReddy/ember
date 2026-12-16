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

from . import autotune_cache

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
