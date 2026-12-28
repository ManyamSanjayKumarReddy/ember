"""Triton kernels that read the 4-bit weights in our CUDA kernel's order (BUILD_LOG Step 100).

Before, a matrix lay on the GPU up to three times: rows of packed bytes (ember/gpu/q4.py), tinygemm's layout and the
order of ember/kernels/q4_marlin.cu. With the two kernels here the last one is enough:
- `slices_mm`: 1-8 rows of x, where reading the weights is what takes time;
- `slices_unpack`: the matrix as bf16, for prompt steps with so many rows that cuBLAS on plain weights is fastest.

The order (the CUDA file's header): 32 output columns are a slice; per slice and group of 32 k there are 128 words of 8
nibbles. Word w = 4 * lane + j with lane = 4 * g + t holds column 8j + g of the slice, and its nibble i is
k = 8 * (i % 4) + 2t + i // 4 of the group. Scales: fp16 [groups, N/2, 4], (s, s', m, m') per pair of columns.

Debug without a GPU: TRITON_INTERPRET=1 (set before importing); a fixed configuration is used then.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from . import autotune as autotune_cache

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
AUTOTUNE = os.environ.get("EMBER_AUTOTUNE", "1") != "0"
MAX_ROWS = 8

CONFIGS = [triton.Config({"BLOCK_S": bs, "BLOCK_G": bg}, num_warps=w)
           for bs, bg, w in ((1, 2, 4), (1, 4, 4), (1, 4, 8), (1, 8, 8), (2, 2, 4), (2, 2, 8), (2, 4, 8), (4, 1, 4),
                             (4, 2, 8), (1, 8, 4), (2, 4, 4), (1, 2, 8))]


@triton.jit
def _slices_mm(x_ptr, w_ptr, s_ptr, b_ptr, y_ptr, N, NG, ROWS: tl.constexpr, HAS_BIAS: tl.constexpr,
               BLOCK_S: tl.constexpr, BLOCK_G: tl.constexpr):
    """x as 32-bit words: two neighbouring bf16 each (k even in the low half). One program: BLOCK_S slices, all groups.
    Every word keeps its own running sum (scale and minimum depend on the column only), so nothing is exchanged between
    threads until the end."""
    sl = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    s_ok = (sl * 32 < N)[:, None, None]
    ww = tl.arange(0, 128)
    j, lane = ww & 3, ww >> 2
    t, g = lane & 3, lane >> 2
    pair, odd = 4 * j + (g >> 1), g & 1
    r = tl.arange(0, ROWS)[:, None, None, None]
    acc = tl.zeros([ROWS, BLOCK_S, BLOCK_G, 128], dtype=tl.float32)
    for g0 in range(0, NG, BLOCK_G):
        ng = g0 + tl.arange(0, BLOCK_G)
        ok = s_ok & (ng < NG)[None, :, None]
        at = (sl.to(tl.int64)[:, None] * NG + ng[None, :])[:, :, None] * 128 + ww[None, None, :]
        w = tl.load(w_ptr + at, mask=ok, other=0, eviction_policy="evict_first")
        sa = (ng.to(tl.int64)[None, :, None] * (N // 2) + sl[:, None, None] * 16 + pair[None, None, :]) * 4 + odd[None, None, :]
        s = tl.load(s_ptr + sa, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)[None]
        m = tl.load(s_ptr + sa + 2, mask=ok, other=0.0, eviction_policy="evict_first").to(tl.float32)[None]
        xa = x_ptr + r.to(tl.int64) * (NG * 16) + ng[None, None, :, None] * 16 + t[None, None, None, :]
        x_ok = (ng < NG)[None, None, :, None]
        dot = tl.zeros([ROWS, BLOCK_S, BLOCK_G, 128], dtype=tl.float32)
        xs = tl.zeros([ROWS, 1, BLOCK_G, 128], dtype=tl.float32)
        for i in tl.static_range(4):
            v = tl.load(xa + 4 * i, mask=x_ok, other=0)
            x0 = (v << 16).to(tl.float32, bitcast=True)
            x1 = (v & -65536).to(tl.float32, bitcast=True)
            # 0x4B000000 | q is the float 2^23 + q: no integer-to-float instruction
            q0 = (((w >> (4 * i)) & 15) | 0x4B000000).to(tl.float32, bitcast=True) - 8388608.0
            q1 = (((w >> (4 * i + 16)) & 15) | 0x4B000000).to(tl.float32, bitcast=True) - 8388608.0
            dot += q0[None] * x0 + q1[None] * x1
            xs += x0 + x1
        acc += s * dot + m * xs
    a = tl.sum(acc, axis=2)                                                        # over the groups of a tile
    y = tl.sum(tl.reshape(a, (ROWS, BLOCK_S, 8, 4, 4)), axis=3)                    # over t: [rows, slices, g, j]
    col = sl[:, None, None] * 32 + 8 * tl.arange(0, 4)[None, None, :] + tl.arange(0, 8)[None, :, None]
    c_ok = col < N
    if HAS_BIAS:
        y += tl.load(b_ptr + col, mask=c_ok, other=0.0).to(tl.float32)[None]
    tl.store(y_ptr + r.to(tl.int64) * N + col[None], y.to(y_ptr.dtype.element_ty), mask=c_ok[None])


_tuned = None


def slices_mm(x: torch.Tensor, parts: tuple[torch.Tensor, torch.Tensor], N: int, b: torch.Tensor | None = None,
              config: tuple[int, int, int] | None = None) -> torch.Tensor:
    """x bf16 [1-8 rows, K] times the weights `parts` = (words, scales) of ember/gpu/q4_marlin.py: bf16 [rows, N].
    config: (BLOCK_S, BLOCK_G, warps), else the one chosen by timing."""
    words, scales = parts
    M, K = x.shape
    rows = 1 << (M - 1).bit_length()
    if x.dtype != torch.bfloat16 or rows > MAX_ROWS:
        raise ValueError("slices_mm needs bf16 x with 1-8 rows")
    if rows != M:
        x = torch.cat([x, x[-1:].expand(rows - M, K)])
    x = x.contiguous().view(torch.int32)
    y = torch.empty(rows, N, dtype=torch.bfloat16, device=x.device)
    args = (x, words, scales, b if b is not None else y, y, N, K // 32)
    kw = dict(ROWS=rows, HAS_BIAS=b is not None)
    if config is None and (INTERPRET or not AUTOTUNE):
        config = (2, 2, 4)
    if config is not None:
        bs, bg, warps = config
        _slices_mm[(-(-(N // 32) // bs),)](*args, **kw, BLOCK_S=bs, BLOCK_G=bg, num_warps=warps)
    else:
        global _tuned
        if _tuned is None:
            _tuned = triton.autotune(configs=CONFIGS, key=["N", "NG", "ROWS"])(_slices_mm)
            autotune_cache.attach("q4_slices", _tuned)
        _tuned[lambda meta: (triton.cdiv(N // 32, meta["BLOCK_S"]),)](*args, **kw)
    return y if rows == M else y[:M]


@triton.jit
def _slices_unpack(w_ptr, s_ptr, out_ptr, N, NG, BLOCK_G: tl.constexpr):
    """out[column, k] = q * s + m (float32 arithmetic, rounded once), as `gpu_q4._q4_unpack` gives it."""
    sl = tl.program_id(0)
    ng = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)
    ok = (ng < NG)[:, None]
    ww = tl.arange(0, 128)
    j, lane = ww & 3, ww >> 2
    t, g = lane & 3, lane >> 2
    col = (sl * 32 + 8 * j + g).to(tl.int64)
    w = tl.load(w_ptr + (sl.to(tl.int64) * NG + ng)[:, None] * 128 + ww[None, :], mask=ok, other=0)
    sa = (ng.to(tl.int64)[:, None] * (N // 2) + (col >> 1)[None, :]) * 4 + (g & 1)[None, :]
    s = tl.load(s_ptr + sa, mask=ok, other=0.0).to(tl.float32)
    m = tl.load(s_ptr + sa + 2, mask=ok, other=0.0).to(tl.float32)
    q = ((w[:, :, None] >> (4 * tl.arange(0, 8))[None, None, :]) & 15).to(tl.float32)
    v = (q * s[:, :, None] + m[:, :, None]).to(out_ptr.dtype.element_ty)
    # [groups, g, t, j, i // 4, i % 4] -> rows 8j + g, columns 32 * group + 8 * (i % 4) + 2t + i // 4, so that a thread writes
    # neighbours (Step 100: single scattered numbers made a 512-row step of the 1.5B 42% slower)
    v = tl.permute(tl.reshape(v, (BLOCK_G, 8, 4, 4, 2, 4)), (3, 1, 0, 5, 2, 4))
    rows = (sl * 32 + tl.arange(0, 32)).to(tl.int64)
    k = tl.program_id(1) * BLOCK_G * 32 + tl.arange(0, BLOCK_G * 32)
    tl.store(out_ptr + rows[:, None] * (NG * 32) + k[None, :], tl.reshape(v, (32, BLOCK_G * 32)), mask=(k < NG * 32)[None, :])


def slices_unpack(parts: tuple[torch.Tensor, torch.Tensor], out: torch.Tensor) -> torch.Tensor:
    """The matrix [N, K] written into `out` (bf16, or float32 for tests)."""
    N, K = out.shape
    _slices_unpack[(N // 32, -(-(K // 32) // 8))](parts[0], parts[1], out, N, K // 32, BLOCK_G=8, num_warps=4)
    return out
