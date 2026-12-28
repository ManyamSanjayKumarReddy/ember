"""Repetition penalty in one kernel (BUILD_LOG Step 86c).

ember/engine/batch_sampler.py's torch version (`torch.where(hit, torch.where(x > 0, x / p, x * p), x)`, after gathering
the sequences' rows of the seen-token mask) made ~6 full passes over the step's [B, V] float32 logits: ~4 ms per step
at 128 users on the L4, a sixth of the whole step. Here each logit and its seen flag are read once and the result
written once, with the same arithmetic (IEEE division, as torch's), so results are bit-identical
(tests/engine/test_batch_sampler.py: test_penalty_kernel_exact).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _penalty(x_ptr, out_ptr, mask_ptr, rows_ptr, pen_ptr, V, mask_stride,
             HAS_ROWS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = cols < V
    p = tl.load(pen_ptr + r).to(tl.float32)
    if HAS_ROWS:
        m = tl.load(rows_ptr + r).to(tl.int64)       # the sequence's slot in the SeenTokens mask
    else:
        m = r
    x = tl.load(x_ptr + r * V + cols, mask=ok, other=0.0)
    xf = x.to(tl.float32)
    hit = (tl.load(mask_ptr + m * mask_stride + cols, mask=ok, other=0) != 0) & (p != 1.0)
    # div_rn: IEEE round-to-nearest, as torch divides (Triton's `/` on float32 is the faster approximate one)
    y = tl.where(xf > 0, tl.math.div_rn(xf, p), xf * p)
    tl.store(out_ptr + r * V + cols, tl.where(hit, y.to(x.dtype), x), mask=ok)


def penalize(logits: torch.Tensor, pen: torch.Tensor, seen: torch.Tensor,
             seen_rows: torch.Tensor | None = None) -> torch.Tensor:
    """logits [B, V] (contiguous, on the GPU); pen [B]; seen: bool mask, [B, V], or [slots, V] with seen_rows [B]
    naming each row's slot. Returns a new tensor."""
    B, V = logits.shape
    out = torch.empty_like(logits)
    mask = seen.view(torch.uint8)
    rows = seen_rows if seen_rows is not None else pen       # not read when HAS_ROWS is False
    BLOCK = 4096
    _penalty[(B, triton.cdiv(V, BLOCK))](logits, out, mask, rows, pen.contiguous(), V, mask.stride(0),
                                         HAS_ROWS=seen_rows is not None, BLOCK=BLOCK, num_warps=8)
    return out


# ----------------------------------------------------------------------------- Step 88: fused greedy sampling
@triton.jit
def _greedy_blocks(x_ptr, x_stride, mask_ptr, rows_ptr, pen_ptr, bv_ptr, bi_ptr, V, mask_stride, NBLK,
                   PEN: tl.constexpr, HAS_ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """Program (row r, block c): the largest penalized score among positions c*BLOCK.. and its first index."""
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    ok = cols < V
    x = tl.load(x_ptr + r * x_stride + cols, mask=ok, other=float("-inf")).to(tl.float32)
    if PEN:
        p = tl.load(pen_ptr + r).to(tl.float32)
        if HAS_ROWS:
            m = tl.load(rows_ptr + r).to(tl.int64)
        else:
            m = r
        hit = (tl.load(mask_ptr + m * mask_stride + cols, mask=ok, other=0) != 0) & (p != 1.0)
        x = tl.where(hit, tl.where(x > 0, tl.math.div_rn(x, p), x * p), x)
    best, idx = tl.max(x, axis=0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(bv_ptr + r * NBLK + c, best)
    tl.store(bi_ptr + r * NBLK + c, c * BLOCK + idx)


@triton.jit
def _greedy_pick(bv_ptr, bi_ptr, out_ptr, NBLK, NB_PAD: tl.constexpr):
    """Row r: the block with the largest score (the first such block, so the first index overall on ties)."""
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, NB_PAD)
    ok = c < NBLK
    v = tl.load(bv_ptr + r * NBLK + c, mask=ok, other=float("-inf"))
    _, j = tl.max(v, axis=0, return_indices=True, return_indices_tie_break_left=True)
    tl.store(out_ptr + r, tl.load(bi_ptr + r * NBLK + j).to(tl.int64))


def greedy(logits: torch.Tensor, pen: torch.Tensor | None = None, seen: torch.Tensor | None = None,
           seen_rows: torch.Tensor | None = None, block: int = 4096) -> torch.Tensor:
    """argmax of each row of the (penalized) logits, as `penalize(logits.float(), ...).argmax(-1)` gives, in one pass
    over the logits (any float dtype; rows may be strided, e.g. the decode graph's bf16 output buffer). int64 [B]."""
    B, V = logits.shape
    assert logits.stride(1) == 1
    nblk = triton.cdiv(V, block)
    bv = torch.empty(B, nblk, dtype=torch.float32, device=logits.device)
    bi = torch.empty(B, nblk, dtype=torch.int32, device=logits.device)
    out = torch.empty(B, dtype=torch.long, device=logits.device)
    has_pen = pen is not None and seen is not None
    mask = seen.view(torch.uint8) if has_pen else bv
    _greedy_blocks[(B, nblk)](logits, logits.stride(0), mask, seen_rows if seen_rows is not None else bv,
                              pen if has_pen else bv, bv, bi, V, mask.stride(0) if has_pen else 0, nblk,
                              PEN=has_pen, HAS_ROWS=seen_rows is not None, BLOCK=block, num_warps=8)
    _greedy_pick[(B,)](bv, bi, out, nblk, NB_PAD=triton.next_power_of_2(nblk))
    return out
