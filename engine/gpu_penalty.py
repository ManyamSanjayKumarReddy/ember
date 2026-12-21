"""Repetition penalty in one kernel (BUILD_LOG Step 86c).

engine/batch_sampler.py's torch version (`torch.where(hit, torch.where(x > 0, x / p, x * p), x)`, after gathering
the sequences' rows of the seen-token mask) made ~6 full passes over the step's [B, V] float32 logits: ~4 ms per step
at 128 users on the L4, a sixth of the whole step. Here each logit and its seen flag are read once and the result
written once, with the same arithmetic (IEEE division, as torch's), so results are bit-identical
(tests/test_batch_sampler.py: test_penalty_kernel_exact).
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
