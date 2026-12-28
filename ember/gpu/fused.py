"""Fused small ops of the decode step (BUILD_LOG Step 59).

Step 58's profile: one user's decode step ran 1,078 small kernels (1.94 ms of 14.7) because every PyTorch op is its
own kernel. These three kernels do the same arithmetic, rounding at the same points as PyTorch does, in one kernel
each:

- add_rms_norm:  x = x + delta (rounded to x's dtype), y = rms_norm(x) * weight        one program per row
- rope_kv_write: rotate q and k (RoPE), write the rotated k and v into their KV-pool slots, return q
                                                                                       one program per (row, head)
- silu_mul:      SiLU(gate) * up                                                       one program per (row, chunk)

Debug without a GPU: TRITON_INTERPRET=1 (set before importing) runs them on the CPU; tests/gpu/test_fused_ops.py.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _add_rms_norm(x_ptr, d_ptr, w_ptr, x_out_ptr, y_ptr, eps, N: tl.constexpr, BLOCK: tl.constexpr,
                  HAS_DELTA: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    ok = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=ok, other=0.0).to(tl.float32)
    if HAS_DELTA:
        # The residual stream is stored in the model's dtype: round the sum, as `x = x + delta` does.
        x = x + tl.load(d_ptr + row * N + cols, mask=ok, other=0.0).to(tl.float32)
        x = x.to(x_out_ptr.dtype.element_ty)
        tl.store(x_out_ptr + row * N + cols, x, mask=ok)
        x = x.to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    # rms_norm: normalised in float32, rounded to the model's dtype, then times the weight (rounded again).
    y = (x * inv).to(y_ptr.dtype.element_ty).to(tl.float32)
    y = y * tl.load(w_ptr + cols, mask=ok, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * N + cols, y.to(y_ptr.dtype.element_ty), mask=ok)


def add_rms_norm(x: torch.Tensor, delta: torch.Tensor | None, weight: torch.Tensor,
                 eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """x, delta: [rows, d]. Returns (x + delta, rms_norm(x + delta) * weight); with delta None, (x, rms_norm(x) * w)."""
    rows, d = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    x_out = torch.empty_like(x) if delta is not None else x
    _add_rms_norm[(rows,)](x, delta.contiguous() if delta is not None else x, weight, x_out, y, eps,
                           N=d, BLOCK=triton.next_power_of_2(d), HAS_DELTA=delta is not None)
    return x_out, y


@triton.jit
def _rope_kv_write(qkv_ptr, cos_ptr, sin_ptr, q_out_ptr, k_ptr, v_ptr, wblock_ptr, wslot_ptr,
                   layer, sb, sl, ss, sk, H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    i = tl.arange(0, HALF)
    src = qkv_ptr + n * ((H + 2 * KVH) * D) + h * D
    if h < H + KVH:
        # RoPE on the pair (x[i], x[i + D/2]); the input is in the model's dtype, the tables in float32,
        # so the arithmetic is float32 (as PyTorch's type promotion does), rounded once at the end.
        x1 = tl.load(src + i).to(tl.float32)
        x2 = tl.load(src + HALF + i).to(tl.float32)
        c = tl.load(cos_ptr + n * HALF + i)
        s = tl.load(sin_ptr + n * HALF + i)
        a = x1 * c - x2 * s
        b = x2 * c + x1 * s
        if h < H:
            dst = q_out_ptr + (n * H + h) * D
            tl.store(dst + i, a.to(q_out_ptr.dtype.element_ty))
            tl.store(dst + HALF + i, b.to(q_out_ptr.dtype.element_ty))
        else:
            blk = tl.load(wblock_ptr + n)
            slot = tl.load(wslot_ptr + n)
            dst = k_ptr + blk * sb + layer * sl + slot * ss + (h - H) * sk
            tl.store(dst + i, a.to(k_ptr.dtype.element_ty))
            tl.store(dst + HALF + i, b.to(k_ptr.dtype.element_ty))
    else:
        blk = tl.load(wblock_ptr + n)
        slot = tl.load(wslot_ptr + n)
        dst = v_ptr + blk * sb + layer * sl + slot * ss + (h - H - KVH) * sk
        j = tl.arange(0, D)
        tl.store(dst + j, tl.load(src + j))


def rope_kv_write(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, k_pool: torch.Tensor,
                  v_pool: torch.Tensor, layer: int, write_block: torch.Tensor, write_slot: torch.Tensor,
                  H: int, KVH: int) -> torch.Tensor:
    """qkv: [rows, (H + 2 KVH) * D], one new token per row; cos, sin: float32 [rows, D/2];
    write_block, write_slot: int64 [rows]. Writes row n's rotated keys and values to
    pool[write_block[n], layer, write_slot[n]] and returns the rotated queries [rows, H, D]."""
    rows = qkv.shape[0]
    D = qkv.shape[1] // (H + 2 * KVH)
    if not (k_pool.is_contiguous() and k_pool.stride() == v_pool.stride() and cos.dtype == torch.float32):
        raise ValueError("pool must be contiguous, tables float32")
    qkv, cos, sin = qkv.contiguous(), cos.contiguous(), sin.contiguous()
    q = torch.empty(rows, H, D, dtype=qkv.dtype, device=qkv.device)
    sb, sl, ss, sk, _ = k_pool.stride()
    _rope_kv_write[(rows, H + 2 * KVH)](qkv, cos, sin, q, k_pool, v_pool, write_block, write_slot,
                                        layer, sb, sl, ss, sk, H=H, KVH=KVH, D=D)
    return q


@triton.jit
def _silu_mul(gu_ptr, out_ptr, I, BLOCK: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = cols < I
    g = tl.load(gu_ptr + n * 2 * I + cols, mask=ok, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + n * 2 * I + I + cols, mask=ok, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(out_ptr.dtype.element_ty).to(tl.float32)   # F.silu rounds here
    tl.store(out_ptr + n * I + cols, (s * u).to(out_ptr.dtype.element_ty), mask=ok)


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """gate_up: [rows, 2 I] (gate columns, then up). Returns SiLU(gate) * up: [rows, I]."""
    rows, two_i = gate_up.shape
    I = two_i // 2
    gate_up = gate_up.contiguous()
    out = torch.empty(rows, I, dtype=gate_up.dtype, device=gate_up.device)
    BLOCK = 1024
    _silu_mul[(rows, triton.cdiv(I, BLOCK))](gate_up, out, I, BLOCK=BLOCK)
    return out


def supported(cfg) -> bool:
    """The fused step covers models without per-head q/k norms (Qwen3 has them) and with D a power of two."""
    D = cfg.head_dim
    return D >= 16 and D & (D - 1) == 0


# ----------------------------------------------------------------------------- Step 88: group sums for 4-bit matmuls
@triton.jit
def _group_sums(x_ptr, out_ptr, NG, GROUP: tl.constexpr, BG: tl.constexpr):
    """Program (row, block of BG groups): float32 sums of each GROUP consecutive inputs."""
    r = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1) * BG + tl.arange(0, BG)
    k = tl.arange(0, GROUP)
    ok = g < NG
    x = tl.load(x_ptr + r * NG * GROUP + g[:, None] * GROUP + k[None, :], mask=ok[:, None], other=0.0)
    tl.store(out_ptr + r * NG + g, tl.sum(x.to(tl.float32), axis=1), mask=ok)


def group_sums(x: torch.Tensor, group: int) -> torch.Tensor:
    """x [M, K] contiguous -> float32 [M, K / group]: what `x.view(M, -1, group).sum(-1, dtype=torch.float32)` gives
    (Step 88: PyTorch's generic reduce took ~9.6 µs for 128 x 1,536, 113 times per decode step; this ~2-3 µs)."""
    M, K = x.shape
    NG = K // group
    out = torch.empty(M, NG, dtype=torch.float32, device=x.device)
    BG = 64
    _group_sums[(M, triton.cdiv(NG, BG))](x, out, NG, GROUP=group, BG=BG, num_warps=4)
    return out


# ----------------------------------------------------------------------------- Step 101: the parts of a split 4-bit matmul
@triton.jit
def _sum_parts(parts_ptr, b_ptr, out_ptr, n, N, PARTS: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    """out[i] = parts[0][i] + parts[1][i] + ... (always in this order) + the bias of i's column."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    at = i                                      # 64 bits: 32 parts of a long prompt step are more than 2^31 numbers
    s = tl.load(parts_ptr + at, mask=ok, other=0.0)
    for _ in tl.static_range(1, PARTS):
        at += n
        s += tl.load(parts_ptr + at, mask=ok, other=0.0)
    if HAS_BIAS:
        s += tl.load(b_ptr + i % N, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + i, s.to(out_ptr.dtype.element_ty), mask=ok)


def sum_parts(parts: torch.Tensor, b: torch.Tensor | None, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """parts: float32 [parts, M, N], b: [N] or None. Their sum as `dtype` [M, N], in one kernel instead of PyTorch's two or three
    (sum, bias, conversion): between two kernels of a CUDA graph the GPU waits ~4 µs, and a 4-bit step has 56-84 such sums."""
    S, M, N = parts.shape
    out = torch.empty(M, N, dtype=dtype, device=parts.device)
    BLOCK = 1024
    _sum_parts[(triton.cdiv(M * N, BLOCK),)](parts, b if b is not None else out, out, M * N, N, PARTS=S,
                                             HAS_BIAS=b is not None, BLOCK=BLOCK, num_warps=4)
    return out
