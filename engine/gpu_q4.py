"""4-bit weights on the GPU (BUILD_LOG Step 61).

Format of one weight matrix W [N, K] (F.linear's layout), made from the original weights by `Q4Weight(w, group)`:
- each row is cut into groups of G weights along K; a group stores an fp16 scale s and an fp16 minimum m and
  4-bit integers q in 0..15, with w ~ q*s + m (round to nearest; s = (max - min) / 15);
- `q`: uint8 [N, K/2], two weights per byte: k = 2j in the low nibble, k = 2j + 1 in the high nibble;
- `scale`, `min`: fp16 [N, K/G].
G = 32: 4 + 32/32 = 5 bits per weight.

One row of x (one user's decode step): `q4_gemv`, Step 60's matrix-vector loop on packed bytes. Per tile it unpacks
both nibbles, multiplies by the even and odd x, adds up each group and accumulates s*sum(q*x) + m*sum(x) per group.
More rows (several users, prompts): `q4_matmul` (Step 63) unpacks a tile of W to bf16 in registers and multiplies on
the tensor cores (tl.dot), so the 4-bit weights are read once for all rows. (Step 61 rebuilt the whole bf16 matrix
first and called cuBLAS: `matmul_kernel = "off"`.)

Debug without a GPU: TRITON_INTERPRET=1 (set before importing); a fixed configuration is used then.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
# EMBER_AUTOTUNE=0: one fixed configuration per kernel, no autotuning (correctness tests: autotuning every test
# shape, group size, batch size and dtype took >20 min on the L4 in Step 63's first run).
AUTOTUNE = os.environ.get("EMBER_AUTOTUNE", "1") != "0"


class Q4Weight:
    """A weight matrix in 4 bits. Called like a matrix in `engine.quant.linear`: y = x @ W.T (+ b)."""

    takes_bias = True      # engine.quant.linear passes the bias in (fused into the kernel)

    def __init__(self, w: torch.Tensor, group: int = 32, method: str = "rtn", H: torch.Tensor | None = None,
                 damp: float = 0.1):
        """method: how q, s, m are chosen (engine/quantize4.py, Step 62): rtn | search | search_w | gptq |
        gptq_search. H: mean x^T x of this matrix's inputs on calibration text (search_w uses its diagonal)."""
        from .quantize4 import quantize
        N, K = w.shape
        if K % group or group % 2:
            raise ValueError(f"K={K} must be a multiple of the (even) group size {group}")
        self.shape, self.group, self.dtype, self.method = (N, K), group, w.dtype, method
        imp = None
        if H is not None and method == "search_w":
            imp = H if H.dim() == 1 else torch.diag(H)       # only the inputs' mean squares are used
        q, self.scale, self.min = quantize(w, group, method, imp=imp, H=H, damp=damp)
        q = q.clone()
        self.q = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
        self.scale, self.min = self.scale.clone().contiguous(), self.min.clone().contiguous()

    @property
    def nbytes(self) -> int:
        return self.q.nbytes + self.scale.nbytes + self.min.nbytes

    @property
    def device(self) -> torch.device:
        return self.q.device

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """The weights as the format represents them: q*s + m (computed in float32), [N, K]."""
        N, K = self.shape
        q = torch.stack([self.q & 15, self.q >> 4], dim=-1).reshape(N, K // self.group, self.group).float()
        return (q * self.scale.float()[..., None] + self.min.float()[..., None]).reshape(N, K).to(dtype)

    def __call__(self, x: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        if x.dim() == 2 and x.shape[0] == 1:
            return q4_gemv(x, self, b)
        if matmul_kernel == "off" or x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return F.linear(x, self.dequantize(x.dtype), b)      # Step 61's way: rebuild the matrix, then cuBLAS
        y = q4_matmul(x.reshape(-1, x.shape[-1]), self, b)        # Step 63
        return y.reshape(*x.shape[:-1], self.shape[0])


CONFIGS = [triton.Config({"BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=3)
           for bn in (4, 8, 16, 32) for bk in (128, 256) for w in (4, 8)]


@triton.jit
def _q4_gemv(x_ptr, q_ptr, s_ptr, m_ptr, b_ptr, y_ptr, N, K: tl.constexpr, G: tl.constexpr,
             HAS_BIAS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KP: tl.constexpr):
    KP: tl.constexpr = K // 2              # bytes per row
    NG: tl.constexpr = K // G              # groups per row
    GP: tl.constexpr = G // 2              # bytes per group
    TG: tl.constexpr = BLOCK_KP // GP      # groups per tile
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    r_ok = rows < N
    rows64 = rows.to(tl.int64)
    acc = tl.zeros([BLOCK_N, TG], dtype=tl.float32)
    for p0 in range(0, KP, BLOCK_KP):
        p = p0 + tl.arange(0, BLOCK_KP)
        p_ok = p < KP
        packed = tl.load(q_ptr + rows64[:, None] * KP + p[None, :], mask=r_ok[:, None] & p_ok[None, :], other=0,
                         eviction_policy="evict_first")
        lo = (packed & 15).to(tl.float32)
        hi = (packed >> 4).to(tl.float32)
        xe = tl.load(x_ptr + 2 * p, mask=p_ok, other=0.0).to(tl.float32)
        xo = tl.load(x_ptr + 2 * p + 1, mask=p_ok, other=0.0).to(tl.float32)
        qx = tl.sum(tl.reshape(lo * xe[None, :] + hi * xo[None, :], (BLOCK_N, TG, GP)), axis=2)   # [BN, TG]
        xs = tl.sum(tl.reshape(xe + xo, (TG, GP)), axis=1)                                         # [TG]
        gi = p0 // GP + tl.arange(0, TG)
        g_ok = r_ok[:, None] & (gi < NG)[None, :]
        s = tl.load(s_ptr + rows64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + rows64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)
        acc += s * qx + m * xs[None, :]
    y = tl.sum(acc, axis=1)
    if HAS_BIAS:
        y += tl.load(b_ptr + rows, mask=r_ok, other=0.0).to(tl.float32)
    tl.store(y_ptr + rows, y.to(y_ptr.dtype.element_ty), mask=r_ok)


_q4_tuned = None       # made on first use on a GPU (the autotuner needs a GPU driver)


def q4_gemv(x: torch.Tensor, w: Q4Weight, b: torch.Tensor | None = None) -> torch.Tensor:
    """x: [1, K] (bf16 / fp16 / fp32); w: Q4Weight [N, K]; b: [N] or None. Returns [1, N] in x's dtype."""
    N, K = w.shape
    if x.numel() != K:
        raise ValueError("q4_gemv needs x [1, K]")
    x = x.reshape(K).contiguous()
    y = torch.empty(1, N, dtype=x.dtype, device=x.device)
    bias = b if b is not None else x
    if INTERPRET or x.device.type != "cuda" or not AUTOTUNE:
        _q4_gemv[(triton.cdiv(N, 16),)](x, w.q, w.scale, w.min, bias, y, N, K=K, G=w.group,
                                       HAS_BIAS=b is not None, BLOCK_N=16, BLOCK_KP=128)
    else:
        global _q4_tuned
        if _q4_tuned is None:
            _q4_tuned = triton.autotune(configs=CONFIGS, key=["N", "K", "G"])(_q4_gemv)
        _q4_tuned[lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)](x, w.q, w.scale, w.min, bias, y, N, K=K,
                                                                    G=w.group, HAS_BIAS=b is not None)
    return y


def tuned_configs() -> dict:
    return {str(k[:3]): str(v) for k, v in getattr(_q4_tuned, "cache", {}).items()} if _q4_tuned else {}


# ----------------------------------------------------------------------------- Step 63: several rows
matmul_kernel = "on"        # "off": Step 61's dequantize + cuBLAS (for comparisons)


def _mm_configs(small_m: bool):
    if small_m:      # decode batches: memory-bound, one 16-row tile of x
        return [triton.Config({"BLOCK_M": 16, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=4, num_stages=st)
                for bn in (32, 64, 128) for bk in (32, 64) for st in (3, 4)]
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=3)
            for bm, w in ((32, 4), (64, 4), (128, 8)) for bn in (64, 128) for bk in (32, 64)]


@triton.jit
def _q4_mm(x_ptr, q_ptr, s_ptr, m_ptr, b_ptr, y_ptr, M, N, MB, K: tl.constexpr, G: tl.constexpr,
           HAS_BIAS: tl.constexpr, IEEE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
           BLOCK_KP: tl.constexpr):
    KP: tl.constexpr = K // 2
    NG: tl.constexpr = K // G
    BK: tl.constexpr = 2 * BLOCK_KP
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok, n_ok = rm < M, rn < N
    rm64, rn64 = rm.to(tl.int64), rn.to(tl.int64)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for p0 in range(0, KP, BLOCK_KP):
        p = p0 + tl.arange(0, BLOCK_KP)
        packed = tl.load(q_ptr + rn64[:, None] * KP + p[None, :], mask=n_ok[:, None] & (p < KP)[None, :], other=0)
        # both nibbles back into k order: byte j holds k = 2j (low) and 2j + 1 (high)
        w = tl.reshape(tl.join(packed & 15, packed >> 4), (BLOCK_N, BK)).to(tl.float32)
        k = 2 * p0 + tl.arange(0, BK)
        k_ok = k < K
        gi = k // G
        s = tl.load(s_ptr + rn64[:, None] * NG + gi[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0.0)
        mn = tl.load(m_ptr + rn64[:, None] * NG + gi[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0.0)
        w = (w * s.to(tl.float32) + mn.to(tl.float32)).to(x_ptr.dtype.element_ty)          # [BN, BK]
        xt = tl.load(x_ptr + rm64[:, None] * K + k[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        if IEEE:
            acc += tl.dot(xt, tl.trans(w), input_precision="ieee")
        else:
            acc += tl.dot(xt, tl.trans(w))
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm64[:, None] * N + rn[None, :], acc.to(y_ptr.dtype.element_ty),
             mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _q4_mm2(x_ptr, q_ptr, s_ptr, m_ptr, b_ptr, y_ptr, M, N, MB, K: tl.constexpr, G: tl.constexpr,
            HAS_BIAS: tl.constexpr, IEEE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
            BLOCK_KP: tl.constexpr):
    """Step 64: no re-interleaving. Byte j of a row holds k = 2j (low nibble) and k = 2j + 1 (high nibble): the low
    nibbles multiply x's even columns, the high nibbles x's odd columns, as two tl.dots of half the depth. Scales and
    minimums are loaded once per group ([BLOCK_N, groups in the tile]) and broadcast over the group's bytes."""
    KP: tl.constexpr = K // 2
    NG: tl.constexpr = K // G
    GP: tl.constexpr = G // 2                  # bytes per group
    TG: tl.constexpr = BLOCK_KP // GP          # groups per tile
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok, n_ok = rm < M, rn < N
    rm64, rn64 = rm.to(tl.int64), rn.to(tl.int64)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for p0 in range(0, KP, BLOCK_KP):
        p = p0 + tl.arange(0, BLOCK_KP)
        p_ok = p < KP
        packed = tl.load(q_ptr + rn64[:, None] * KP + p[None, :], mask=n_ok[:, None] & p_ok[None, :], other=0)
        gi = p0 // GP + tl.arange(0, TG)
        g_ok = n_ok[:, None] & (gi < NG)[None, :]
        s = tl.load(s_ptr + rn64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)[:, :, None]
        mn = tl.load(m_ptr + rn64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)[:, :, None]
        lo = tl.reshape(tl.reshape((packed & 15).to(tl.float32), (BLOCK_N, TG, GP)) * s + mn, (BLOCK_N, BLOCK_KP))
        hi = tl.reshape(tl.reshape((packed >> 4).to(tl.float32), (BLOCK_N, TG, GP)) * s + mn, (BLOCK_N, BLOCK_KP))
        x_row = x_ptr + rm64[:, None] * K + 2 * p[None, :]
        xm = m_ok[:, None] & p_ok[None, :]
        xe = tl.load(x_row, mask=xm, other=0.0)
        xo = tl.load(x_row + 1, mask=xm, other=0.0)
        lo = lo.to(x_ptr.dtype.element_ty)
        hi = hi.to(x_ptr.dtype.element_ty)
        if IEEE:
            acc += tl.dot(xe, tl.trans(lo), input_precision="ieee")
            acc += tl.dot(xo, tl.trans(hi), input_precision="ieee")
        else:
            acc += tl.dot(xe, tl.trans(lo))
            acc += tl.dot(xo, tl.trans(hi))
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm64[:, None] * N + rn[None, :], acc.to(y_ptr.dtype.element_ty),
             mask=m_ok[:, None] & n_ok[None, :])


matmul_version = 2          # Step 64; 1: Step 63's kernel (for comparisons)


def _mm2_configs(small_m: bool, group: int):
    gp = group // 2
    if small_m:
        cfgs = [triton.Config({"BLOCK_M": 16, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=st)
                for bn in (32, 64, 128) for bk in (32, 64, 128) for w, st in ((4, 3), (4, 4), (8, 3))]
    else:
        cfgs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=3)
                for bm, w in ((32, 4), (64, 4), (128, 8)) for bn in (64, 128) for bk in (32, 64)]
    return [c for c in cfgs if c.kwargs["BLOCK_KP"] % gp == 0] or \
        [triton.Config({**c.kwargs, "BLOCK_KP": gp}, num_warps=c.num_warps, num_stages=c.num_stages) for c in cfgs[:4]]


_mm_tuned: dict = {}      # (version, small_m, group) -> autotuner, made on first use on a GPU


def q4_matmul(x: torch.Tensor, w: Q4Weight, b: torch.Tensor | None = None) -> torch.Tensor:
    """x: [M, K] (M >= 1); w: Q4Weight [N, K]; b: [N] or None. Returns x @ W.T (+ b): [M, N] in x's dtype.
    The weights are dequantized tile by tile in registers (to x's dtype, as F.linear on the dequantized matrix
    would see them) and multiplied with tl.dot, accumulating in float32."""
    N, K = w.shape
    M = x.shape[0]
    if x.dim() != 2 or x.shape[1] != K:
        raise ValueError("q4_matmul needs x [M, K]")
    x = x.contiguous()
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    bias = b if b is not None else x
    MB = min(256, triton.next_power_of_2(M))                 # autotuning key: decode batches and prompt sizes
    args = dict(K=K, G=w.group, HAS_BIAS=b is not None, IEEE=x.dtype == torch.float32)
    kernel = _q4_mm2 if matmul_version == 2 else _q4_mm
    if INTERPRET or x.device.type != "cuda" or not AUTOTUNE:
        bkp = 32 if matmul_version == 1 else max(32, w.group // 2)
        kernel[(triton.cdiv(M, 16), triton.cdiv(N, 32))](x, w.q, w.scale, w.min, bias, y, M, N, MB, **args,
                                                         BLOCK_M=16, BLOCK_N=32, BLOCK_KP=bkp)
        return y
    small = MB <= 16
    key = (matmul_version, small, w.group)
    if key not in _mm_tuned:
        cfgs = _mm2_configs(small, w.group) if matmul_version == 2 else _mm_configs(small)
        _mm_tuned[key] = triton.autotune(configs=cfgs, key=["MB", "N", "K", "G"])(kernel)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    _mm_tuned[key][grid](x, w.q, w.scale, w.min, bias, y, M, N, MB, **args)
    return y
    small = MB <= 16
    if small not in _mm_tuned:
        _mm_tuned[small] = triton.autotune(configs=_mm_configs(small), key=["MB", "N", "K", "G"])(_q4_mm)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    _mm_tuned[small][grid](x, w.q, w.scale, w.min, bias, y, M, N, MB, **args)
    return y
