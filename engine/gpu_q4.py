"""4-bit weights on the GPU (BUILD_LOG Step 61).

Format of one weight matrix W [N, K] (F.linear's layout), made from the original weights by `Q4Weight(w, group)`:
- each row is cut into groups of G weights along K; a group stores an fp16 scale s and an fp16 minimum m and
  4-bit integers q in 0..15, with w ~ q*s + m (round to nearest; s = (max - min) / 15);
- `q`: uint8 [N, K/2], two weights per byte: k = 2j in the low nibble, k = 2j + 1 in the high nibble;
- `scale`, `min`: fp16 [N, K/G].
G = 32: 4 + 32/32 = 5 bits per weight.

One row of x (one user's decode step): `q4_gemv`, Step 60's matrix-vector loop on packed bytes. Per tile it unpacks
both nibbles, multiplies by the even and odd x, adds up each group and accumulates s*sum(q*x) + m*sum(x) per group.
More rows (prefill, several users): the matrix is dequantized to x's dtype and cuBLAS does the matmul (correct, slow;
Step 62 is the kernel for several users).

Debug without a GPU: TRITON_INTERPRET=1 (set before importing); a fixed configuration is used then.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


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
        return F.linear(x, self.dequantize(x.dtype), b)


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
    if INTERPRET or x.device.type != "cuda":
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
