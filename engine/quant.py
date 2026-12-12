"""Weight quantization: store weights as int8 (1 byte) instead of float32 (4 bytes).

Symmetric per-output-channel quantization:
    scale[row] = max(|W[row, :]|) / 127
    Q[row, :]  = round(W[row, :] / scale[row])     (int8 in [-127, 127])
    W         ~= Q * scale

Every "linear" in the model is called through `linear(x, W, b)` below, so a
weight can be a plain float tensor *or* one of these quantized objects.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

QUANT_MODES = ("none", "int8")  # int8 = W8A16 (weights int8, math in float32)
SMALL_M = 16   # up to this many rows use the small-batch kernel (measured: BUILD_LOG Step 21)
# How int8 layers handle prompt chunks (more than SMALL_M rows):
#   w8a16: C++, weights -> float32 tiles + MKL (exact same math as decode)
#   w8a8:  Rust AVX-VNNI kernel, activations rounded to int8 too, one scale per
#          group of values; whole layers in Rust (2-2.6x faster prompts, +0.5%
#          perplexity; BUILD_LOG Steps 33-36). The default when available ("auto").
PREFILL_MODES = ("w8a16", "w8a8")


def w8a8_group(k: int) -> int | None:
    """Activation group size for a layer with k inputs (None: W8A8 not possible)."""
    for g in (128, 64, 32):
        if k % g == 0:
            return g
    return None


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (int8 matrix, float32 scale per row)."""
    w = w.float()
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


class Int8Linear:
    """W8A16: int8 weights, float32 activations, using our C++ kernel
    (engine/kernels/int8_linear.cpp). Only the weights are rounded, which costs
    ~0.05% perplexity (BUILD_LOG Step 13), unlike W8A8 (FBGEMM), which failed."""

    def __init__(self, w: torch.Tensor | None = None, *, q=None, scale=None):
        if w is not None:
            q, scale = quantize_rows(w)
        self.q, self.scale = q, scale
        self.shape = tuple(q.shape)
        self.nbytes = self.q.nbytes + self.scale.nbytes
        self.prefill = "w8a16"      # see PREFILL_MODES; set by Transformer.load
        self._w8a8 = None           # (group, weight group sums), made on first W8A8 call

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from .kernels import ops
        shape, dtype = x.shape, x.dtype
        x = x.reshape(-1, shape[-1]).float()
        if self.prefill == "w8a8" and x.shape[0] > SMALL_M:
            out = self._w8a8_linear(x)
        else:
            # The C++ side picks the path from the number of rows M: a streaming
            # kernel for M=1, a small-batch kernel for M <= SMALL_M, tile+BLAS above.
            out = ops().int8_linear(x, self.q, self.scale, SMALL_M)
        return out.reshape(*shape[:-1], -1).to(dtype)

    def w8a8_args(self) -> tuple:
        """(q, scale, wsum, group) as numpy arrays, the form the Rust kernels take."""
        from .kernels import rust
        if self._w8a8 is None:
            # Per-group weight sums, to undo the kernel's +128 activation offset.
            # torch tensors and numpy arrays share memory: no copies here.
            g = w8a8_group(self.shape[1])
            wsum = rust().w8a8_weight_sums(self.q.numpy(), g)
            self._w8a8 = (self.q.numpy(), self.scale.numpy(), wsum, g)
            self.nbytes += wsum.nbytes
        return self._w8a8

    def _w8a8_linear(self, x: torch.Tensor) -> torch.Tensor:
        from .kernels import rust
        qn, sn, wsum, g = self.w8a8_args()
        return torch.from_numpy(rust().w8a8_linear(x.contiguous().numpy(), qn, sn, wsum, g))


class Int8Embedding:
    """Embedding table stored as int8; only the looked-up rows are converted."""

    def __init__(self, w: torch.Tensor):
        self.q, self.scale = quantize_rows(w)
        self.shape = tuple(w.shape)
        self.nbytes = self.q.nbytes + self.scale.nbytes

    def __getitem__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.q[tokens].float() * self.scale[tokens, None]


def fuse(weights: list):
    """Stack weight matrices that share the same input into one (row-wise), so
    several matmuls become a single call. Per-row scales make this exact for int8."""
    if all(isinstance(w, torch.Tensor) for w in weights):
        return torch.cat(weights, dim=0)
    if all(isinstance(w, Int8Linear) for w in weights):
        return Int8Linear(q=torch.cat([w.q for w in weights]),
                          scale=torch.cat([w.scale for w in weights]))
    raise TypeError("cannot fuse a mix of float and int8 weights")


def linear(x: torch.Tensor, w, b: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(w, torch.Tensor):
        return F.linear(x, w, b)
    out = w(x)
    return out if b is None else out + b

