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

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from .kernels import ops
        shape, dtype = x.shape, x.dtype
        x = x.reshape(-1, shape[-1]).float()
        if x.shape[0] == 1:   # decode: the hot path, keep it as short as possible
            return ops().int8_linear(x, self.q, self.scale).reshape(*shape[:-1], -1).to(dtype)
        if x.shape[0] <= 4:
            # Few rows: the streaming (decode) kernel, once per row, beats the tile path.
            out = torch.cat([ops().int8_linear(row, self.q, self.scale)
                             for row in x.split(1)])
        else:
            out = ops().int8_linear(x, self.q, self.scale)
        return out.reshape(*shape[:-1], -1).to(dtype)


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

