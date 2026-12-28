"""Weight quantization: store weights as int8 (1 byte) instead of float32 (4 bytes).

Symmetric per-output-channel quantization:
    scale[row] = max(|W[row, :]|) / 127
    Q[row, :]  = round(W[row, :] / scale[row])     (int8 in [-127, 127])
    W         ~= Q * scale

Every "linear" in the model is called through `linear(x, W, b)` below, so a
weight can be a plain float tensor *or* one of these quantized objects.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

QUANT_MODES = ("none", "int8", "gguf")
# none = float weights; int8 = our W8A16 (Stage 3); gguf = a GGUF file's own formats kept packed (Stage 8)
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
    (ember/kernels/int8_linear.cpp). Only the weights are rounded, which costs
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
        from ..kernels import ops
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
        from ..kernels import rust
        if self._w8a8 is None:
            # Per-group weight sums, to undo the kernel's +128 activation offset.
            # torch tensors and numpy arrays share memory: no copies here.
            g = w8a8_group(self.shape[1])
            wsum = rust().w8a8_weight_sums(self.q.numpy(), g)
            self._w8a8 = (self.q.numpy(), self.scale.numpy(), wsum, g)
            self.nbytes += wsum.nbytes
        return self._w8a8

    def _w8a8_linear(self, x: torch.Tensor) -> torch.Tensor:
        from ..kernels import rust
        qn, sn, wsum, g = self.w8a8_args()
        return torch.from_numpy(rust().w8a8_linear(x.contiguous().numpy(), qn, sn, wsum, g))


class Int8Embedding:
    """Embedding table stored as int8; only the looked-up rows are converted."""

    def __init__(self, w: torch.Tensor):
        parts = [quantize_rows(p) for p in w.split(2**15)]      # in parts: the 32-bit copy of a large table is several GB
        self.q, self.scale = (torch.cat(t) for t in zip(*parts))
        self.shape = tuple(w.shape)
        self.nbytes = self.q.nbytes + self.scale.nbytes

    def __getitem__(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.q[tokens].float() * self.scale[tokens, None]


class GGUFLinear:
    """Weights in a GGUF file's own format (Q4_K, Q6_K, Q8_0), kept packed (Stage 8).

    Each part is (raw rows uint8 [n, bytes per row], ggml type id): a zero-copy view
    into the memory-mapped file, or Q4_K repacked at load time (type Q4K_X8, Step 49). Several parts (e.g. Q, K, V in different formats)
    act as one matrix: their outputs are concatenated. The Rust kernel rounds the
    input to int8 (one scale per 32 values) and uses integer dot products (Step 40b).
    """

    def __init__(self, parts: list[tuple]):
        self.parts = parts
        self.shape = (sum(r.shape[0] for r, _ in parts), _row_len(*parts[0]))
        self.nbytes = sum(r.nbytes for r, _ in parts)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from ..kernels import rust
        shape, dtype = x.shape, x.dtype
        xn = x.reshape(-1, shape[-1]).float().contiguous().numpy()
        outs = [rust().quant_linear_q8(xn, r, tid) for r, tid in self.parts]
        out = torch.from_numpy(outs[0] if len(outs) == 1 else np.concatenate(outs, axis=1))
        return out.reshape(*shape[:-1], -1).to(dtype)


class GGUFEmbedding:
    """A packed GGUF embedding table: only the rows of the looked-up tokens are unpacked."""

    def __init__(self, raw: np.ndarray, type_id: int):
        self.raw, self.type_id = raw, type_id
        self.shape = (raw.shape[0], _row_len(raw, type_id))
        self.nbytes = raw.nbytes

    def __getitem__(self, tokens: torch.Tensor) -> torch.Tensor:
        from ..loading.ggml_quants import dequantize
        from ..kernels import rust
        rows = self.raw[np.asarray(tokens).reshape(-1)]
        out = rust().dequantize(rows, self.type_id) if rust_supports(self.type_id) else dequantize(rows, self.type_id)
        return torch.from_numpy(out).reshape(*tokens.shape, -1)


Q4K_X8 = 1012   # our own id: Q4_K repacked with 8 rows interleaved (rust/src/x8.rs, Step 49)
RUST_GGUF_TYPES = (8, 12, 14, Q4K_X8)   # Q8_0, Q4_K, Q6_K: the formats rust/src/kquants.rs implements


def repack(raw: np.ndarray, type_id: int) -> tuple[np.ndarray, int]:
    """Load-time repacking for the prompt kernel (Step 49): Q4_K matrices with a multiple of 8 rows
    become Q4K_X8, the same number of bytes in the same [n, bytes per row] shape. Others are kept."""
    from ..kernels import rust
    if type_id != 12 or raw.shape[0] % 8 or rust() is None or not hasattr(rust(), "repack_q4k_x8"):
        return raw, type_id
    return rust().repack_q4k_x8(np.ascontiguousarray(raw)).reshape(raw.shape), Q4K_X8


def rust_supports(type_id: int) -> bool:
    from ..kernels import rust
    return type_id in RUST_GGUF_TYPES and rust() is not None and hasattr(rust(), "quant_linear_q8")


def _row_len(raw: np.ndarray, type_id: int) -> int:
    from ..loading.gguf import GGML_TYPES
    t = GGML_TYPES[12 if type_id == Q4K_X8 else type_id]
    return raw.shape[1] // t.nbytes * t.block


def fuse(weights: list):
    """Stack weight matrices that share the same input into one (row-wise), so
    several matmuls become a single call. Per-row scales make this exact for int8."""
    if all(isinstance(w, torch.Tensor) for w in weights):
        return torch.cat(weights, dim=0)
    if all(isinstance(w, Int8Linear) for w in weights):
        return Int8Linear(q=torch.cat([w.q for w in weights]),
                          scale=torch.cat([w.scale for w in weights]))
    if all(isinstance(w, GGUFLinear) for w in weights):
        return GGUFLinear([p for w in weights for p in w.parts])
    if all(isinstance(w, (GGUFLinear, Int8Linear)) for w in weights):
        # a GGUF file with some formats the Rust kernels lack: convert those parts' neighbours too
        return fuse([w if isinstance(w, Int8Linear) else Int8Linear(_unpack(w)) for w in weights])
    raise TypeError("cannot fuse a mix of float and quantized weights")


def _unpack(w: "GGUFLinear") -> torch.Tensor:
    from ..loading.ggml_quants import dequantize
    return torch.cat([torch.from_numpy(dequantize(r, tid)) for r, tid in w.parts])


def linear(x: torch.Tensor, w, b: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(w, torch.Tensor):
        return F.linear(x, w, b)
    if getattr(w, "takes_bias", False):     # 4-bit GPU weights (Step 61)
        return w(x, b)
    out = w(x)
    return out if b is None else out + b

