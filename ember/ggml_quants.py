"""Unpacking llama.cpp's weight formats to float32 (numpy, whole tensors at once).

Every format is a fixed byte layout per *block*; a row of a weight matrix is a
sequence of blocks. `raw` is uint8 [..., bytes per row]; we view it as
[n_blocks, bytes per block] and pull each field out by its byte range.

Notation below: q = the small integer stored per weight, d = block scale (f16),
w = the weight we reconstruct. "Sub-block" j = 32 consecutive weights.
"""

from __future__ import annotations

import numpy as np

from .gguf import GGML_TYPES


def _f16(b: np.ndarray) -> np.ndarray:
    """Two bytes per block -> float32 [n_blocks, 1]."""
    return b.copy().view(np.float16).astype(np.float32)


def _nibbles(qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The low 4 bits and the high 4 bits of every byte."""
    return qs & 0x0F, qs >> 4


# ---------------------------------------------------------------- 32-weight blocks
def _q8_0(b):
    # d (f16) | 32 x int8:   w = d * q
    return _f16(b[:, :2]) * b[:, 2:].view(np.int8).astype(np.float32)


def _q4_0(b):
    # d (f16) | 16 bytes:   byte i holds weight i (low nibble) and weight i+16 (high nibble)
    # w = d * (q - 8)        (4 bits = 0..15, shifted to -8..7: symmetric)
    lo, hi = _nibbles(b[:, 2:])
    q = np.concatenate([lo, hi], axis=1).astype(np.int8) - 8
    return _f16(b[:, :2]) * q.astype(np.float32)


def _q4_1(b):
    # d (f16) | m (f16) | 16 bytes as Q4_0:   w = d * q + m   (asymmetric: m = block minimum)
    lo, hi = _nibbles(b[:, 4:])
    q = np.concatenate([lo, hi], axis=1).astype(np.float32)
    return _f16(b[:, :2]) * q + _f16(b[:, 2:4])


def _q5_0(b):
    # d (f16) | qh: 32 bits, the 5th bit of each weight | 16 bytes of low 4 bits as Q4_0
    # w = d * (q - 16)
    qh = b[:, 2:6].copy().view("<u4")                           # [n, 1]
    lo, hi = _nibbles(b[:, 6:])
    low4 = np.concatenate([lo, hi], axis=1)                     # weights 0..31
    bit5 = (qh >> np.arange(32, dtype=np.uint32)) & 1           # bit i of qh -> weight i
    q = (low4 | (bit5 << 4).astype(np.uint8)).astype(np.int8) - 16
    return _f16(b[:, :2]) * q.astype(np.float32)


# --------------------------------------------------------- 256-weight super-blocks
def _k_scales(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q4_K/Q5_K: 12 bytes -> 8 six-bit scales and 8 six-bit mins (one per sub-block).

    bytes 0-3:  scale j (low 6 bits),           top 2 bits = scale j+4's high bits
    bytes 4-7:  min j (low 6 bits),             top 2 bits = min j+4's high bits
    bytes 8-11: scale j+4 low 4 bits | min j+4 low 4 bits << 4
    """
    a, m, c = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    scale = np.concatenate([a & 63, (c & 0x0F) | ((a >> 6) << 4)], axis=1)
    mins = np.concatenate([m & 63, (c >> 4) | ((m >> 6) << 4)], axis=1)
    return scale.astype(np.float32), mins.astype(np.float32)


def _q4_k(b):
    # d (f16) | dmin (f16) | 12 bytes scales/mins | 128 bytes: 4 chunks of 32 bytes,
    # chunk c holds sub-block 2c in its low nibbles and sub-block 2c+1 in its high nibbles.
    # w = d * scale_j * q - dmin * min_j
    n = len(b)
    sc, mn = _k_scales(b[:, 4:16])
    d = (_f16(b[:, 0:2]) * sc)[:, :, None]                      # [n, 8, 1]
    dm = (_f16(b[:, 2:4]) * mn)[:, :, None]
    lo, hi = _nibbles(b[:, 16:].reshape(n, 4, 32))
    q = np.stack([lo, hi], axis=2).reshape(n, 8, 32).astype(np.float32)
    return (d * q - dm).reshape(n, 256)


def _q5_k(b):
    # like Q4_K plus qh (32 bytes): bit c' of qh[l] is the 5th bit of weight l of sub-block c'
    n = len(b)
    sc, mn = _k_scales(b[:, 4:16])
    d = (_f16(b[:, 0:2]) * sc)[:, :, None]
    dm = (_f16(b[:, 2:4]) * mn)[:, :, None]
    qh = b[:, 16:48]                                            # [n, 32]
    lo, hi = _nibbles(b[:, 48:].reshape(n, 4, 32))
    low4 = np.stack([lo, hi], axis=2).reshape(n, 8, 32)
    bit5 = (qh[:, None, :] >> np.arange(8, dtype=np.uint8)[None, :, None]) & 1   # [n, 8, 32]
    q = (low4 | (bit5 << 4)).astype(np.float32)
    return (d * q - dm).reshape(n, 256)


def _q6_k(b):
    # ql (128 bytes: low 4 bits) | qh (64 bytes: high 2 bits) | 16 x int8 scales | d (f16)
    # Two halves of 128 weights; in half h, for l in 0..31:
    #   weight l      : low nibble of ql[64h + l]      | bits 0-1 of qh[32h + l]
    #   weight l + 32 : low nibble of ql[64h + l + 32] | bits 2-3
    #   weight l + 64 : high nibble of ql[64h + l]     | bits 4-5
    #   weight l + 96 : high nibble of ql[64h + l + 32]| bits 6-7
    # w = d * scale_(weight // 16) * (q - 32)           (6 bits = 0..63, symmetric)
    n = len(b)
    ql = b[:, :128].reshape(n, 2, 2, 32)                        # [n, half, first/second 32 bytes, l]
    qh = b[:, 128:192].reshape(n, 2, 1, 32)
    lo, hi = _nibbles(ql)
    low4 = np.concatenate([lo, hi], axis=2)                     # [n, half, 4 groups of 32, l]
    top2 = (qh >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & 3
    q = (low4 | (top2 << 4)).astype(np.int8) - 32
    scales = b[:, 192:208].view(np.int8).astype(np.float32)     # [n, 16]: one per 16 weights
    d = (_f16(b[:, 208:210]) * scales)[:, :, None]              # [n, 16, 1]
    return (d * q.reshape(n, 16, 16).astype(np.float32)).reshape(n, 256)


_BLOCK_DEQUANT = {"Q8_0": _q8_0, "Q4_0": _q4_0, "Q4_1": _q4_1, "Q5_0": _q5_0,
                  "Q4_K": _q4_k, "Q5_K": _q5_k, "Q6_K": _q6_k}


def dequantize(raw: np.ndarray, type_id: int) -> np.ndarray:
    """uint8 [..., bytes per row] of format `type_id` -> float32 [..., weights per row]."""
    t = GGML_TYPES[type_id]
    lead = raw.shape[:-1]
    if t.name == "F32":
        return raw.copy().view(np.float32)
    if t.name == "F16":
        return raw.copy().view(np.float16).astype(np.float32)
    if t.name == "BF16":   # bfloat16 = the top 16 bits of a float32
        return (raw.copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if t.name not in _BLOCK_DEQUANT:
        raise NotImplementedError(f"{t.name} weights aren't supported yet")
    blocks = np.ascontiguousarray(raw).reshape(-1, t.nbytes)
    return _BLOCK_DEQUANT[t.name](blocks).reshape(*lead, -1)
