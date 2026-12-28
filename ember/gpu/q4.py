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
Many rows (prompts; from 32 rows for matrices whose bf16 copy fits in the L2, else from 256: `Q4Weight.unpacks`):
`q4_unpack` (Steps 64b-c) writes the matrix once as bf16 into a scratch buffer and cuBLAS multiplies at full speed;
there the arithmetic, not the bytes, sets the time.
On the CPU (no interpreter) a Q4Weight is multiplied by its dequantized matrix: a slow reference path.

Debug without a GPU: TRITON_INTERPRET=1 (set before importing); a fixed configuration is used then.
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import autotune as autotune_cache

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
# EMBER_AUTOTUNE=0: one fixed configuration per kernel, no autotuning (correctness tests: autotuning every test
# shape, group size, batch size and dtype took >20 min on the L4 in Step 63's first run).
AUTOTUNE = os.environ.get("EMBER_AUTOTUNE", "1") != "0"


class Q4Weight:
    """A weight matrix in 4 bits. Called like a matrix in `ember.quant.linear.linear`: y = x @ W.T (+ b)."""

    takes_bias = True      # ember.quant.linear.linear passes the bias in (fused into the kernel)
    keep = None            # Step 91: moves a derived layout to where it can sleep (ember/hosting/sleep.py)
    single = False         # Step 100: only our CUDA kernel's layout exists (`to_single`)

    def __init__(self, w: torch.Tensor, group: int = 32, method: str = "rtn", H: torch.Tensor | None = None,
                 damp: float = 0.1):
        """method: how q, s, m are chosen (ember/quant/quantize4.py, Step 62): rtn | search | search_w | gptq |
        gptq_search. H: mean x^T x of this matrix's inputs on calibration text (search_w uses its diagonal)."""
        from ..quant.quantize4 import quantize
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
        return sum(t.nbytes for t in (self._marlin if self.single else (self.q, self.scale, self.min)))

    @property
    def device(self) -> torch.device:
        return (self._marlin[0] if self.single else self.q).device

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """The weights as the format represents them: q*s + m (computed in float32), [N, K]."""
        N, K = self.shape
        if self.single:
            from .q4_slices import slices_unpack
            return slices_unpack(self._marlin, torch.empty(N, K, dtype=torch.float32, device=self.device)).to(dtype)
        q = torch.stack([self.q & 15, self.q >> 4], dim=-1).reshape(N, K // self.group, self.group).float()
        return (q * self.scale.float()[..., None] + self.min.float()[..., None]).reshape(N, K).to(dtype)

    def __call__(self, x: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        if self.single:
            return self._single_mm(x, b)
        if self.q.device.type == "cpu" and not INTERPRET:
            return F.linear(x, self.dequantize(x.dtype), b)      # no GPU: the slow reference path
        rows = x.numel() // x.shape[-1]
        if marlin != "off":                                       # Step 82: our CUDA kernel, chosen by timing
            pick = self._marlin_pick(rows, x, b)
            if pick is not None:
                marlin_calls[0] += 1
                return self.marlin_mm(x, b, pick)
        return self._rest(x, b, rows)

    def _rest(self, x: torch.Tensor, b: torch.Tensor | None, rows: int) -> torch.Tensor:
        """Every choice before Step 82."""
        if tinygemm != "off" and self._tiny_wins(rows, x, b):            # Step 80c: pre-shuffled layout, PyTorch's kernel
            return self.tiny_mm(x, b)
        if x.dim() == 2 and x.shape[0] == 1:
            return q4_gemv(x, self, b)
        if matmul_kernel == "off" or x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return F.linear(x, self.dequantize(x.dtype), b)      # Step 61's way: rebuild the matrix, then cuBLAS
        if self.unpacks(rows, x.dtype, x, b):                     # Steps 64b-c, 72: unpack once, then cuBLAS
            return F.linear(x, q4_unpack(self, x.dtype), b)
        y = q4_matmul(x.reshape(-1, x.shape[-1]), self, b)        # Step 63-64
        return y.reshape(*x.shape[:-1], self.shape[0])

    def unpacks(self, rows: int, dtype: torch.dtype, x: torch.Tensor | None = None,
                b: torch.Tensor | None = None) -> bool:
        """Unpack + cuBLAS for these rows, or our kernel? Step 64c's rule: from `unpack_small_from` rows if the
        unpacked copy fits in the L2 (it is then read back from the cache), else from `unpack_from` (it costs a full
        write and read). Step 72: between `choose_from` and `unpack_from` rows, both are timed on x the first time a
        (shape, row bucket) is met outside a CUDA graph recording, and the faster one is kept (on disk too)."""
        fits = self.shape[0] * self.shape[1] * torch.tensor([], dtype=dtype).element_size() <= l2_bytes
        start = unpack_small_from if fits else unpack_from
        rule = bool(start) and rows >= start
        if not choose or not start or not choose_from <= rows < unpack_from or x is None or x.device.type != "cuda":
            return rule
        MB = triton.next_power_of_2(rows)
        key = f"{self.shape[0]}x{self.shape[1]}/g{self.group}/{MB}/{str(dtype).split('.')[-1]}"
        table = _choices()
        if key in table:
            return table[key] == "unpack"
        if not AUTOTUNE or torch.cuda.is_current_stream_capturing():
            return rule
        x2 = x.reshape(-1, x.shape[-1])
        kernel = _time(lambda: q4_matmul(x2, self, b))
        unpack = _time(lambda: F.linear(x2, q4_unpack(self, x.dtype), b))
        table[key] = "unpack" if unpack < kernel else "kernel"
        timings[key] = (round(kernel * 1e3, 1), round(unpack * 1e3, 1))     # µs, for the build log
        return table[key] == "unpack"

    # ------------------------------------------------------------------ Step 100: one layout for every step
    def to_single(self) -> "Q4Weight":
        """Keep only our CUDA kernel's layout. Before, the weights lay on the GPU in three."""
        from . import q4_marlin
        self._marlin = (q4_marlin.shuffle_q(self.q), q4_marlin.shuffle_scales(self.scale, self.min))
        self.q = self.scale = self.min = None
        self.single = True
        return self

    def packed(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(q, scale, min) as in the file."""
        if not self.single:
            return self.q, self.scale, self.min
        from . import q4_marlin
        words, sc = self._marlin
        qn = q4_marlin.unshuffle_q(words).to(torch.uint8)
        s = torch.stack([sc[..., 0], sc[..., 1]], dim=-1).flatten(1).T.contiguous()
        m = torch.stack([sc[..., 2], sc[..., 3]], dim=-1).flatten(1).T.contiguous()
        return (qn[:, 0::2] | (qn[:, 1::2] << 4)).contiguous(), s, m

    def _single_mm(self, x: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        from . import q4_marlin
        from .q4_slices import slices_mm
        x2 = x.reshape(-1, x.shape[-1])
        N = self.shape[0]
        pick = self._single_pick(x2, b)
        if pick == "slices":
            y = slices_mm(x2, self._marlin, N, b)
        elif pick == "unpack":
            y = F.linear(x2, self._unpacked(), b)
        else:
            marlin_calls[0] += 1
            y = q4_marlin.mm(x2, self._marlin, N, b, *pick)
        return y.reshape(*x.shape[:-1], N)

    def _unpacked(self) -> torch.Tensor:
        """As bf16 in the scratch buffer for this shape: use it right away."""
        from .q4_slices import slices_unpack
        key = (*self.shape, torch.bfloat16, self.device)
        if key not in _scratch:
            _scratch[key] = torch.empty(*self.shape, dtype=torch.bfloat16, device=self.device)
        return slices_unpack(self._marlin, _scratch[key])

    def _single_pick(self, x: torch.Tensor, b: torch.Tensor | None):
        """"slices", "unpack" or our CUDA kernel's (configuration, split) for this shape and number of rows: from the tables, else
        timed once (never inside a recording)."""
        from . import q4_marlin
        from .q4_slices import MAX_ROWS, slices_mm
        N, K = self.shape
        rows = x.shape[0]
        MB = triton.next_power_of_2(rows)
        key = f"{N}x{K}/{MB}"
        table = autotune_cache.table("q4_single")
        choice = table.get(key)
        if choice is None and rows >= MARLIN_MIN_ROWS:              # what Steps 82-95b found, where it still holds
            old = autotune_cache.table("q4_marlin").get(f"{N}x{K}/g{self.group}/{MB}")
            choice = old if old != "ours" else None                 # "ours" meant kernels that need the other layouts
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        if choice is None and (not AUTOTUNE or torch.cuda.is_current_stream_capturing()):
            if rows <= MAX_ROWS:
                return "slices"
            if rows > 1024:
                return "unpack"
            cfg = 0 if q4_marlin.fits(0, K) else 5
            return cfg, q4_marlin.default_split(MB, N, K, cfg, sms)
        if choice is None:
            times = {}
            if rows <= MAX_ROWS:
                times["slices"] = _time(lambda: slices_mm(x, self._marlin, N, b))
            if rows >= 128:
                times["unpack"] = _time(lambda: F.linear(x, self._unpacked(), b))
            # folded: 2.7 times the rounding error (Step 100), and with few rows no faster
            can = [c for c in range(len(q4_marlin.CONFIGS)) if q4_marlin.fits(c, K) and not (rows <= 16 and q4_marlin.folded(c))]
            low = min(q4_marlin.block_rows(c) for c in can)         # (K = 2,880 fits only blocks of 64 rows or more: Step 109b)
            for cfg in can:
                if q4_marlin.block_rows(cfg) > max(32, 2 * MB, low):
                    continue
                for split in sorted({1, q4_marlin.default_split(rows, N, K, cfg, sms)}):
                    times[f"c{cfg}s{split}"] = _time(lambda: q4_marlin.mm(x, self._marlin, N, b, cfg, split))
            choice = table[key] = min(times, key=times.get)
            single_timings[key] = {k: round(v * 1e3, 1) for k, v in sorted(times.items(), key=lambda kv: kv[1])[:4]}
        if choice in ("slices", "unpack"):
            return choice
        cfg, split = choice[1:].split("s")
        return int(cfg), int(split)

    # ------------------------------------------------------------------ Step 80c: tinygemm (Marlin's idea)
    def tiny_ready(self) -> bool:
        """Can tinygemm take this matrix (group size, shape), and is its layout built (built here if possible)?"""
        N, K = self.shape
        if getattr(self, "_tiny", None) is not None:
            return True
        inner = next((i for i in (8, 4, 2) if K % (16 * i) == 0), None)   # K tiles per pre-shuffled block
        if (self.group not in (32, 64, 128, 256) or inner is None or N % 8
                or self.q.device.type != "cuda" or torch.cuda.is_current_stream_capturing()):
            return False
        self._tiny = self._make_tiny(inner)
        self._tiny_inner = inner
        if self.keep is not None:
            self._tiny = self.keep(self._tiny)
        return True

    def _make_tiny(self, inner: int) -> tuple[torch.Tensor, torch.Tensor]:
        swapped = ((self.q & 15) << 4) | (self.q >> 4)             # tinygemm: even column in the high nibble
        packed = torch.ops.aten._convert_weight_to_int4pack(swapped.contiguous(), inner)
        s32 = self.scale.float()
        zero = self.min.float() + 8 * s32                            # (q - 8) * s + zero = q * s + m
        sz = torch.stack([s32, zero], dim=-1).to(torch.bfloat16)    # [N, K/G, 2]
        return packed, sz.transpose(0, 1).contiguous()               # [K/G, N, 2]

    def tiny_mm(self, x: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        packed, sz = self._tiny
        x2 = x.reshape(-1, x.shape[-1])
        y = torch.ops.aten._weight_int4pack_mm(x2.contiguous(), packed, self.group, sz)
        if b is not None:
            y = y + b
        return y.reshape(*x.shape[:-1], self.shape[0])

    def _tiny_wins(self, rows: int, x: torch.Tensor, b: torch.Tensor | None) -> bool:
        """Timed once per (shape, row bucket) against our kernel and unpack + cuBLAS (Step 80c); kept on disk with
        the other 4-bit choices. bf16 rows only; never decided inside a recording (the layout is built outside)."""
        if x.dtype != torch.bfloat16 or x.device.type != "cuda" or rows > TINY_MAX_ROWS:
            return False
        if tinygemm == "on":
            return self.tiny_ready()
        MB = triton.next_power_of_2(rows)
        key = f"{self.shape[0]}x{self.shape[1]}/g{self.group}/{MB}/tiny"
        table = autotune_cache.table("q4_tinygemm")
        if key in table:
            return table[key] == "tinygemm" and self.tiny_ready()
        if not AUTOTUNE or torch.cuda.is_current_stream_capturing() or not self.tiny_ready():
            return False
        x2 = x.reshape(-1, x.shape[-1])
        tiny = _time(lambda: self.tiny_mm(x2, b))
        if rows == 1:
            other = _time(lambda: q4_gemv(x2, self, b))
        elif self.unpacks(rows, x.dtype, x, b):
            other = _time(lambda: F.linear(x2, q4_unpack(self, x.dtype), b))
        else:
            other = _time(lambda: q4_matmul(x2, self, b))
        table[key] = "tinygemm" if tiny < other else "ours"
        tiny_timings[key] = (round(tiny * 1e3, 1), round(other * 1e3, 1))
        return table[key] == "tinygemm"

    # ------------------------------------------------------------------ Step 82: our Marlin-style CUDA kernel
    def marlin_ready(self) -> bool:
        """Can our CUDA kernel take this matrix, and is its shuffled copy built (built here if possible)?"""
        if getattr(self, "_marlin", None) is not None:
            return True
        from . import q4_marlin
        if (not q4_marlin.supports(self.shape, self.group) or self.q.device.type != "cuda"
                or torch.cuda.is_current_stream_capturing() or q4_marlin.available() is not None):
            return False
        self._marlin = (q4_marlin.shuffle_q(self.q), q4_marlin.shuffle_scales(self.scale, self.min))
        if self.keep is not None:
            self._marlin = self.keep(self._marlin)
        return True

    def rebuild(self) -> None:
        """Step 91: after waking, only q, scale and min hold data: fill the derived layouts again, in place (CUDA graphs
        keep their addresses)."""
        if getattr(self, "_tiny", None) is not None:
            for dst, src in zip(self._tiny, self._make_tiny(self._tiny_inner)):
                dst.copy_(src)
        if getattr(self, "_marlin", None) is not None:
            from . import q4_marlin
            q4_marlin.shuffle_q(self.q, out=self._marlin[0])
            self._marlin[1].copy_(q4_marlin.shuffle_scales(self.scale, self.min))

    def marlin_mm(self, x: torch.Tensor, b: torch.Tensor | None, pick: tuple[int, int]) -> torch.Tensor:
        from . import q4_marlin
        return q4_marlin.mm(x, self._marlin, self.shape[0], b, *pick)

    def _marlin_pick(self, rows: int, x: torch.Tensor, b: torch.Tensor | None) -> tuple[int, int] | None:
        """(configuration, split) if our CUDA kernel is the fastest for this matrix and row bucket, else None.
        Timed once per (shape, bucket) against every configuration and the choice Ember made before (Step 82),
        kept on disk; bf16 only; never decided inside a recording."""
        if (x.dtype != torch.bfloat16 or x.device.type != "cuda" or not MARLIN_MIN_ROWS <= rows <= MARLIN_MAX_ROWS):
            return None
        from . import q4_marlin
        N, K = self.shape
        MB = triton.next_power_of_2(rows)
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        if marlin == "on":                     # tests: always, a configuration by size
            if not self.marlin_ready():
                return None
            cfg = 0 if MB <= 16 else 1 if MB <= 32 else 2 if MB <= 64 else 4
            if not q4_marlin.fits(cfg, K):
                cfg = 4                            # chunks of 64 k
            return cfg, q4_marlin.default_split(MB, N, K, cfg, sms)
        key = f"{N}x{K}/g{self.group}/{MB}"
        table = autotune_cache.table("q4_marlin")
        if key in table:
            choice = table[key]
            if choice == "ours" or not self.marlin_ready():
                return None
            cfg, split = (int(v) for v in choice[1:].split("s"))
            return cfg, split
        if not AUTOTUNE or torch.cuda.is_current_stream_capturing() or not self.marlin_ready():
            return None
        x2 = x.reshape(-1, x.shape[-1])
        best, best_t = None, _time(lambda: self._rest(x2, b, rows))
        ours_t = best_t
        for cfg in range(len(q4_marlin.CONFIGS)):
            if q4_marlin.block_rows(cfg) > 2 * MB or not q4_marlin.fits(cfg, K):   # blocks mostly empty; K not in chunks
                continue
            for split in sorted({1, q4_marlin.default_split(rows, N, K, cfg, sms)}):
                t = _time(lambda: q4_marlin.mm(x2, self._marlin, N, b, cfg, split))
                if t < best_t:
                    best, best_t = (cfg, split), t
        table[key] = "ours" if best is None else f"c{best[0]}s{best[1]}"
        marlin_timings[key] = (round(best_t * 1e3, 1), round(ours_t * 1e3, 1), table[key])
        return best

    @classmethod
    def from_packed(cls, q: torch.Tensor, scale: torch.Tensor, mn: torch.Tensor, group: int,
                    method: str = "?", dtype: torch.dtype = torch.bfloat16) -> "Q4Weight":
        """A Q4Weight from stored parts (Step 66's file): q uint8 [N, K/2], scale and min fp16 [N, K/group]."""
        self = cls.__new__(cls)
        N, KP = q.shape
        if q.dtype != torch.uint8 or scale.shape != (N, 2 * KP // group) or mn.shape != scale.shape:
            raise ValueError(f"inconsistent 4-bit parts: q {tuple(q.shape)} {q.dtype}, scale {tuple(scale.shape)}, "
                             f"min {tuple(mn.shape)}, group {group}")
        self.shape, self.group, self.dtype, self.method = (N, 2 * KP), group, dtype, method
        self.q, self.scale, self.min = q.contiguous(), scale.contiguous(), mn.contiguous()
        return self

    def to(self, device) -> "Q4Weight":
        """Moved to another device (in place; returns self)."""
        self.q, self.scale, self.min = (t.to(device) for t in (self.q, self.scale, self.min))
        return self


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
            autotune_cache.attach("q4_gemv", _q4_tuned)        # earlier runs' choices on this GPU (Step 71)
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


@triton.jit
def _q4_mm4(x_ptr, q_ptr, s_ptr, m_ptr, b_ptr, y_ptr, part_ptr, M, N, MB, K: tl.constexpr, G: tl.constexpr,
            HAS_BIAS: tl.constexpr, IEEE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
            BLOCK_KP: tl.constexpr, SPLIT: tl.constexpr):
    """Step 76, second try: Step 64's kernel (`_q4_mm2`) with (1) nibbles turned into floats by the bit trick
    (0x4B000000 | q is the float 2^23 + q; no int-to-float instruction) and (2) split-K: with SPLIT > 1, program
    (i, j, s) does the s-th of SPLIT equal pieces of each row and writes a float32 partial result to
    part[s, M, N]; the caller adds the pieces (and the bias). For matrices with few output columns (wqkv, wo,
    w_down: 1,536-2,048), whose 16-48 column tiles leave most of the L4's 58 SMs idle."""
    KP: tl.constexpr = K // 2
    NG: tl.constexpr = K // G
    GP: tl.constexpr = G // 2
    TG: tl.constexpr = BLOCK_KP // GP
    PIECE: tl.constexpr = (KP + SPLIT * BLOCK_KP - 1) // (SPLIT * BLOCK_KP) * BLOCK_KP     # bytes per split
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    sp = tl.program_id(2)
    m_ok, n_ok = rm < M, rn < N
    rm64, rn64 = rm.to(tl.int64), rn.to(tl.int64)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for i in range(0, PIECE // BLOCK_KP):      # constant bounds: pipelined on the GPU (and the interpreter can run it)
        p0 = sp * PIECE + i * BLOCK_KP
        p = p0 + tl.arange(0, BLOCK_KP)
        p_ok = p < KP
        packed = tl.load(q_ptr + rn64[:, None] * KP + p[None, :], mask=n_ok[:, None] & p_ok[None, :], other=0)
        gi = p0 // GP + tl.arange(0, TG)
        g_ok = n_ok[:, None] & (gi < NG)[None, :]
        s = tl.load(s_ptr + rn64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)[:, :, None]
        mn = tl.load(m_ptr + rn64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)[:, :, None]
        lo_f = ((packed & 15).to(tl.int32) | 0x4B000000).to(tl.float32, bitcast=True) - 8388608.0
        hi_f = ((packed >> 4).to(tl.int32) | 0x4B000000).to(tl.float32, bitcast=True) - 8388608.0
        lo = tl.reshape(tl.reshape(lo_f, (BLOCK_N, TG, GP)) * s + mn, (BLOCK_N, BLOCK_KP))
        hi = tl.reshape(tl.reshape(hi_f, (BLOCK_N, TG, GP)) * s + mn, (BLOCK_N, BLOCK_KP))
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
    out_mask = m_ok[:, None] & n_ok[None, :]
    if SPLIT == 1:
        if HAS_BIAS:
            acc += tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
        tl.store(y_ptr + rm64[:, None] * N + rn[None, :], acc.to(y_ptr.dtype.element_ty), mask=out_mask)
    else:
        tl.store(part_ptr + sp * M * N + rm64[:, None] * N + rn[None, :], acc, mask=out_mask)


def _mm4_configs(size: str, group: int, split: bool):
    """Step 76's split-K kernel: Step 64/72's tile settings per row bucket, and for matrices with few output columns
    tiles x SPLIT. Step 77: SPLIT 8 won almost every shape in Step 76's sweep (with BN 64-128, KP 32-64), so the
    pruned list is SPLIT 4/8/16 there (8 at most from 65 rows: the partial sums grow with the rows)."""
    if not split:
        return [triton.Config({**c.kwargs, "SPLIT": 1}, num_warps=c.num_warps, num_stages=c.num_stages)
                for c in _mm2_configs(size, group)]
    gp = group // 2
    if TUNE_ALL:
        bms = {"small": (16,), "medium": (32, 64), "batch": (64, 128), "large": (64, 128)}[size]
        cfgs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk, "SPLIT": sp},
                              num_warps=8 if bm == 128 else 4, num_stages=3)
                for bm in bms for bn in (32, 64, 128) for bk in (32, 64) for sp in (1, 2, 4, 8)]
    else:
        bm = {"small": 16, "medium": 32, "batch": 64, "large": 64}[size]
        splits = (4, 8, 16) if size in ("small", "medium") else (2, 4, 8) if size == "batch" else (1, 2)
        cfgs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk, "SPLIT": sp}, num_warps=4, num_stages=3)
                for bn in ((64, 128) if size == "small" else (128,)) for bk in (32, 64) for sp in splits]
    return [c for c in cfgs if c.kwargs["BLOCK_KP"] % gp == 0] or \
        [triton.Config({**c.kwargs, "BLOCK_KP": gp}, num_warps=c.num_warps, num_stages=c.num_stages) for c in cfgs[:8]]


SPLIT_MAX_N = 4096          # matrices with at most this many output columns may split K (Step 76)


def _q4_matmul4(x, w, bias, b, y, M, N, MB, args):
    K = w.shape[1]
    split = N <= SPLIT_MAX_N
    size = "small" if MB <= 16 else "medium" if MB <= 64 else "batch" if M <= 256 and large_batch else "large"
    max_split = (16 if size in ("small", "medium") else 8 if size == "batch" else 2) if split else 1
    if TUNE_ALL and split:
        max_split = max(max_split, 8)
    part = torch.empty(max_split, M, N, dtype=torch.float32, device=x.device)
    if INTERPRET or x.device.type != "cuda" or not AUTOTUNE:
        sp = 2 if split else 1        # the tests exercise both ways
        bkp = max(32, w.group // 2)
        _q4_mm4[(triton.cdiv(M, 16), triton.cdiv(N, 32), sp)](x, w.q, w.scale, w.min, bias, y, part, M, N, MB,
                                                              **args, BLOCK_M=16, BLOCK_N=32, BLOCK_KP=bkp, SPLIT=sp)
    else:
        f32 = x.dtype == torch.float32
        key = (4, size, w.group, split) + (("float32",) if f32 else ())
        if key not in _mm_tuned:
            cfgs = _mm4_configs(size, w.group, split) + (_small_tiles(w.group, SPLIT=1) if f32 else [])
            _mm_tuned[key] = triton.autotune(configs=cfgs,
                                             key=["MB", "N", "K", "G"])(_q4_mm4)
            autotune_cache.attach("q4_mm/" + "/".join(map(str, key)), _mm_tuned[key])
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]),  # noqa: E731
                             meta["SPLIT"])
        tuner = _mm_tuned[key]
        tuner[grid](x, w.q, w.scale, w.min, bias, y, part, M, N, MB, **args)
        sp = tuner.best_config.kwargs["SPLIT"]     # set by every call (also when recorded into a CUDA graph)
    if sp > 1:
        out = part[:sp].sum(0)
        if b is not None:
            out += b.float()
        y.copy_(out)
    return y


split_k = True              # Step 76: matrices with <= SPLIT_MAX_N output columns use `_q4_mm4` (False: as Step 72)
matmul_version = 2          # Step 64; 1: Step 63's kernel; 4: Step 76's split-K kernel (see split_k)
# (Step 76's first try, `_q4_mm3` with nibbles as bit tricks and the scale after the dot, was slower at every size
#  and was removed; its numbers are in BUILD_LOG.)


TUNE_ALL = os.environ.get("EMBER_TUNE_ALL") == "1"     # Step 77: the full settings lists (for sweeps)


def _mm2_configs(size: str, group: int):
    """size: "small" (<= 16 rows: decode), "medium" (17-64 rows: big decode batches, Step 64b), "batch" (65-256 rows,
    Step 72), "large" (prompts). Step 77: by default only the settings that won in Steps 63-76's sweeps on the L4
    and their neighbours (EMBER_TUNE_ALL=1: the full lists those sweeps searched)."""
    gp = group // 2
    if TUNE_ALL:
        cfgs = _mm2_configs_all(size)
    elif size == "small":     # won: 16x{32,64,128} x KP {64,128}, warps 4 or 8, stages 3 (27 searched)
        cfgs = [triton.Config({"BLOCK_M": 16, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=3)
                for bn in (32, 64, 128) for bk in (64, 128) for w in (4, 8)]
    elif size == "medium":    # won: BM 32/64, BN 32-128, KP 64 always, stages 3-4 (24 searched)
        cfgs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": 64}, num_warps=4, num_stages=st)
                for bm in (32, 64) for bn in (32, 64, 128) for st in (3, 4)]
    elif size == "batch":     # won: 32x128 (small matrices), 64x256 / 128x256 with 8 warps (big ones) (52 searched)
        cfgs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=st)
                for bm, bn, w in ((32, 128, 4), (64, 128, 4), (64, 256, 8), (128, 256, 8))
                for bk in (32, 64) for st in (2, 3)]
    else:                     # won: BM 32/64, BN 128, KP 32/64, 4 warps (12 searched)
        cfgs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": 128, "BLOCK_KP": bk}, num_warps=4, num_stages=3)
                for bm in (32, 64) for bk in (32, 64)]
    return [c for c in cfgs if c.kwargs["BLOCK_KP"] % gp == 0] or \
        [triton.Config({**c.kwargs, "BLOCK_KP": gp}, num_warps=c.num_warps, num_stages=c.num_stages) for c in cfgs[:4]]


def _small_tiles(group: int, **more):
    """For float32 only: its tiles take twice the shared memory of bf16's, and with groups of 128 none of the settings
    above fits on an L4 (Step 77 took the small ones out; found in Step 116)."""
    return [triton.Config({"BLOCK_M": 16, "BLOCK_N": bn, "BLOCK_KP": max(32, group // 2), **more}, num_warps=4, num_stages=2)
            for bn in (32, 64)]


def _mm2_configs_all(size: str):
    """The full lists of Steps 64-72 (before Step 77's pruning)."""
    if size == "small":
        return [triton.Config({"BLOCK_M": 16, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=st)
                for bn in (32, 64, 128) for bk in (32, 64, 128) for w, st in ((4, 3), (4, 4), (8, 3))]
    if size == "medium":
        return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=st)
                for bm in (32, 64) for bn in (32, 64, 128) for bk in (32, 64) for w, st in ((4, 3), (4, 4))]
    large = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=3)
             for bm, w in ((32, 4), (64, 4), (128, 8)) for bn in (64, 128) for bk in (32, 64)]
    if size == "batch":
        cfgs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_KP": bk}, num_warps=w, num_stages=st)
                for bm, bn, w in ((64, 64, 4), (64, 128, 4), (64, 128, 8), (128, 64, 4), (128, 64, 8),
                                  (128, 128, 8), (64, 256, 8), (128, 256, 8))
                for bk in (32, 64) for st in (2, 3, 4)] + large
        return list({(tuple(c.kwargs.items()), c.num_warps, c.num_stages): c for c in cfgs}.values())
    return large


_mm_tuned: dict = {}      # (version, size, group) -> autotuner, made on first use on a GPU
large_batch = True        # Step 72: 65-256 rows get the "batch" settings (False: "large", as before)


def q4_matmul(x: torch.Tensor, w: Q4Weight, b: torch.Tensor | None = None,
              version: int | None = None) -> torch.Tensor:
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
    if version is None:
        version = matmul_version
        if split_k and N <= SPLIT_MAX_N:      # Step 76: split-K for matrices with few output columns
            version = 4
    if version == 4:
        return _q4_matmul4(x, w, bias, b, y, M, N, MB, args)
    kernel = _q4_mm2 if version == 2 else _q4_mm
    if INTERPRET or x.device.type != "cuda" or not AUTOTUNE:
        bkp = 32 if version == 1 else max(32, w.group // 2)
        kernel[(triton.cdiv(M, 16), triton.cdiv(N, 32))](x, w.q, w.scale, w.min, bias, y, M, N, MB, **args,
                                                         BLOCK_M=16, BLOCK_N=32, BLOCK_KP=bkp)
        return y
    size = ("small" if MB <= 16 else "medium" if MB <= 64 and version == 2 else
            "batch" if M <= 256 and version == 2 and large_batch else "large")
    f32 = x.dtype == torch.float32
    key = (version, size, w.group) + (("float32",) if f32 else ())
    if key not in _mm_tuned:
        cfgs = _mm2_configs(size, w.group) if version == 2 else _mm_configs(size == "small")
        cfgs = cfgs + (_small_tiles(w.group) if f32 else [])
        _mm_tuned[key] = triton.autotune(configs=cfgs, key=["MB", "N", "K", "G"])(kernel)
        autotune_cache.attach("q4_mm/" + "/".join(map(str, key)), _mm_tuned[key])
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    _mm_tuned[key][grid](x, w.q, w.scale, w.min, bias, y, M, N, MB, **args)
    return y


# ----------------------------------------------------------------------------- Step 64b: many rows
# Rows from which a matmul unpacks the matrix once and calls cuBLAS (0: never), from Step 64b's measurements on the
# L4: a matrix whose unpacked copy fits in the L2 (wqkv, wo, w_down of Qwen2.5-1.5B) from 32 rows, a bigger one
# (w_gate_up, lm_head) from 256; below that, q4_matmul.
unpack_small_from = 32
unpack_from = 256
# Step 80c: tinygemm (PyTorch's int4 kernel on a pre-shuffled layout) timed against our choice, up to this many rows
tinygemm = os.environ.get("EMBER_TINYGEMM", "auto")    # "on": always where it can (tests), "off": never
TINY_MAX_ROWS = 256
tiny_timings: dict = {}     # key -> (tinygemm µs, ours µs)
# Step 82: our Marlin-style CUDA kernel (ember/gpu/q4_marlin.py), timed against the choices above for these rows
COLD_TIMING = os.environ.get("EMBER_COLD_TIMING", "0") == "1"   # Step 86a: an empty L2 first (a worse proxy)
marlin = os.environ.get("EMBER_MARLIN", "auto")        # "on": always where it can (tests), "off": never
MARLIN_MIN_ROWS = 17
MARLIN_MAX_ROWS = 8192      # Step 89: prompt steps too (timed against unpack + cuBLAS; was 1,024)
marlin_timings: dict = {}   # key -> (best µs, before-Step-82 µs, choice)
single_timings: dict = {}   # key -> the fastest four in µs (Step 100)
marlin_calls = [0]          # calls that went to our CUDA kernel (tests check it is used)
# Step 72: from this many rows up to unpack_from, choose kernel or unpack by timing both (choose=False: the rule).
choose = True
choose_from = 17
timings: dict = {}          # key -> (kernel µs, unpack µs) of the choices timed in this process


def _choices() -> dict:
    return autotune_cache.table("q4_unpack_or_kernel")


_flush_buf: torch.Tensor | None = None


def _flush() -> None:
    """Step 86: write twice the L2's size, so the next call finds none of its weights in the cache."""
    global _flush_buf
    if _flush_buf is None:
        l2 = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "L2_cache_size", 48 * 2**20)
        _flush_buf = torch.empty(2 * max(l2, 8 * 2**20) // 2, dtype=torch.bfloat16, device="cuda")
    _flush_buf.zero_()


def _replays(calls, reps: int):
    """A function that replays `calls` x reps recorded as one CUDA graph, and how many rounds one replay holds;
    eager calls (launches included) if this cannot record."""
    from .memory import recording, side_stream
    try:
        side = side_stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for c in calls:
                c()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with recording(graph):
            for _ in range(reps):
                for c in calls:
                    c()
        return graph.replay, reps
    except RuntimeError:            # cannot record here: time eager calls (launches included)
        return (lambda: [c() for c in calls]), 1


def _median_ms(run, per: int, n: int) -> float:
    run()
    times = []
    for _ in range(n):
        a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        run()
        z.record()
        z.synchronize()
        times.append(a.elapsed_time(z) / per)
    return sorted(times)[len(times) // 2]


_told = [0, 0.0, 0.0]        # measurements so far, when the first one began, when the last line was printed


def _tell(every: float = 20.0) -> None:
    """Step 120f: the first start of a model on a GPU measures for minutes. Say so, and keep what is known already."""
    now = time.perf_counter()
    if not _told[0]:
        _told[1:] = now, now
        print("Measuring which 4-bit kernels are fastest for this model on this GPU. This takes a few minutes, only the first time: "
              "the results are kept in " + str(autotune_cache.path()), file=sys.stderr, flush=True)
    elif now - _told[2] > every:
        _told[2] = now
        print(f"  still measuring: {_told[0]} done, {now - _told[1]:.0f} s", file=sys.stderr, flush=True)
        autotune_cache.save()
    _told[0] += 1


def _time(fn, reps: int = 10, cold: bool = COLD_TIMING) -> float:
    """GPU milliseconds per call, after one untimed call (it may autotune or compile). The calls are recorded as one
    CUDA graph and its replays timed, as they run when serving: timing calls launched one by one from Python also
    counts the launches (~100 µs through Triton's autotuner, more than a small matrix takes; Step 72's first sweep).
    Step 86a, cold (EMBER_COLD_TIMING=1): each call follows a write that empties the L2 (that write's own time,
    measured alone, is taken off). Neither way matches a matrix inside a whole decode step (warm keeps weights in
    L2; cold pays the flush's dirty lines; in a graph kernels also run slower), so the L4's decode choices are made
    by timing the real step instead (gpu/tune_step.py, Step 86b); this timing stays for shapes met first when
    serving."""
    _tell()
    fn()
    torch.cuda.synchronize()
    if not cold:
        run, per = _replays([fn], reps)
        return _median_ms(run, per, 5 if per > 1 else reps)
    both, per = _replays([_flush, fn], reps)
    flush, per2 = _replays([_flush], reps)
    n = 7 if per > 1 else reps
    return max(_median_ms(both, per, n) - _median_ms(flush, per2, n), 1e-6)


l2_bytes = 32 * 2**20       # the L4's L2 is 48 MB; leave room for the activations and the 4-bit matrix itself


@triton.jit
def _q4_unpack(q_ptr, s_ptr, m_ptr, out_ptr, N, K: tl.constexpr, G: tl.constexpr, BLOCK_N: tl.constexpr,
               BLOCK_KP: tl.constexpr):
    """out[n, k] = q[n, k] * s[n, k // G] + m[n, k // G] in out's dtype (float32 arithmetic, rounded once)."""
    KP: tl.constexpr = K // 2
    NG: tl.constexpr = K // G
    GP: tl.constexpr = G // 2
    TG: tl.constexpr = BLOCK_KP // GP
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    p0 = tl.program_id(1) * BLOCK_KP
    p = p0 + tl.arange(0, BLOCK_KP)
    n_ok, p_ok = rn < N, p < KP
    rn64 = rn.to(tl.int64)
    packed = tl.load(q_ptr + rn64[:, None] * KP + p[None, :], mask=n_ok[:, None] & p_ok[None, :], other=0)
    gi = p0 // GP + tl.arange(0, TG)
    g_ok = n_ok[:, None] & (gi < NG)[None, :]
    s = tl.load(s_ptr + rn64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)[:, :, None]
    mn = tl.load(m_ptr + rn64[:, None] * NG + gi[None, :], mask=g_ok, other=0.0).to(tl.float32)[:, :, None]
    lo = tl.reshape(tl.reshape((packed & 15).to(tl.float32), (BLOCK_N, TG, GP)) * s + mn, (BLOCK_N, BLOCK_KP))
    hi = tl.reshape(tl.reshape((packed >> 4).to(tl.float32), (BLOCK_N, TG, GP)) * s + mn, (BLOCK_N, BLOCK_KP))
    w = tl.reshape(tl.join(lo, hi), (BLOCK_N, 2 * BLOCK_KP)).to(out_ptr.dtype.element_ty)   # back in k order
    k = 2 * p0 + tl.arange(0, 2 * BLOCK_KP)
    tl.store(out_ptr + rn64[:, None] * K + k[None, :], w, mask=n_ok[:, None] & (k < K)[None, :])


@triton.jit
def _shuffle_kernel(q_ptr, out_ptr, NG, KP, BLOCK_G: tl.constexpr):
    """Step 91: slice pid0 (32 columns), BLOCK_G groups. Word j of lane 4g + t holds column 8j + g; its 4 register pairs
    are the 4 whole bytes t, t + 4, t + 8, t + 12 of the group, low nibbles in bits 0-15, high ones in bits 16-31."""
    s = tl.program_id(0)
    ng = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)
    ok = (ng < NG)[:, None]
    w = tl.arange(0, 128)
    j, lane = w & 3, w >> 2
    t, g = lane & 3, lane >> 2
    row = (s * 32 + 8 * j + g).to(tl.int64)
    at = q_ptr + row[None, :] * KP + ng[:, None] * 16 + t[None, :]
    b0 = tl.load(at, mask=ok, other=0).to(tl.int32)
    b1 = tl.load(at + 4, mask=ok, other=0).to(tl.int32)
    b2 = tl.load(at + 8, mask=ok, other=0).to(tl.int32)
    b3 = tl.load(at + 12, mask=ok, other=0).to(tl.int32)
    lo = (b0 & 15) | ((b1 & 15) << 4) | ((b2 & 15) << 8) | ((b3 & 15) << 12)
    hi = (b0 >> 4) | ((b1 >> 4) << 4) | ((b2 >> 4) << 8) | ((b3 >> 4) << 12)
    out = out_ptr + (s.to(tl.int64) * NG + ng)[:, None] * 128 + w[None, :]
    tl.store(out, lo | (hi << 16), mask=ok)


_scratch: dict = {}         # (N, K, dtype, device) -> buffer; shared by all matrices of that shape, never freed
                            # (CUDA graphs keep pointing at them)


def q4_unpack(w: Q4Weight, dtype: torch.dtype = torch.bfloat16, out: torch.Tensor | None = None) -> torch.Tensor:
    """The matrix as `dtype` [N, K], written into `out` or into the shared scratch buffer for its shape (valid until
    the next unpack of a matrix of the same shape: use it right away)."""
    N, K = w.shape
    if out is None:
        key = (N, K, dtype, w.q.device)
        if key not in _scratch:
            _scratch[key] = torch.empty(N, K, dtype=dtype, device=w.q.device)
        out = _scratch[key]
    bkp = max(64, w.group // 2)
    _q4_unpack[(triton.cdiv(N, 16), triton.cdiv(K // 2, bkp))](w.q, w.scale, w.min, out, N, K=K, G=w.group,
                                                               BLOCK_N=16, BLOCK_KP=bkp, num_warps=4)
    return out


def scratch_bytes() -> int:
    return sum(t.nbytes for t in _scratch.values())
