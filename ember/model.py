"""The transformer: turns token IDs into next-token scores (logits).

Read this file top to bottom; each function is one concept.

Shape names used in comments:
    T   = number of new tokens in this forward call (whole prompt, or 1 when decoding)
    S   = total tokens the model can see (past tokens in the cache + the T new ones)
    H   = query heads, KVH = key/value heads, G = H // KVH (queries per KV head)
    D   = head_dim, d = hidden_size, V = vocab_size
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import time
import warnings
import weakref
import sys
import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import moe
from .config import ModelConfig
from .quant import SMALL_M, Int8Embedding, Int8Linear, fuse, linear


def _to_dev(t: torch.Tensor, device) -> torch.Tensor:
    """A host tensor on `device` without waiting for queued GPU work (Step 80b): a copy from ordinary (pageable)
    memory is synchronous, so on a GPU it goes through a fresh pinned copy, non-blocking. The pinned block is kept
    until the copy has run (PyTorch's host allocator records an event for it)."""
    if t.device.type != "cpu" or torch.device(device).type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


# ----------------------------------------------------------------------------
# 1. RMSNorm: divide a vector by its root-mean-square, then scale per channel.
# ----------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Computed in float32 even if the model runs in a lower precision,
    # because squaring small/large numbers loses accuracy in 16-bit.
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf.to(x.dtype) * weight


# ----------------------------------------------------------------------------
# 2. RoPE: rotary position embeddings.
#
# Each head vector of size D is treated as D/2 pairs (x[i], x[i + D/2]).
# Pair i is rotated by angle  position * freq[i].  Low i => fast rotation,
# high i => slow rotation. Because both q and k are rotated, their dot
# product ends up depending on the *distance* between the two positions.
# ----------------------------------------------------------------------------
def build_rope_tables(cfg: ModelConfig, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    D = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    inv_freq = _apply_rope_scaling(inv_freq, cfg.rope_scaling, cfg.rope_theta)
    positions = torch.arange(max_seq, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)            # [max_seq, D/2]
    # YaRN also makes q and k a little longer, so that attention stays sharp over a long text
    long = 0.1 * math.log(cfg.rope_scaling["factor"]) + 1.0 if _rope_kind(cfg.rope_scaling) == "yarn" else 1.0
    return (angles.cos() * long).float(), (angles.sin() * long).float()


def _rope_kind(scaling: dict | None) -> str | None:
    return scaling.get("rope_type", scaling.get("type")) if scaling else None


def _apply_rope_scaling(inv_freq: torch.Tensor, scaling: dict | None, theta: float = 10000.0) -> torch.Tensor:
    """Llama-3.x and gpt-oss (YaRN) stretch the slow frequencies so they can handle longer contexts."""
    if not scaling:
        return inv_freq
    kind = _rope_kind(scaling)
    if kind == "linear":
        return inv_freq / scaling["factor"]
    if kind == "llama3":
        factor = scaling["factor"]
        low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
        old_ctx = scaling["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv_freq
        scaled = torch.where(wavelen > old_ctx / low, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = (wavelen >= old_ctx / high) & (wavelen <= old_ctx / low)
        return torch.where(medium, smoothed, scaled)
    if kind == "yarn":
        # Pair i turns old_ctx / (2 pi theta^(2i/D)) times within the old context. Pairs that turn more than beta_fast times
        # keep their speed, those below beta_slow are slowed down by `factor`, linearly mixed between.
        n, old_ctx = len(inv_freq), scaling["original_max_position_embeddings"]

        def pair(turns: float) -> float:
            return n * math.log(old_ctx / (turns * 2 * math.pi)) / math.log(theta)

        low, high = pair(scaling.get("beta_fast") or 32), pair(scaling.get("beta_slow") or 1)
        if scaling.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, 2 * n - 1)
        slow = ((torch.arange(n, dtype=torch.float64) - low) / max(high - low, 1e-3)).clamp(0, 1)
        return inv_freq / scaling["factor"] * slow + inv_freq * (1 - slow)
    if kind in (None, "default"):
        return inv_freq
    raise ValueError(f"rope_scaling type {kind!r} not supported yet")


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, heads, D]; cos/sin: [T, D/2] for the positions of these T tokens."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos[:, None, :], sin[:, None, :]          # broadcast over heads
    # 2D rotation of each (x1, x2) pair:
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


# ----------------------------------------------------------------------------
# 3. KV cache: remember keys/values of every token we've already processed.
#
# Without it, generating token #500 would recompute attention inputs for
# tokens 1..499 again. With it, each new token costs one "row" of work.
# ----------------------------------------------------------------------------
BLOCK_SIZE = 16   # positions per KV block (Step 53; vLLM's default too)
EVICT_BATCH = 16  # cached blocks copied to RAM together when the pool needs one (Step 92)


def block_digest(parent: bytes, tokens) -> bytes:
    """Fingerprint of a full block (Step 54): its tokens and, through `parent` (the previous
    block's fingerprint, b"" for the first), every token before it. Equal fingerprints mean
    equal keys/values. 128-bit blake2b: collisions are no practical concern."""
    return hashlib.blake2b(parent + np.asarray(tokens, dtype=np.int64).tobytes(), digest_size=16).digest()


class PoolFull(RuntimeError):
    """The KV block pool has no free block left."""


class BlockPool:
    """All KV memory of one model, in blocks (BUILD_LOG Steps 52-53: paged KV cache).

    k, v: [blocks, layers, BLOCK_SIZE, kv_heads, head_dim]. One block holds every layer for
    its 16 positions. Each block has a reference count (how many caches use it); a block
    is free when that is 0. torch.empty: the OS only backs blocks with memory once they are
    written, and free blocks are reused most-recent-first, so the touched part stays small.
    """

    def __init__(self, cfg: ModelConfig, n_blocks: int, dtype: torch.dtype,
                 device: torch.device | str = "cpu", arena=None, h_width: int = 0):
        """h_width (Step 109): also a vector of this width per position, h: [blocks, BLOCK_SIZE, h_width] (ember/eagle.py).
        arena: ember.gpu_memory.Arena the pool's memory comes from (Step 91: a model that can sleep),
        or pinned RAM (ember/kv_store.py)."""
        if n_blocks < 1:
            raise ValueError("the KV pool needs at least one block")
        shape = (n_blocks, cfg.n_layers, BLOCK_SIZE, cfg.n_kv_heads, cfg.head_dim)
        # On a GPU (Step 55) the whole pool is reserved in GPU memory at once.
        empty = arena.empty if arena is not None else lambda s, d: torch.empty(s, dtype=d, device=device)
        self.k = empty(shape, dtype)
        self.v = empty(shape, dtype)
        self.h = empty((n_blocks, BLOCK_SIZE, h_width), dtype) if h_width else None
        # Step 92: called with the cached blocks about to be evicted (KVStore.save). Step 93b: it may return a CUDA event;
        # until that has passed, the blocks are still being copied away and wait here.
        self.spill = None
        self.leaving: deque[tuple[object, list[int]]] = deque()
        self.n_blocks = n_blocks
        self.refs = [0] * n_blocks
        self.free = list(range(n_blocks - 1, -1, -1))   # a stack: pop() gives block 0 first
        # Prefix cache by fingerprints (Step 54). A registered block's contents are fixed:
        # meta[b] = (parent fingerprint, its tokens (16, or fewer for a partly filled last block),
        # its own fingerprint if full). Registered blocks nobody uses wait in `idle`, oldest
        # first, until the pool needs them back.
        self.meta: dict[int, tuple[bytes, tuple[int, ...], bytes | None]] = {}
        self.full: dict[bytes, int] = {}                # fingerprint -> full block
        self.children: dict[bytes, set[int]] = {}       # parent fingerprint -> registered blocks
        self.idle: OrderedDict[int, None] = OrderedDict()

    @staticmethod
    def blocks_for(n_positions: int) -> int:
        return -(-n_positions // BLOCK_SIZE)

    def block_bytes(self) -> int:
        return 2 * self.k[0].nbytes + (self.h[0].nbytes if self.h is not None else 0)

    @property
    def n_free(self) -> int:
        """Blocks available: free ones plus cached ones nobody uses (taken back on demand)."""
        return len(self.free) + len(self.idle) + sum(len(bs) for _, bs in self.leaving)

    def alloc(self) -> int:
        if not self.free and self.idle:
            self._take_back(wait=False)
            if not self.free:
                self._evict(EVICT_BATCH if self.spill else 1)   # the oldest unused cached blocks
        if not self.free and self.leaving:
            self._take_back(wait=True)
        if not self.free:
            raise PoolFull(f"KV cache pool full ({self.n_blocks} blocks of {BLOCK_SIZE} positions, "
                           f"{self.n_blocks * self.block_bytes() / 2**20:.0f} MB); raise --kv-cache-mb")
        b = self.free.pop()
        self.refs[b] = 1
        return b

    def share(self, b: int) -> int:
        if self.refs[b] == 0:
            assert b in self.idle, "sharing a free block"
            del self.idle[b]
        self.refs[b] += 1
        return b

    def release(self, b: int) -> None:
        assert self.refs[b] > 0, "releasing a free block"
        self.refs[b] -= 1
        if self.refs[b] == 0:
            if b in self.meta:
                self.idle[b] = None                     # cached: newest at the end
            else:
                self.free.append(b)

    # ------------------------------------------------- prefix cache (Step 54)
    def register(self, b: int, parent: bytes, tokens: tuple[int, ...], digest: bytes | None = None) -> bytes | None:
        """Record that block b holds `tokens` after the prefix fingerprinted `parent`. Returns the
        block's fingerprint if it is full (to chain the next block), else None. A full block whose
        fingerprint is already known (computed twice at once) is left unregistered. digest: its fingerprint, if known already."""
        if digest is None and len(tokens) == BLOCK_SIZE:
            digest = block_digest(parent, tokens)
        if b in self.meta or (digest is not None and digest in self.full):
            return digest
        if digest is None and any(self.meta[c][1][:len(tokens)] == tokens for c in self.children.get(parent, ())):
            return None                                 # a block already covers this partial one
        self.meta[b] = (parent, tokens, digest)
        if digest is not None:
            self.full[digest] = b
        self.children.setdefault(parent, set()).add(b)
        return digest

    def unregister(self, b: int) -> None:
        parent, _, digest = self.meta.pop(b)
        self.children[parent].discard(b)
        if not self.children[parent]:
            del self.children[parent]
        if digest is not None:
            del self.full[digest]
        if b in self.idle:
            del self.idle[b]
            self.free.append(b)

    def match(self, tokens: list[int]) -> tuple[list[int], int, list[bytes]]:
        """The longest cached start of `tokens`: (blocks holding it, its length in tokens, the
        fingerprints of its full blocks). Whole blocks are found by fingerprint; where that stops,
        the block hanging off the last match with the longest common start is used too (it may
        be partly filled, or a full block that differs further on)."""
        blocks, digests, parent, i = [], [], b"", 0
        while i + BLOCK_SIZE <= len(tokens):
            d = block_digest(parent, tokens[i:i + BLOCK_SIZE])
            b = self.full.get(d)
            if b is None:
                break
            blocks.append(b)
            digests.append(d)
            parent, i = d, i + BLOCK_SIZE
        rest, best, best_n = tuple(tokens[i:i + BLOCK_SIZE]), None, 0
        for c in self.children.get(parent, ()):
            have = self.meta[c][1]
            n = 0
            while n < min(len(have), len(rest)) and have[n] == rest[n]:
                n += 1
            if n > best_n:
                best, best_n = c, n
        if best is not None:
            blocks.append(best)
        return blocks, i + best_n, digests

    def trim_idle(self, max_blocks: int) -> None:
        """Forget the oldest unused cached blocks beyond max_blocks."""
        self._evict(len(self.idle) - max_blocks)

    def _evict(self, n: int) -> None:
        """Forget the n oldest unused cached blocks (Step 92: `spill` may copy them away first)."""
        old = list(itertools.islice(self.idle, max(0, n)))
        done = self.spill(old) if old and self.spill else None
        for b in old:
            self.unregister(b)
        if done is not None:
            del self.free[-len(old):]                   # where unregister put them
            self.leaving.append((done, old))
            self._take_back(wait=False)

    def _take_back(self, wait: bool) -> None:
        """Blocks whose copies are done are free again (Step 93b). wait: the oldest batch in any case; the GPU's next
        steps then start after its copy."""
        while self.leaving and (wait or self.leaving[0][0].query()):
            done, blocks = self.leaving.popleft()
            if wait:
                torch.cuda.current_stream(self.k.device).wait_event(done)
                wait = False
            self.free += blocks


class KVCache:
    """One sequence's keys and values: a block table into the model's BlockPool.

    Position p lives in slot p % BLOCK_SIZE of block blocks[p // BLOCK_SIZE]. Blocks are taken
    as the sequence grows (prepare_write) and given back when the cache is dropped. Blocks may
    be shared with other caches (copy_prefix); a shared block is copied before anyone writes
    into it (copy-on-write), so sharers never see each other's writes.
    """

    def __init__(self, pool: BlockPool, max_seq: int):
        self.pool = pool
        self.max_seq = max_seq       # most positions this cache may hold
        self.length = 0              # how many positions are filled
        self.blocks: list[int] = []
        self._table = None           # int32 numpy copy of `blocks` for Rust, rebuilt on change
        self.n_registered = 0        # leading full blocks already offered to the prefix cache
        self.parent = b""            # fingerprint of the last of those

    def __del__(self):
        self.free()

    def free(self) -> None:
        """Give every block back to the pool (cached ones stay findable until reused). Last block first (Step 92): the
        pool evicts the oldest first, and without its first block a conversation's others cannot be found."""
        for b in reversed(getattr(self, "blocks", ())):
            self.pool.release(b)
        self.blocks = []
        self._table = None

    def _must_copy(self, b: int) -> bool:
        """Writing into block b needs a private copy first: someone else uses it, or it is a full
        block in the prefix cache, whose contents must stay as registered (Step 54)."""
        meta = self.pool.meta.get(b)
        return self.pool.refs[b] > 1 or (meta is not None and meta[2] is not None)

    def nbytes(self) -> int:
        return len(self.blocks) * self.pool.block_bytes()

    def table(self) -> np.ndarray:
        if self._table is None:
            self._table = np.array(self.blocks, dtype=np.int32)
        return self._table

    def ensure_capacity(self, n: int, limit: int) -> None:
        """Allow at least n positions (never more than `limit`). Nothing is allocated or
        copied: blocks are taken when positions are written."""
        if n > limit:
            raise ValueError(f"Context full: need {n} positions, limit is {limit}")
        self.max_seq = max(self.max_seq, n)

    def blocks_needed(self, end: int) -> int:
        """Free blocks that writing positions length..end-1 could take (new blocks, plus a
        copy of a shared block it writes into)."""
        have = len(self.blocks)
        first = self.length // BLOCK_SIZE
        shared = sum(1 for b in self.blocks[first:BlockPool.blocks_for(end)] if self._must_copy(b))
        return max(0, BlockPool.blocks_for(end) - have) + shared

    def prepare_write(self, start: int, end: int) -> None:
        """Make positions start..end-1 writable: add blocks up to `end`, and give this cache its
        own copy of any shared or cached block in that range (copy-on-write). A cached partly
        filled block that only this cache uses is simply taken over (unregistered)."""
        pool = self.pool
        while len(self.blocks) * BLOCK_SIZE < end:
            self.blocks.append(pool.alloc())
            self._table = None
        for i in range(start // BLOCK_SIZE, BlockPool.blocks_for(end)):
            b = self.blocks[i]
            if not self._must_copy(b) and b in pool.meta:
                pool.unregister(b)                      # partial, ours alone: take it over
            if self._must_copy(b):
                own = pool.alloc()
                pool.k[own] = pool.k[b]
                pool.v[own] = pool.v[b]
                if pool.h is not None:
                    pool.h[own] = pool.h[b]
                pool.release(b)
                self.blocks[i] = own
                self._table = None

    def copy_prefix(self, n: int, capacity: int) -> "KVCache":
        """A new cache holding this cache's first n positions. Nothing is copied: the blocks
        are shared, and copy-on-write keeps the two caches apart once either writes."""
        out = KVCache(self.pool, capacity)
        out.blocks = [self.pool.share(b) for b in self.blocks[:BlockPool.blocks_for(n)]]
        out.length = n
        return out


@dataclass
class DecodeMeta:
    """Per step, on the device (Step 56; rows since Step 67): see Transformer._decode_meta. One row per new token:
    a decode step has one row per user, a prompt chunk of T tokens T rows of one sequence."""
    tables: torch.Tensor        # int32 [rows, max blocks]: the row's sequence's block table, padded with 0
    lens: torch.Tensor          # int32 [rows]: positions the row sees, incl. its own (= position + 1)
    write_block: torch.Tensor   # int64 [rows]: block of the row's new key/value
    write_slot: torch.Tensor    # int64 [rows]: its slot in that block
    tiles: torch.Tensor | None = None   # int32 [tiles, 2]: (first row, rows) for the tiled prompt kernel (Step 68)


# Row counts recorded as CUDA graphs: decode batches (Step 57) and, since Step 67, prompt chunks and mixed batches.
GRAPH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
MAX_LOGIT_ROWS = 128  # sequences per graph: lm_head runs on one row per sequence, never on a whole chunk
                      # (64 until Step 73: 65-128 users then ran without graphs)
PREFILL_FROM = 128    # steps of this many rows or more use the tiled prompt-attention kernel (Step 68)


def _small_mm(v: torch.Tensor, w, b=None) -> torch.Tensor:
    """Step 78: 2-16 rows times a plain weight matrix with gemm_small where it timed faster than cuBLAS."""
    if isinstance(w, torch.Tensor) and w.dtype == v.dtype and w.is_contiguous():
        from .gpu_gemv import gemm_small, small_wins
        if small_wins(v, w, b):
            return gemm_small(v, w, b)
    return linear(v, w, b)


def _pad_rows(rows: torch.Tensor) -> torch.Tensor:
    """Step 79b: lm_head's rows (one per sequence) padded, by repeating the last, to a power of 2 up to 16 and a
    multiple of 16 above, outside CUDA graphs on a GPU. A step without a graph (prompts mixed with decodes) can have
    any number of sequences (5, 9, 37, 75, ...); every new count stopped serving for 0.5-1.7 s on the L4 (Steps
    76-79's scoreboard) to time gemm_small against cuBLAS or compile a 4-bit kernel for a row count that is not a
    multiple of 16 (Triton specialises on that). The padded counts are the ones the warm-up already met."""
    n = rows.numel()
    if rows.device.type != "cuda" or n <= 1 or torch.cuda.is_current_stream_capturing():
        return rows
    m = 1 << (n - 1).bit_length() if n <= 16 else (n + 15) // 16 * 16
    return rows if m == n else torch.cat([rows, rows[-1:].expand(m - n)])


_graph_memory: tuple | None = None      # (pool handle, the empty graph that keeps the pool alive)
_live_graphs: weakref.WeakSet = weakref.WeakSet()


def _graph_pool(graph):
    """Work memory for the graphs of every model (Step 94). Only one graph runs at a time, on one stream, and nothing but
    its output (which stays allocated, so no other graph gets that memory) is read after it: so they can all share.
    PyTorch retires a pool when its last graph dies (recording a new one may collect the old ones first), and using it
    again is an error: an empty graph of our own prevents that."""
    global _graph_memory
    if _graph_memory is None:
        keeper, handle = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The CUDA Graph is empty")        # it is meant to be
            with torch.cuda.graph(keeper, pool=handle):
                pass
        _graph_memory = handle, keeper
    _live_graphs.add(graph)
    return _graph_memory[0]


def release_graph_memory() -> None:
    """After a model was unloaded: if no graph is left, their shared memory can go too."""
    global _graph_memory
    if not len(_live_graphs):
        _graph_memory = None


class DecodeGraphs:
    """Steps on static buffers, replayed as CUDA graphs (BUILD_LOG Step 57; any rows since Step 67).

    A graph replays the exact kernels it recorded, on the exact memory it recorded, so every input
    lives in one fixed int32 device buffer per row count n, laid out as
        tokens[n] | positions[n] | write block[n] | write slot[n] | lengths[n] | block tables[n, W] | logit rows[L]
        | prompt tiles[n, 2] (Step 68: (first row, rows), unused below PREFILL_FROM rows; empty tiles have 0 rows)
    and is refreshed with one copy before each replay. A row is one new token: a decode step has one
    per user, a prompt chunk of T tokens T rows of one sequence (lengths start+1..start+T: the causal
    mask). A step of R rows runs the smallest recorded size n >= R; rows R..n-1 are padding that writes
    and reads only `spare`, one KV block reserved from the pool for good. W covers the model's longest
    context; the kernel reads only as many blocks as each length needs. L = min(n, MAX_LOGIT_ROWS) slots
    say which row's logits each sequence returns (its last). On a CPU (tests) the same buffers run
    eagerly, without recording.
    """

    def __init__(self, model: "Transformer"):
        self.model = model
        self.pool = model.kv_pool()
        self.spare = self.pool.alloc()                       # never released
        self.W = BlockPool.blocks_for(model.max_seq)
        self.record = model.device.type == "cuda"
        self.G = model.cfg.n_heads // model.cfg.n_kv_heads    # query heads per KV head: the prompt tiles' rows (Step 87)
        self.copied = None                                   # Step 71: event after the last on-device step's input copy
        # Step 86c: EMBER_GPU_TRACE=1 records two timing events per replayed step (before its input copy, after its
        # replay); the engine adds one after sampling and reads all three once the step's tokens are on the host.
        self.timing = self.record and os.environ.get("EMBER_GPU_TRACE") == "1"
        self.last_events: tuple | None = None
        self._variants: dict[tuple, dict[int, tuple]] = {}

    @property
    def runs(self) -> dict[int, tuple]:
        """n -> (host buf, device buf, logits, graph), for the step as the model is set now: a graph replays
        what it recorded, so each variant of the step (fused or not, Step 59; own matrix-vector kernel or not, Step 60)
        is recorded separately."""
        return self._variants.setdefault(self.model._step_variant(), {})

    @staticmethod
    def logit_rows(n: int) -> int:
        return min(n, MAX_LOGIT_ROWS)

    @staticmethod
    def size_for(rows: int, seqs: int | None = None) -> int | None:
        """The recorded row count for `rows` rows of `seqs` sequences (default: one row each), or None."""
        n = next((n for n in GRAPH_SIZES if n >= rows), None)
        return n if n is not None and (seqs or rows) <= DecodeGraphs.logit_rows(n) else None

    def _fill(self, host: np.ndarray, n: int, seqs: list) -> None:
        W = self.W
        L = self.logit_rows(n)
        host[:] = 0
        host[2 * n:3 * n] = self.spare                       # padding rows: the spare block, slot 0,
        host[4 * n:5 * n] = 1                                # length 1
        tables = host[5 * n:5 * n + n * W].reshape(n, W)
        tables[:] = self.spare
        out = host[5 * n + n * W:5 * n + n * W + L]
        tiles = host[5 * n + n * W + L:].reshape(n, 2)
        from .gpu_attention import prefill_tiles
        for t, tile in enumerate(prefill_tiles([len(tok) for tok, _, _ in seqs], G=self.G)):
            tiles[t] = tile
        if seqs and n_rows_all_one(seqs):
            return self._fill_decode(host, n, seqs, tables, out)
        r = 0
        for i, (tok, cache, start) in enumerate(seqs):
            T = len(tok)
            _rows_into(host[:n], host[n:2 * n], host[2 * n:3 * n], host[3 * n:4 * n], host[4 * n:5 * n],
                       tables, r, tok, cache, start)
            out[i] = r + T - 1                               # the sequence's last row gives its logits
            r += T

    @staticmethod
    def _fill_decode(host: np.ndarray, n: int, seqs: list, tables: np.ndarray, out: np.ndarray) -> None:
        """_fill when every sequence brings one token (a decode step, Step 73): the per-row arrays in a few numpy
        operations, not six per sequence. Only the block tables are still copied sequence by sequence."""
        B = len(seqs)
        pos = np.fromiter((s for _, _, s in seqs), dtype=np.int64, count=B)
        host[:B] = [int(t[0]) for t, _, _ in seqs]
        host[n:n + B] = pos
        bidx = pos // BLOCK_SIZE
        for i, (_, cache, start) in enumerate(seqs):
            k = int(bidx[i]) + 1
            tables[i, :k] = cache.blocks[:k]
        host[2 * n:2 * n + B] = tables[np.arange(B), bidx]
        host[3 * n:3 * n + B] = pos % BLOCK_SIZE
        host[4 * n:4 * n + B] = pos + 1
        out[:B] = np.arange(B)

    def _setup(self, n: int) -> tuple:
        m = self.model
        host_t = torch.zeros(n * (7 + self.W) + self.logit_rows(n), dtype=torch.int32, pin_memory=self.record)
        host = host_t.numpy()
        self._fill(host, n, [])                              # all padding: warm-up writes only the spare block
        buf = host_t.to(m.device)
        graph = None
        if self.record:
            from .gpu_memory import recording, side_stream
            side = side_stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                    # compile Triton, create cuBLAS handles first
                for _ in range(2):
                    m._decode_step(buf, n, self.W)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with recording(graph, pool=_graph_pool(graph)):
                logits = m._decode_step(buf, n, self.W)
        else:
            logits = None
        return host_t, buf, logits, graph

    def run(self, seqs: list, on_device: bool = False, tokens_dev: torch.Tensor | None = None,
            raw: bool = False, out_rows: list[int] | None = None) -> torch.Tensor:
        """One step for seqs (any new tokens each, caches prepared); float32 logits of each sequence's last token
        [len(seqs), V] on the host, or on the device (a copy: the graph's output buffer is reused next step).
        out_rows (Step 107): the logits of these rows instead."""
        rows = sum(len(t) for t, _, _ in seqs)
        B = len(seqs) if out_rows is None else len(out_rows)     # rows of logits
        n = self.size_for(rows, B)
        if n not in self.runs:
            t0 = time.perf_counter()
            self.runs[n] = self._setup(n)
            if os.environ.get("EMBER_STEP_LOG"):        # Step 75: a recording while serving is a slow step
                print(f"[ember graph] recorded {n} rows, variant {self.model._step_variant()}, "
                      f"{(time.perf_counter() - t0) * 1e3:.0f} ms", file=sys.stderr, flush=True)
        host_t, buf, logits, graph = self.runs[n]
        if self.copied is not None:
            self.copied.synchronize()    # the last step's input copy has left the host buffer (on_device steps)
            self.copied = None
        self._fill(host_t.numpy(), n, seqs)
        if out_rows is not None:
            at = 5 * n + n * self.W
            host_t.numpy()[at:at + B] = out_rows
        ev0 = None
        if self.timing:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        buf.copy_(host_t, non_blocking=self.record)
        if tokens_dev is not None:      # Step 80b: the tokens come from the last step's samples, on the device
            buf[:rows].copy_(tokens_dev)
        if on_device and self.record:
            # The next step may refill the host buffer once this copy has left it. Step 80b: recorded here, right after
            # the copy, not after the replay: the next step's inputs can then be prepared and queued while this step
            # still runs (its own copy into `buf` waits behind this replay on the same stream).
            self.copied = torch.cuda.Event()
            self.copied.record()
        if graph is not None:
            graph.replay()
        else:
            logits = self.model._decode_step(buf, n, self.W)
        if ev0 is not None:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            self.last_events = (ev0, ev1)
        if on_device and raw and graph is not None:
            # Step 88: the graph's own output rows, no copy. Safe only for work queued on this stream before the next
            # replay (the engine's greedy sampling, queued right after this call), which then overwrites the buffer.
            return logits[:B]
        if on_device:                # no wait here: the caller samples on the device; the next step waits for the copy
            return logits[:B].to(torch.float32, copy=True)   # a copy even in float32: the buffer is the graph's
        return logits[:B].float().cpu()                      # waits for the GPU; the host buffer is free again


def n_rows_all_one(seqs: list) -> bool:
    return all(len(t) == 1 for t, _, _ in seqs)


def _rows_into(tokens, positions, wblock, wslot, lens, tables, r: int, tok, cache: "KVCache", start: int) -> None:
    """Write sequence rows r..r+T-1 (its T new tokens at positions start..start+T-1) into the step's arrays."""
    T = len(tok)
    pos = np.arange(start, start + T)
    blocks = np.asarray(cache.blocks[:BlockPool.blocks_for(start + T)], dtype=np.int32)
    tokens[r:r + T] = tok.numpy() if isinstance(tok, torch.Tensor) else tok
    positions[r:r + T] = pos
    wblock[r:r + T] = blocks[pos // BLOCK_SIZE]
    wslot[r:r + T] = pos % BLOCK_SIZE
    lens[r:r + T] = pos + 1
    tables[r:r + T, :len(blocks)] = blocks


# ----------------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------------
@dataclass
class LayerWeights:
    # Q, K and V projections stacked into one matrix (and gate + up likewise), so
    # each needs a single matmul call instead of several (BUILD_LOG Step 15).
    attn_norm: torch.Tensor
    wqkv: torch.Tensor            # [(H + 2*KVH) * D, d]
    bqkv: torch.Tensor | None
    wo: torch.Tensor
    q_norm: torch.Tensor | None
    k_norm: torch.Tensor | None
    mlp_norm: torch.Tensor
    w_gate_up: torch.Tensor | None    # [2 * intermediate, d]: gate rows, then up rows
    w_down: torch.Tensor | None
    moe: moe.Moe | None = None        # Step 103: experts instead of the two above (or mxfp4.MxExperts, Step 104)
    bo: torch.Tensor | None = None    # Step 104, gpt-oss: a bias for wo,
    sinks: torch.Tensor | None = None   # and [H]: one more score per head, that belongs to no token
    window: int = 0                   # how many positions a token sees, itself included (0: all)


class Transformer:
    def __init__(self, cfg: ModelConfig, weights: dict[str, torch.Tensor],
                 max_seq: int, dtype: torch.dtype):
        self.cfg = cfg
        self.dtype = dtype
        self.max_seq = max_seq

        def w(name: str) -> torch.Tensor:
            return weights.pop(name)

        def opt(name: str) -> torch.Tensor | None:
            return weights.pop(name, None)

        def fused(key: str, names: list[str]):
            if key in weights:          # already fused (4-bit weights from a file, Step 66)
                return weights.pop(key)
            return fuse([w(n) for n in names])

        self.embed = w("model.embed_tokens.weight")                 # [V, d]
        self.layers: list[LayerWeights] = []
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            a = p + "self_attn."
            biases = [opt(a + n + "_proj.bias") for n in "qkv"]
            experts = moe.take(weights, p, cfg, fused)
            self.layers.append(LayerWeights(
                attn_norm=w(p + "input_layernorm.weight"),
                wqkv=fused(p + "wqkv", [a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"]),
                bqkv=torch.cat(biases) if biases[0] is not None else None,
                wo=w(a + "o_proj.weight"),
                q_norm=opt(a + "q_norm.weight"),
                k_norm=opt(a + "k_norm.weight"),
                mlp_norm=w(p + "post_attention_layernorm.weight"),
                w_gate_up=None if experts else
                fused(p + "w_gate_up", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]),
                w_down=None if experts else w(p + "mlp.down_proj.weight"),
                moe=experts,
                bo=opt(a + "o_proj.bias"),
                sinks=opt(a + "sinks"),
                window=cfg.windows[i] if cfg.windows else 0,
            ))
        self.has_moe = any(L.moe is not None for L in self.layers)
        self.final_norm = w("model.norm.weight")
        # Many small models reuse the embedding matrix as the output layer
        # ("tied" embeddings); then the file has no separate lm_head.
        self.lm_head = opt("lm_head.weight")
        if self.lm_head is None:
            self.lm_head = self.embed
        leftover = [k for k in weights if "rotary_emb" not in k]
        if leftover:
            raise ValueError(f"Unused weights (unsupported variant?): {leftover[:5]}")

        self.device = self.final_norm.device   # where the weights live (Step 55: cpu or cuda)
        self.rope_cos, self.rope_sin = (t.to(self.device) for t in build_rope_tables(cfg, max_seq))

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, model_dir: str | Path, dtype: torch.dtype = torch.float32,
             max_seq: int = 4096, quant: str = "auto", prefill: str = "auto",
             repack: bool = True, kv_cache_mb: int = 2048,
             device: str = "cpu", q4_file: str | Path | None = None) -> "Transformer":
        """quant: "none" (float), "int8" (ours), "gguf" (a .gguf file's packed formats), or "auto":
        gguf for .gguf files, none otherwise. repack: GGUF Q4_K matrices are rearranged at load time
        for the faster kernel (Step 49); False keeps the file's layout (for comparisons).
        device: "cpu", or "cuda" for the PyTorch-on-GPU reference path (Step 55; float weights only,
        so a .gguf file is unpacked: use quant="none").
        quant="q4" (Step 66): the 4-bit matrices from `q4_file` (default: ember/q4.safetensors in the model
        directory, made by `python -m ember quantize`); those matrices are never loaded in full precision. Meant
        for cuda; on the CPU they run through a slow reference path."""
        model_dir = Path(model_dir)
        device = torch.device(device)
        if device.type != "cpu":
            from .compiler import missing           # Step 116: also finds the compiler for Triton
            if missing():
                raise RuntimeError(missing())
            if quant == "auto":
                quant = "none"
            if quant not in ("none", "q4"):
                raise ValueError(f"quant={quant!r} runs on the CPU only; on {device} use quant='none' or 'q4'")
        weights: dict[str, torch.Tensor] = {}
        q4, q4_meta, skip = {}, {}, set()
        if quant == "q4":
            if model_dir.suffix == ".gguf":
                raise ValueError("quant='q4' needs a Hugging Face model directory, not a .gguf file")
            from . import q4file
            q4, q4_meta = q4file.load(q4_file or q4file.default_path(model_dir, reading=True), model_dir, device, dtype)
            # names in the model's files that the 4-bit file replaces
            for name in q4:
                if name == "lm_head":
                    skip.add("lm_head.weight")
                    continue
                _, i, m = name.split(".")
                p = f"model.layers.{i}."
                skip.update({"wqkv": [p + f"self_attn.{x}_proj.weight" for x in "qkv"],
                             "wo": [p + "self_attn.o_proj.weight"],
                             "w_gate_up": [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"],
                             "w_down": [p + "mlp.down_proj.weight"]}[m])

        def add(name: str, t: torch.Tensor) -> None:
            if quant == "int8" and name.endswith(("proj.weight", "lm_head.weight", "w_gate_up")):
                # Quantize right away: the float copy of this one tensor is
                # freed before the next is read, so peak RAM stays small.
                weights[name] = Int8Linear(t)
            elif quant == "int8" and name == "model.embed_tokens.weight":
                weights[name] = Int8Embedding(t)
                if cfg.tie_word_embeddings:   # output layer shares this matrix
                    weights.setdefault("lm_head.weight", Int8Linear(t))
            elif t.dtype == torch.uint8:            # MXFP4 (Step 104): packed, not numbers to convert
                weights[name] = t.to(device).contiguous()
            else:
                # Each tensor goes to the device as it is read, so the host never holds them all.
                weights[name] = t.to(device=device, dtype=dtype).contiguous()

        if model_dir.suffix == ".gguf":
            from .ggml_quants import dequantize
            from .gguf import GGUFFile
            from .gguf_model import config_from_gguf, hf_name, tensor_rows
            from .quant import GGUFEmbedding, GGUFLinear, repack as repack_rows, rust_supports
            g = GGUFFile(model_dir)
            cfg = config_from_gguf(g)
            if quant == "auto":
                quant = "gguf"
            converted = set()
            for name, info in g.tensors.items():
                hf, raw = hf_name(name), tensor_rows(g, cfg, name)
                if quant == "gguf" and len(info.shape) == 2:
                    # Stage 8, Step 40: keep the file's packed format (zero-copy views of the file).
                    if hf == "model.embed_tokens.weight":
                        weights[hf] = GGUFEmbedding(raw, info.type_id)
                        if cfg.tie_word_embeddings and rust_supports(info.type_id):
                            weights.setdefault("lm_head.weight", GGUFLinear([(raw, info.type_id)]))
                        continue
                    if rust_supports(info.type_id):
                        tid = info.type_id
                        if repack:
                            raw, tid = repack_rows(raw, tid)
                            if tid != info.type_id:
                                info.release()   # one copy in RAM: the file's pages go back to the OS
                        weights[hf] = GGUFLinear([(raw, tid)])
                        continue
                    converted.add(info.type.name)       # no Rust kernel for it: our int8 instead
                    weights[hf] = Int8Linear(torch.from_numpy(dequantize(raw, info.type_id)))
                    continue
                # Step 39: unpack to float32, then as for Hugging Face weights (float or our int8).
                add(hf, torch.from_numpy(dequantize(raw, info.type_id)))
            if quant == "gguf" and cfg.tie_word_embeddings and "lm_head.weight" not in weights:
                weights["lm_head.weight"] = Int8Linear(weights["model.embed_tokens.weight"][
                    torch.arange(cfg.vocab_size)])
            if converted:
                print(f"note: {', '.join(sorted(converted))} weights converted to int8 "
                      "(no packed kernel for them yet)", file=sys.stderr)
        else:
            if quant == "auto":
                quant = "none"
            cfg = ModelConfig.from_dir(model_dir)
            if cfg.model_type == "granitemoe":
                raw_cfg, plain = json.loads((model_dir / "config.json").read_text()), add

                def add(name: str, t: torch.Tensor) -> None:
                    for new, part in moe.rename_granite(cfg, raw_cfg, name, t):
                        plain(new, part)
            # Big models split weights across several files ("shards") listed in an index.
            index = model_dir / "model.safetensors.index.json"
            if index.exists():
                files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            else:
                files = ["model.safetensors"]
            for fname in files:
                # safe_open memory-maps the file: tensors are read lazily, one at a time,
                # so we never hold both the bf16 and float32 copy of the whole model.
                with safe_open(model_dir / fname, framework="pt") as f:
                    for name in f.keys():
                        if name not in skip:
                            add(name, f.get_tensor(name))
            for name, qw in q4.items():     # Step 66: under the names Transformer() looks for
                if name == "lm_head":
                    weights["lm_head.weight"] = qw
                else:
                    _, i, m = name.split(".")
                    p = f"model.layers.{i}."
                    weights[{"wqkv": p + "wqkv", "wo": p + "self_attn.o_proj.weight", "w_gate_up": p + "w_gate_up",
                             "w_down": p + "mlp.down_proj.weight"}[m]] = qw
        max_seq = min(max_seq, cfg.max_position_embeddings)
        model = cls(cfg, weights, max_seq, dtype)
        model.kv_cache_mb = kv_cache_mb
        model.quant = quant
        model.q4_meta = q4_meta
        model.prefill = model.set_prefill(prefill)
        return model

    def set_prefill(self, mode: str) -> str:
        """Choose how int8 layers process prompt chunks (quant.PREFILL_MODES).
        "auto" (default): W8A8 when it can run here (int8 weights, ember_rs built,
        AVX-VNNI), else W8A16. An explicit "w8a8" that can't run falls back to W8A16
        with a warning. Returns the mode actually used. lm_head always stays W8A16."""
        from .kernels import w8a8_available
        from .quant import PREFILL_MODES, Int8Linear, w8a8_group
        if mode not in PREFILL_MODES + ("auto",):
            raise ValueError(f"prefill must be one of {PREFILL_MODES + ('auto',)}")
        if mode in ("w8a8", "auto"):
            reason = (w8a8_available() if self.quant == "int8"
                      else "it needs int8 weights (--quant int8)")
            if reason and mode == "w8a8":
                print(f"warning: --prefill w8a8 unavailable: {reason}; using w8a16", file=sys.stderr)
            mode = "w8a16" if reason else "w8a8"
        for L in self.layers:
            for w in (L.wqkv, L.wo, L.w_gate_up, L.w_down):
                if isinstance(w, Int8Linear):
                    w.prefill = mode if w8a8_group(w.shape[1]) else "w8a16"
        # Whole layers in Rust (Steps 35, 41) for Llama/Qwen2-style float32 layers whose
        # four matmuls Rust can do: int8 (W8A16 for decode, W8A8 for prompt chunks) or
        # packed GGUF formats. rust_chunks: prompt chunks too (int8 ones only with w8a8).
        from .kernels import rust
        from .quant import GGUFLinear, rust_supports

        def rust_can(w) -> bool:
            if isinstance(w, GGUFLinear):
                return all(rust_supports(tid) for _, tid in w.parts)
            return isinstance(w, Int8Linear) and w8a8_group(w.shape[1]) is not None

        mats = [w for L in self.layers for w in (L.wqkv, L.wo, L.w_gate_up, L.w_down)]
        self.rust_layers = (rust() is not None and self.dtype == torch.float32
                            and self.device.type == "cpu"
                            and all(L.q_norm is None and L.sinks is None for L in self.layers)
                            and all(rust_can(w) for w in mats))
        self.rust_chunks = self.rust_layers and (
            mode == "w8a8" or not any(isinstance(w, Int8Linear) for w in mats))
        self.prefill = mode
        return mode

    def _rust_layer_args(self) -> list[tuple]:
        """Per layer, the weights in the form ember_rs.forward_layer takes (numpy arrays
        sharing memory with the model's): built once."""
        from .quant import GGUFLinear

        def arg(w):   # int8: a (q, scale, wsum, group) tuple; GGUF: a list of parts
            return list(w.parts) if isinstance(w, GGUFLinear) else w.w8a8_args()

        if getattr(self, "_rust_args", None) is None:
            self._rust_args = [
                (L.attn_norm.numpy(), arg(L.wqkv),
                 None if L.bqkv is None else L.bqkv.numpy(), arg(L.wo),
                 L.mlp_norm.numpy(), arg(L.w_gate_up), arg(L.w_down))
                for L in self.layers]
        return self._rust_args

    def _rust_stack(self):
        """The layers' weights handed to Rust once (ember_rs.Layers), built on first use."""
        if getattr(self, "_rust_layers_obj", None) is None:
            from .kernels import rust
            self._rust_layers_obj = rust().Layers(self._rust_layer_args())
        return self._rust_layers_obj

    kv_cache_mb = 2048    # size of the KV block pool (Step 53); Transformer.load sets it

    def kv_block_bytes(self) -> int:
        c, width = self.cfg, self.tap.width if self.tap else 0
        return BLOCK_SIZE * (2 * c.n_layers * c.n_kv_heads * c.head_dim + width) * torch.tensor([], dtype=self.dtype).element_size()

    def kv_pool(self) -> BlockPool:
        """This model's KV block pool, made on first use."""
        if getattr(self, "_kv_pool", None) is None:
            width, per_block = self.tap.width if self.tap else 0, self.kv_block_bytes()
            n = max(1, int(self.kv_cache_mb * 2**20 / per_block))
            self._kv_pool = BlockPool(self.cfg, n, self.dtype, self.device,
                                      self.sleeper.kv_arena(n * per_block) if self.sleeper else None, h_width=width)
        return self._kv_pool

    tap = None            # Step 109: ember.eagle.Tap, keeps hidden states for a drafter
    sleeper = None        # Step 91: ember.sleep.Sleeper once make_sleepable was called

    extra_weights: tuple = ()       # names of weights only a subclass has (ember/eagle.py)

    def make_sleepable(self, drafter: "Transformer | None" = None) -> None:
        """Let this model (and its drafter's) leave the device and come back at the same addresses. Before its first step."""
        from .sleep import Sleeper
        self.sleeper = Sleeper(self, drafter)
        if drafter is not None:
            drafter.sleeper = self.sleeper

    def new_cache(self, max_seq: int | None = None) -> KVCache:
        """An empty cache for up to max_seq positions (default: the model's). Takes no memory
        until written: blocks come from the pool as positions are filled."""
        return KVCache(self.kv_pool(), max_seq or self.max_seq)

    def weight_bytes(self) -> int:
        seen, total = set(), 0
        tensors = [self.embed, self.final_norm, self.lm_head]
        for L in self.layers:
            tensors += [t for name, t in vars(L).items() if t is not None and name != "window"]
        for t in tensors:
            if id(t) not in seen:
                seen.add(id(t))
                total += t.nbytes
        return total

    # ------------------------------------------------------------- attention
    # Step 56: decode-only batches on a GPU use one Triton kernel for all users' attention
    # (ember/gpu_attention.py). "auto": on CUDA; "on": also on the CPU (with TRITON_INTERPRET=1,
    # for tests); "off": always the per-sequence PyTorch path below (the Step 55 reference).
    attention_kernel = "auto"

    # Step 57: decode steps that use the kernel run as CUDA graphs. "auto": on CUDA; "on": also on the
    # CPU, without recording (the static-buffer path, for tests); "off": the Step 56 path.
    cuda_graphs = "auto"

    def _use_graphs(self, rows: int, n_seqs: int | None = None) -> bool:
        if self.has_moe and not all(L.moe is None or L.moe.static for L in self.layers):
            return False                    # which experts run is known only during the step (Step 103)
        if self.cuda_graphs == "off" or DecodeGraphs.size_for(rows, n_seqs) is None:
            return False
        return self.cuda_graphs == "on" or self.device.type == "cuda"

    def _decode_graphs(self) -> DecodeGraphs:
        g = getattr(self, "_graphs", None)
        if g is None or g.pool is not self.kv_pool():
            g = self._graphs = DecodeGraphs(self)
        return g

    # Step 59: the decode step's small ops (norms + residual adds, RoPE + KV writes, SiLU x up) as three
    # fused Triton kernels. "auto": on CUDA; "on": also on the CPU (Triton's interpreter, for tests).
    fused_ops = "auto"

    def _use_fused(self) -> bool:
        if self.fused_ops == "off" or self.layers[0].q_norm is not None:
            return False
        from .gpu_fused import supported
        return supported(self.cfg) and (self.fused_ops == "on" or self.device.type == "cuda")

    # Step 60: our matrix-vector kernel for one user's decode step (fused step only); more users use cuBLAS.
    # "auto": on CUDA; "on": also on the CPU (interpreter, tests); "off": cuBLAS. gemv_skip: (N, K) shapes where
    # cuBLAS measured faster on the L4, which keep cuBLAS.
    gemv = "auto"
    gemv_skip: frozenset = frozenset()

    def _use_gemv(self) -> bool:
        from .gpu_q4 import Q4Weight
        ok = (torch.Tensor, Q4Weight)
        return (self.gemv != "off" and isinstance(self.lm_head, ok) and isinstance(self.layers[0].wo, ok)
                and (self.gemv == "on" or self.device.type == "cuda"))

    def to_4bit(self, group: int = 32, lm_head: bool = False, method: str = "search_w",
                calib_ids: list[int] | None = None, groups: dict[str, int] | None = None) -> "Transformer":
        """Step 61-62: the layers' matrices (and lm_head if asked) to 4 bits in groups of `group` weights, each with
        an fp16 scale and minimum (ember/gpu_q4.py). The embedding stays as it is (with tied embeddings lm_head
        becomes a separate 4-bit copy).
        method: how the 4-bit values are chosen (ember/quantize4.py): rtn | search | search_w | gptq | gptq_search;
        the last three need calib_ids (calibration text, e.g. quantize4.calibration_ids(tokenizer)). Default
        search_w: Step 62's choice, +4.7% perplexity on Qwen2.5-1.5B (round-to-nearest: +11.8%); it needs only each
        input's mean square. The gptq methods hold every matrix's full x^T x at once (~10 GB for Qwen2.5-1.5B).
        groups: a different group size for some matrices, e.g. {"w_down": 16}."""
        from .gpu_q4 import Q4Weight
        from .quantize4 import NAMES, calibrate
        if self.has_moe:
            raise ValueError("4-bit weights for mixture-of-experts models are not there yet")
        Hs = {}
        if method in ("search_w", "gptq", "gptq_search"):
            if not calib_ids:
                raise ValueError(f"method {method!r} needs calibration tokens (calib_ids)")
            Hs = calibrate(self, calib_ids, full=method.startswith("gptq"), lm_head=lm_head)
        groups = groups or {}
        for i, L in enumerate(self.layers):
            for name in NAMES:
                w = getattr(L, name)
                setattr(L, name, Q4Weight(w, groups.get(name, group), method, Hs.pop((i, name), None)))
                del w
        if lm_head:     # Step 65: weighted by its inputs' mean squares when calibrated (a separate copy if tied)
            H = Hs.pop("lm_head", None)
            self.lm_head = Q4Weight(self.lm_head, group, "search_w" if H is not None else
                                    "rtn" if method == "rtn" else "search", H)
        self._graphs = None                   # graphs recorded before would replay the old weights
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    # Step 78: 2-16 rows of bf16 / fp16 / fp32 weights: our thin matmul (ember/gpu_gemv.py: gemm_small) where it
    # timed faster than cuBLAS for that (shape, rows). "auto": on CUDA; "on": also on the CPU (interpreter, tests);
    # "off": cuBLAS, as before.
    small_gemm = "auto"

    def _use_small_gemm(self) -> bool:
        return self.small_gemm != "off" and (self.small_gemm == "on" or self.device.type == "cuda")

    def _step_variant(self) -> tuple:
        gemv = self._use_gemv()
        from . import gpu_q4
        return (self._use_fused(), gemv, self.gemv_skip if gemv else None, self._use_small_gemm(), gpu_q4.tinygemm)

    def _decode_step(self, buf: torch.Tensor, n: int, W: int) -> torch.Tensor:
        """One step of n rows whose inputs are all in `buf` (DecodeGraphs' layout). Only GPU work, no reads
        back to the host, so it can be recorded as a CUDA graph. Returns the logits of the logit rows [L, V]."""
        tokens, positions = buf[:n].long(), buf[n:2 * n].long()
        meta = DecodeMeta(tables=buf[5 * n:5 * n + n * W].view(n, W), lens=buf[4 * n:5 * n],
                          write_block=buf[2 * n:3 * n].long(), write_slot=buf[3 * n:4 * n].long())
        L = DecodeGraphs.logit_rows(n)
        out_rows = buf[5 * n + n * W:5 * n + n * W + L].long()
        if n >= PREFILL_FROM:
            meta.tiles = buf[5 * n + n * W + L:].view(n, 2)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]
        return self._rows_forward(self.embed[tokens].to(self.dtype), cos, sin, meta, out_rows)

    def _rows_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, meta: "DecodeMeta",
                      out_rows: torch.Tensor | None) -> torch.Tensor:
        """Every layer for the rows in x (one new token each, any mix of sequences: Step 67), attention through
        the kernel and `meta`; then lm_head on `out_rows` (None: on every row). Graph-safe: no host reads."""
        eps = self.cfg.rms_norm_eps
        if self._use_fused():
            h = self._decode_layers_fused(x, cos, sin, meta)          # already through the final norm
            n = None
            if out_rows is not None:
                n, out_rows = out_rows.numel(), _pad_rows(out_rows)
                h = h[out_rows]
            if 2 <= h.shape[0] <= 16 and self._use_small_gemm():      # Step 78
                y = _small_mm(h, self.lm_head)
            else:
                y = linear(h, self.lm_head)
            return y if n is None or n == y.shape[0] else y[:n]
        ones, states = [1] * x.shape[0], []
        for i, L in enumerate(self.layers):
            if self.tap is not None and i in self.tap.layers:
                states.append(x)
            x = x + self._attention(rms_norm(x, L.attn_norm, eps), L, i, None, ones, cos, sin, meta)
            x = x + self._mlp(rms_norm(x, L.mlp_norm, eps), L)
        if states:
            self.tap.write(states, self.kv_pool(), meta.write_block, meta.write_slot)
        if out_rows is not None:
            x = x[out_rows]
        return linear(rms_norm(x, self.final_norm, eps), self.lm_head)

    def _pick_mm(self, n: int):
        """The matrix product of a fused step with n rows."""
        if n == 1 and self._use_gemv():         # Step 60 (bf16), Step 61 (4-bit)
            from .gpu_gemv import gemv
            from .gpu_q4 import Q4Weight, q4_gemv
            skip = self.gemv_skip

            def mm(v, w, b=None):
                if isinstance(w, Q4Weight):
                    return w(v, b) if w.single else q4_gemv(v, w, b)
                return linear(v, w, b) if tuple(w.shape) in skip else gemv(v, w, b)
            return mm
        if 2 <= n <= 16 and self._use_small_gemm():      # Step 78
            return _small_mm
        return linear

    def _decode_layers_fused(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                             meta: "DecodeMeta") -> torch.Tensor:
        """The layers of `_decode_step` with fused small ops (Step 59): per layer 4 matmuls, the attention
        kernel and 4 fused kernels. The residual add after attention is done by the MLP's norm kernel, the
        one after the MLP by the next layer's attention norm (or the final norm). Returns the final norm's
        output for every row (the caller picks rows for lm_head)."""
        from .gpu_fused import add_rms_norm, rope_kv_write, silu_mul
        cfg, pool, eps = self.cfg, self.kv_pool(), self.cfg.rms_norm_eps
        n, H, KVH, D = x.shape[0], cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        mm = self._pick_mm(n)
        tap, states = self.tap, []
        x, h = add_rms_norm(x, None, self.layers[0].attn_norm, eps)
        for i, L in enumerate(self.layers):
            if tap is not None and i in tap.layers:
                states.append(x)
            q = rope_kv_write(mm(h, L.wqkv, L.bqkv), cos, sin, pool.k, pool.v, i,
                              meta.write_block, meta.write_slot, H, KVH)
            a = self._kernel_attention(q, i, meta)
            x, h = add_rms_norm(x, mm(a.reshape(n, H * D), L.wo, L.bo), L.mlp_norm, eps)
            m = L.moe(h) if L.moe is not None else mm(silu_mul(mm(h, L.w_gate_up)), L.w_down)
            nxt = self.layers[i + 1].attn_norm if i + 1 < len(self.layers) else self.final_norm
            x, h = add_rms_norm(x, m, nxt, eps)
        if tap is not None:
            tap.write(states, pool, meta.write_block, meta.write_slot)
        return h

    # Step 67: prompt chunks, mixed batches and speculative checks (more than one new token per sequence) as rows
    # through the attention kernel and the fused step, like decode rows. "auto": with the kernel; "off": such
    # batches take the Step 55 path (per-sequence PyTorch attention), as before Step 67.
    fused_prompts = "auto"

    # Step 68: "auto": few rows split each row's positions over several programs (FlashDecoding), steps of
    # >= PREFILL_FROM rows use the tiled prompt kernel; "off": one program per (row, KV head), as Steps 56-67.
    attention_splits = "auto"
    prefill_attention = "auto"

    def _kernel_attention(self, q: torch.Tensor, layer: int, meta: "DecodeMeta") -> torch.Tensor:
        from .gpu_attention import paged_decode_attention, paged_prefill_attention
        pool, scale = self.kv_pool(), self.cfg.head_dim ** -0.5
        only = {"sinks": self.layers[layer].sinks, "window": self.layers[layer].window}
        if meta.tiles is not None and self.prefill_attention != "off":
            return paged_prefill_attention(q, pool.k, pool.v, layer, meta.tables, meta.lens, meta.tiles, scale, **only)
        return paged_decode_attention(q, pool.k, pool.v, layer, meta.tables, meta.lens, scale,
                                      splits=1 if self.attention_splits == "off" else None, **only)

    def _use_attention_kernel(self, lens: list[int]) -> bool:
        if self.attention_kernel == "off" or (self.fused_prompts == "off" and any(T != 1 for T in lens)):
            return False
        return self.attention_kernel == "on" or self.device.type == "cuda"

    def _decode_meta(self, seqs: list, lens: list[int] | None = None) -> "DecodeMeta":
        """What the kernel needs for one step, built once per step on the host and copied to the device in one
        go; all layers reuse it. One row per new token (Step 67): its sequence's block table (padded), its length
        (position + 1) and the block and slot its key/value goes to."""
        lens = lens or [len(t) for t, _, _ in seqs]
        R = sum(lens)
        W = max(BlockPool.blocks_for(start + T) for (_, _, start), T in zip(seqs, lens))
        # A multiple of 16 (Step 75): the kernels take the width as an integer, and Triton compiles one version for
        # multiples of 16 and another for the rest; a width that changes with the prompt's length then compiled
        # new kernels while serving (~1.8 s, e.g. 63 then 64 blocks).
        W = -(-W // 16) * 16
        buf = np.zeros(R * W + 3 * R, dtype=np.int32)
        tables = buf[:R * W].reshape(R, W)
        scratch = np.zeros((2, R), dtype=np.int32)       # tokens and positions: not needed here
        r = 0
        for (tok, cache, start), T in zip(seqs, lens):
            _rows_into(scratch[0], scratch[1], buf[R * W + R:R * W + 2 * R], buf[R * W + 2 * R:],
                       buf[R * W:R * W + R], tables, r, np.zeros(T, dtype=np.int32), cache, start)
            r += T
        if R >= PREFILL_FROM:
            from .gpu_attention import prefill_tiles
            G = self.cfg.n_heads // self.cfg.n_kv_heads
            buf = np.concatenate([buf, np.asarray(prefill_tiles(lens, G=G), dtype=np.int32).reshape(-1)])
        t = _to_dev(torch.from_numpy(buf), self.device)
        e = R * W + 3 * R
        return DecodeMeta(tables=t[:R * W].view(R, W), lens=t[R * W:R * W + R],
                          write_block=t[R * W + R:R * W + 2 * R].long(),
                          write_slot=t[R * W + 2 * R:e].long(),
                          tiles=t[e:].view(-1, 2) if R >= PREFILL_FROM else None)

    def _attention(self, x: torch.Tensor, L: LayerWeights, layer_idx: int,
                   seqs: list, lens: list[int], cos: torch.Tensor,
                   sin: torch.Tensor, meta: "DecodeMeta | None" = None) -> torch.Tensor:
        """x holds the new tokens of *all* sequences, stacked: [sum(lens), d]."""
        cfg = self.cfg
        N = x.shape[0]
        H, KVH, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim

        # Project every token of every sequence at once (one fused matmul):
        # this is where batching pays off, since the weights are read once.
        q, k, v = linear(x, L.wqkv, L.bqkv).split([H * D, KVH * D, KVH * D], dim=-1)
        q = q.reshape(N, H, D)
        k = k.reshape(N, KVH, D)
        v = v.reshape(N, KVH, D)

        if L.q_norm is not None:  # Qwen3
            q = rms_norm(q, L.q_norm, cfg.rms_norm_eps)
            k = rms_norm(k, L.k_norm, cfg.rms_norm_eps)

        # Encode each token's own position into its q and k.
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if meta is not None:
            # Step 56: one indexed write stores every user's new key/value in its block, then one
            # kernel does every user's attention, reading the pool through the block tables.
            pool = self.kv_pool()
            pool.k[meta.write_block, layer_idx, meta.write_slot] = k
            pool.v[meta.write_block, layer_idx, meta.write_slot] = v
            out = self._kernel_attention(q, layer_idx, meta)
            return linear(out.reshape(N, H * D), L.wo, L.bo)

        # Attention itself is per sequence: each has its own cache and length.
        outs, off = [], 0
        for (_, cache, start), T in zip(seqs, lens):
            outs.append(self._attend(q[off:off + T], k[off:off + T], v[off:off + T],
                                     layer_idx, cache, start))
            off += T
        out = outs[0] if len(outs) == 1 else torch.cat(outs)
        return linear(out, L.wo, L.bo)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                layer_idx: int, cache: KVCache, start: int) -> torch.Tensor:
        """Attention for one sequence's T new tokens at positions start..start+T-1."""
        cfg = self.cfg
        T = q.shape[0]
        H, KVH, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        G = H // KVH

        # Save this step's keys/values in the sequence's blocks, then read back everything
        # seen so far through its block table (paged KV cache, Step 53).
        S = start + T
        pool, bs = cache.pool, BLOCK_SIZE
        dev = q.device
        table = torch.tensor(cache.blocks[:-(-S // bs)], device=dev)
        pos = torch.arange(start, S, device=dev)
        pool.k[table[pos // bs], layer_idx, pos % bs] = k
        pool.v[table[pos // bs], layer_idx, pos % bs] = v
        keys = pool.k[table, layer_idx].reshape(-1, KVH, D)[:S]     # [S, KVH, D]
        values = pool.v[table, layer_idx].reshape(-1, KVH, D)[:S]

        # Grouped-Query Attention: query heads h = kv*G + g share KV head kv.
        # Reshape queries into [KVH, G, T, D] so one KV head serves its G queries
        # by broadcasting (no copying of K/V).
        q = q.reshape(T, KVH, G, D).permute(1, 2, 0, 3)     # [KVH, G, T, D]
        keys = keys.permute(1, 0, 2).unsqueeze(1)           # [KVH, 1, S, D]
        values = values.permute(1, 0, 2).unsqueeze(1)       # [KVH, 1, S, D]

        # How much should each query attend to each key? Scores are computed and kept in
        # float32 even when the model runs in 16 bits (Step 55): Qwen2.5's scores reach ~1,700,
        # where bf16 can only store every 8th number, which distorts the softmax badly.
        # (FlashAttention does the same: scores in float32, probabilities cast to 16 bits for
        # the multiply with V.) For a float32 model .float() is a no-op.
        scores = (q.float() @ keys.float().transpose(-1, -2)) / math.sqrt(D)  # [KVH, G, T, S]

        # Causal mask: the token at absolute position (start+i) must not
        # see keys at positions > start+i. When decoding (T == 1) the single
        # new token may see everything, so no mask is needed.
        L = self.layers[layer_idx]
        if T > 1 or L.window:
            q_pos = torch.arange(start, S, device=dev).unsqueeze(1)     # [T, 1]
            k_pos = torch.arange(S, device=dev).unsqueeze(0)            # [1, S]
            hidden = k_pos > q_pos
            if L.window:
                hidden = hidden | (k_pos <= q_pos - L.window)
            scores = scores.masked_fill(hidden, float("-inf"))
        if L.sinks is not None:     # one more place to look at, with nothing there
            scores = torch.cat([scores, L.sinks.float().view(KVH, G, 1, 1).expand(-1, -1, T, 1)], dim=-1)

        probs = torch.softmax(scores, dim=-1)[..., :S].to(q.dtype)
        out = probs @ values                                # [KVH, G, T, D]
        return out.permute(2, 0, 1, 3).reshape(T, H * D)   # back to [T, H*D]

    # ------------------------------------------------------------------- MLP
    @staticmethod
    def _mlp(x: torch.Tensor, L: LayerWeights) -> torch.Tensor:
        if L.moe is not None:
            return L.moe(x)
        # SwiGLU: a "gate" decides, per hidden unit, how much of "up" passes.
        gate, up = linear(x, L.w_gate_up).chunk(2, dim=-1)
        return linear(F.silu(gate) * up, L.w_down)

    def _plain_layers(self, x: torch.Tensor, seqs: list, lens: list[int], cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """All layers with PyTorch's operations, attention sequence by sequence (the reference path)."""
        eps, states = self.cfg.rms_norm_eps, []
        for i, L in enumerate(self.layers):
            if self.tap is not None and i in self.tap.layers:
                states.append(x)
            x = x + self._attention(rms_norm(x, L.attn_norm, eps), L, i, seqs, lens, cos, sin)
            x = x + self._mlp(rms_norm(x, L.mlp_norm, eps), L)
        if states:
            at = torch.tensor([(c.blocks[p // BLOCK_SIZE], p % BLOCK_SIZE) for (_, c, s), T in zip(seqs, lens)
                               for p in range(s, s + T)], device=x.device)
            self.tap.write(states, self.kv_pool(), at[:, 0], at[:, 1])
        return x

    # --------------------------------------------------------------- forward
    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, cache: KVCache, start: int,
                all_logits: bool = False) -> torch.Tensor:
        """Run T new tokens (at positions start..start+T-1) of one sequence.

        Returns float32 logits: [T, V] if all_logits else [1, V] (just the last
        token, which is all generation needs; this skips a big matmul).
        """
        return self.forward_batch([(tokens, cache, start)], all_logits=all_logits)

    @torch.inference_mode()
    def forward_batch(self, seqs: list[tuple[torch.Tensor, KVCache, int]],
                      all_logits: bool = False, on_device: bool = False,
                      tokens_dev: torch.Tensor | None = None, raw: bool = False,
                      out_rows: list[int] | None = None) -> torch.Tensor:
        """Run new tokens of several sequences together (continuous batching).

        seqs: (tokens [T_i], that sequence's KV cache, position of its first new token).
        Sequences may be at different stages: one prefilling a 200-token chunk
        while others decode a single token each.

        Returns float32 logits for the last new token of each sequence: [len(seqs), V].
        With all_logits: logits for every token, [sum T_i, V], sequence after sequence (on_device as one graph step,
        if it has at most MAX_LOGIT_ROWS rows: a check of guesses, Step 107).
        out_rows (Step 109b): logits for these rows of the stacked tokens instead, in this order.
        on_device (Step 71): leave them on the model's device (the engine samples there, all rows at once);
        otherwise they are copied to the host.
        tokens_dev (Step 80b): one token per sequence, already on the device (the last step's samples, not yet seen by
        the host); the token lists in seqs are then placeholders of length 1.
        raw (Step 88, with on_device): a graph step may return its output buffer's rows as they are (model dtype, no
        copy); only for a caller that consumes them on the device before the next step is launched.
        """
        out = (lambda t: t.float()) if on_device else (lambda t: t.float().cpu())
        lens = [len(t) for t, _, _ in seqs]
        if all_logits:
            out_rows = range(sum(lens))
        pool = self.kv_pool()
        for (_, cache, start), T in zip(seqs, lens):
            if start + T > cache.max_seq:
                raise ValueError(f"Context full: {start + T} > {cache.max_seq} tokens")
            if cache.pool is not pool:
                raise ValueError("this cache belongs to another model's KV pool")
            if start > cache.length:
                raise ValueError(f"positions {cache.length}..{start - 1} were never filled")
        if len({id(c) for _, c, _ in seqs}) < len(seqs):
            raise ValueError("one cache appears twice in the batch")
        for (_, cache, start), T in zip(seqs, lens):
            cache.prepare_write(start, start + T)   # new blocks, copy-on-write of shared ones

        if (on_device or not all_logits) and self._use_attention_kernel(lens) and \
                self._use_graphs(sum(lens), len(seqs) if out_rows is None else len(out_rows)):
            # Step 57: a step as one CUDA graph replay (inputs copied in, logits copied out); since Step 67 also
            # prompt chunks and mixed batches (rows, not users).
            logits = self._decode_graphs().run(seqs, on_device=on_device, tokens_dev=tokens_dev, raw=raw,
                                               out_rows=out_rows)
            for (_, cache, start), T in zip(seqs, lens):
                cache.length = start + T
            return logits

        if tokens_dev is not None:
            tokens = tokens_dev
        elif isinstance(seqs[0][0], torch.Tensor):
            tokens = torch.cat([t for t, _, _ in seqs]) if len(seqs) > 1 else seqs[0][0]
        else:                                               # lists of ids (the engine, Step 73)
            tokens = torch.tensor([i for t, _, _ in seqs for i in t])
        tokens = _to_dev(tokens, self.device)
        if len(seqs) == 1:
            s0 = seqs[0][2]
            cos, sin = self.rope_cos[s0:s0 + lens[0]], self.rope_sin[s0:s0 + lens[0]]
        else:
            positions = torch.cat([torch.arange(s, s + T) for (_, _, s), T in zip(seqs, lens)])
            positions = _to_dev(positions, self.device)
            cos, sin = self.rope_cos[positions], self.rope_sin[positions]

        x = self.embed[tokens].to(self.dtype)               # [sum(lens), d]
        eps = self.cfg.rms_norm_eps
        if getattr(self, "rust_layers", False) and (sum(lens) <= SMALL_M or self.rust_chunks):
            # Decode steps, speculative checks and prompt chunks, of one sequence or several:
            # whole layers in Rust (Steps 35, 41), all layers in one call (Step 44c), all
            # sequences in one pass over the weights (Step 51), keys/values in the block pool
            # (Steps 52-53).
            x = x.contiguous()
            xn, cn, sn = x.numpy(), cos.contiguous().numpy(), sin.contiguous().numpy()
            self._rust_stack().forward_paged(xn, pool.k.numpy(), pool.v.numpy(), [c.table() for _, c, _ in seqs],
                                             [s for _, _, s in seqs], lens, cn, sn, eps)
        elif self._use_attention_kernel(lens):
            # Step 67: any rows through the kernel (and the fused ops), eagerly: more rows or sequences than a graph.
            meta = self._decode_meta(seqs, lens)
            pick = None if all_logits else _to_dev(torch.tensor(lens), self.device).cumsum(0) - 1 if out_rows is None \
                else _to_dev(torch.tensor(out_rows), self.device)
            logits = self._rows_forward(x, cos, sin, meta, pick)
            for (_, cache, start), T in zip(seqs, lens):
                cache.length = start + T
            return out(logits)
        else:
            x = self._plain_layers(x, seqs, lens, cos, sin)
        for (_, cache, start), T in zip(seqs, lens):
            cache.length = start + T

        if out_rows is None:
            # Row index of each sequence's last token in the stacked matrix.
            x = x[torch.tensor(lens, device=self.device).cumsum(0) - 1]
        elif not all_logits:
            x = x[torch.tensor(out_rows, device=self.device)]
        x = rms_norm(x, self.final_norm, eps)
        # Logits go back to the host unless the caller samples on the device (a no-op on the CPU).
        return out(linear(x, self.lm_head))
