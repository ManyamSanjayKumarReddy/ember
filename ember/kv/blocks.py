"""The KV cache: a pool of blocks that all conversations share, and one conversation's view of it."""

from __future__ import annotations

import hashlib
import itertools
from collections import OrderedDict, deque

import numpy as np
import torch

from ..model.config import ModelConfig


def _to_dev(t: torch.Tensor, device) -> torch.Tensor:
    """A host tensor on `device` without waiting for queued GPU work (Step 80b): a copy from ordinary (pageable)
    memory is synchronous, so on a GPU it goes through a fresh pinned copy, non-blocking. The pinned block is kept
    until the copy has run (PyTorch's host allocator records an event for it)."""
    if t.device.type != "cpu" or torch.device(device).type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


# ----------------------------------------------------------------------------
# Remember keys/values of every token we've already processed.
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
        """h_width (Step 109): also a vector of this width per position, h: [blocks, BLOCK_SIZE, h_width] (ember/speculative/eagle.py).
        arena: ember.gpu.memory.Arena the pool's memory comes from (Step 91: a model that can sleep),
        or pinned RAM (ember/kv/store.py)."""
        if n_blocks < 1:
            raise ValueError("the KV pool needs at least one block")
        shape = (n_blocks, cfg.n_kv_layers, BLOCK_SIZE, cfg.n_kv_heads, cfg.head_dim)
        # On a GPU (Step 55) the whole pool is reserved in GPU memory at once.
        empty = arena.empty if arena is not None else lambda s, d: torch.empty(s, dtype=d, device=device)
        self.k = empty(shape, dtype)
        self.v = empty(shape, dtype)
        self.h = empty((n_blocks, BLOCK_SIZE, h_width), dtype) if h_width else None
        # Step 92: called with the cached blocks about to be evicted (KVStore.save). Step 93b: it may return a CUDA event;
        # until that has passed, the blocks are still being copied away and wait here.
        self.spill = None
        self.leaving: deque[tuple[object, list[int]]] = deque()
        self.states = None              # ember.kv.state.StatePool of a hybrid model on a GPU (Step 124)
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
        self.state = None            # ember.kv.state.RunState of a hybrid model (Step 123)
        self.on_way: list = []       # names of the saved states this text passed when it was found in the cache
        self.lost = 0                # tokens whose keys and values were there, but no state to go on from

    def __del__(self):
        self.free()

    def free(self) -> None:
        """Give every block back to the pool (cached ones stay findable until reused). Last block first (Step 92): the
        pool evicts the oldest first, and without its first block a conversation's others cannot be found."""
        for b in reversed(getattr(self, "blocks", ())):
            self.pool.release(b)
        self.blocks = []
        self._table = None
        state = getattr(self, "state", None)
        if state is not None and state.slot is not None:
            self.pool.states.give_back(state)

    def filled(self, n: int) -> None:
        """A step is complete: the first n positions hold their tokens."""
        self.length = n
        if self.state is not None:
            self.state.length = n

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
        if self.state is not None and n != self.state.length:
            raise ValueError(f"this model's running state is at {self.state.length}, it cannot be cut back to {n}")
        out = KVCache(self.pool, capacity)
        out.state = None if self.state is None else self.state.copy()
        out.blocks = [self.pool.share(b) for b in self.blocks[:BlockPool.blocks_for(n)]]
        out.length = n
        return out
