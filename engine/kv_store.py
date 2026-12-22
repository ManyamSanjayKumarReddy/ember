"""KV blocks in RAM: where cached conversations go when they leave the GPU (BUILD_LOG Step 92; VISION F11, F11b).

The GPU's block pool (model.BlockPool) finds cached blocks by fingerprint. `KVStore` is a second pool with the same
bookkeeping whose blocks lie in pinned RAM:
- `save`: blocks about to be forgotten on the GPU (the model goes to sleep, or the pool needs room) are copied here;
- `restore`: the blocks of one prompt that are only here are copied back and registered in the GPU pool again.
Copies are queued on the engine's GPU stream, in order with the steps that write and read the blocks, so nothing waits.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .model import BLOCK_SIZE, BlockPool, PoolFull, block_digest


class _Pinned:
    """Where BlockPool takes its memory from here: RAM the GPU can copy from and to at full speed."""

    def __init__(self, pin: bool):
        self.pin = pin

    def empty(self, shape, dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, pin_memory=self.pin)


class KVStore:
    def __init__(self, pool: BlockPool, max_bytes: int):
        """All of max_bytes is pinned now: pinning later, a piece at a time, slowed the steps around it by 25%, from
        a thread too (Step 92)."""
        self.pool = pool
        _, layers, _, heads, dim = pool.k.shape
        self.host = BlockPool(SimpleNamespace(n_layers=layers, n_kv_heads=heads, head_dim=dim),
                              max(1, max_bytes // pool.block_bytes()), pool.k.dtype,
                              arena=_Pinned(pool.k.device.type == "cuda"))
        self.saved = self.restored = 0                  # blocks copied, for metrics and tests

    def n_cached(self) -> int:
        return len(self.host.meta)

    def nbytes(self) -> int:
        """RAM holding cached blocks."""
        return self.n_cached() * self.host.block_bytes()

    def clear(self) -> None:
        for s in list(self.host.meta):
            self.host.unregister(s)

    # ------------------------------------------------------------------ GPU -> RAM
    def _known(self, parent: bytes, tokens: tuple[int, ...], digest: bytes | None) -> bool:
        """Does RAM hold this block already? Then it counts as just used."""
        h = self.host
        if digest is not None:
            s = h.full.get(digest)
        else:
            s = next((c for c in h.children.get(parent, ()) if h.meta[c][1][:len(tokens)] == tokens), None)
        if s is None:
            return False
        if s in h.idle:
            h.idle.move_to_end(s)
        return True

    def save(self, blocks: list[int]) -> None:
        """Copy these registered blocks of the GPU pool to RAM (oldest first; if they don't all fit, the newest)."""
        h, pairs = self.host, []
        for b in blocks[-h.n_blocks:]:
            parent, tokens, digest = self.pool.meta[b]
            if self._known(parent, tokens, digest):
                continue
            try:
                s = h.alloc()
            except PoolFull:                            # every slot is being restored right now: let this block go
                break
            h.register(s, parent, tokens)
            h.release(s)
            pairs.append((b, s))
        self._copy(pairs, to_gpu=False)
        self.saved += len(pairs)

    # ------------------------------------------------------------------ RAM -> GPU
    def restore(self, tokens: list[int]) -> int:
        """Bring back the cached blocks of this prompt that only RAM holds, so that the GPU pool's `match` finds them.
        Returns how many blocks were copied."""
        pool, h = self.pool, self.host
        if not h.meta:
            return 0
        held, used, plan = [], [], []                   # GPU blocks / RAM slots nobody may evict meanwhile; the copies

        def fetch(slot: int) -> bool:
            h.share(slot)
            used.append(slot)
            try:
                b = pool.alloc()                        # may itself save an old block to RAM
            except PoolFull:
                return False
            held.append(b)
            plan.append((b, slot))
            return True
        parent, i, room = b"", 0, True
        while room and i + BLOCK_SIZE <= len(tokens):
            d = block_digest(parent, tokens[i:i + BLOCK_SIZE])
            if d in pool.full:
                held.append(pool.share(pool.full[d]))
            elif d in h.full:
                room = fetch(h.full[d])
                if not room:
                    break
            else:
                break
            parent, i = d, i + BLOCK_SIZE
        if room:                                        # the block after the last match with the longest common start
            rest = tuple(tokens[i:i + BLOCK_SIZE])

            def common(p, blocks):
                best, best_n = None, 0
                for c in blocks:
                    have, n = p.meta[c][1], 0
                    while n < min(len(have), len(rest)) and have[n] == rest[n]:
                        n += 1
                    if n > best_n:
                        best, best_n = c, n
                return best, best_n
            slot, n = common(h, h.children.get(parent, ()))
            if n > common(pool, pool.children.get(parent, ()))[1]:
                fetch(slot)
        self._copy(plan, to_gpu=True)
        for b, slot in plan:
            pool.register(b, *h.meta[slot][:2])
        for b in reversed(held):
            pool.release(b)
        for s in reversed(used):                        # last used: the newest again
            h.release(s)
        self.restored += len(plan)
        return len(plan)

    # ------------------------------------------------------------------ the copies
    @torch.inference_mode()
    def _copy(self, pairs: list[tuple[int, int]], to_gpu: bool) -> None:
        """(GPU block, RAM slot) pairs, in order; runs of neighbours go as one copy each for keys and values."""
        i = 0
        while i < len(pairs):
            b, s = pairs[i]
            n = 1
            while i + n < len(pairs) and pairs[i + n] == (b + n, s + n):
                n += 1
            for dev, ram in ((self.pool.k, self.host.k), (self.pool.v, self.host.v)):
                if to_gpu:
                    dev[b:b + n].copy_(ram[s:s + n], non_blocking=True)
                else:
                    ram[s:s + n].copy_(dev[b:b + n], non_blocking=True)
            i += n
