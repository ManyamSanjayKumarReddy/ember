"""KV blocks in RAM: where cached conversations go when they leave the GPU (BUILD_LOG Step 92; VISION F11, F11b).

The GPU's block pool (model.BlockPool) finds cached blocks by fingerprint. `KVStore` is a second pool with the same
bookkeeping whose blocks lie in pinned RAM:
- `save`: blocks about to be forgotten on the GPU (the model goes to sleep, or the pool needs room) are copied here;
- `restore`: the blocks of one prompt that are only here are copied back and registered in the GPU pool again.
Saves run on their own GPU stream, beside the steps (Step 93b): they start when the steps launched so far are done, and
the GPU pool reuses a block only when its copy is. Restores run in order with the steps that read them.

Deep sleep (Step 95): `to_file` moves the blocks into a file that is mapped in their place. Everything else works as
before, more slowly; `to_ram` takes them back.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from .blocks import BLOCK_SIZE, BlockPool, PoolFull, block_digest


PACK = 64       # blocks packed for one copy to RAM (28 MB on the 1.5B, for as long as the copy is being queued)


class _Pinned:
    """Where BlockPool takes its memory from here: RAM the GPU can copy from and to at full speed."""

    def __init__(self, pin: bool):
        self.pin = pin

    def empty(self, shape, dtype) -> torch.Tensor:
        if not self.pin:
            return torch.empty(shape, dtype=dtype)
        from ..gpu.memory import pinned
        n = torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()
        return pinned(n).view(dtype).view(shape)


class KVStore:
    def __init__(self, pool: BlockPool, max_bytes: int):
        """All of max_bytes is pinned now: pinning later, a piece at a time, slowed the steps around it by 25%, from
        a thread too (Step 92)."""
        self.pool = pool
        _, layers, _, heads, dim = pool.k.shape
        self.host = BlockPool(SimpleNamespace(n_kv_layers=layers, n_kv_heads=heads, head_dim=dim),
                              max(1, max_bytes // pool.block_bytes()), pool.k.dtype,
                              arena=_Pinned(pool.k.device.type == "cuda"),
                              h_width=0 if pool.h is None else pool.h.shape[-1])
        self.names = ("k", "v") if pool.h is None else ("k", "v", "h")      # h: a drafter's hidden states (Step 110)
        self.image = None                               # the file behind the blocks, in deep sleep and after it
        self._set_sides()
        self.stream = torch.cuda.Stream(pool.k.device) if pool.k.device.type == "cuda" else None
        self.last_save = None                           # the event after the newest save
        self.saved = self.restored = 0                  # blocks copied, for metrics and tests

    def _set_sides(self) -> None:
        # (GPU, RAM) for keys and values, as 8-byte numbers: packing moves whole words
        self.sides = [(getattr(self.pool, x).view(torch.int64), getattr(self.host, x).view(torch.int64)) for x in self.names]

    # ------------------------------------------------------------------ RAM <-> file (Step 95)
    def ram_bytes(self) -> int:
        """RAM it holds: all that was pinned, or on a CPU what has been used."""
        if self.image is not None:
            return 0
        return self.nbytes() if self.stream is None else self.host.n_blocks * self.host.block_bytes()

    def _bases(self) -> list[int]:
        """Where each array starts in the file."""
        out = [0]
        for x in self.names:
            out.append(out[-1] + getattr(self.host, x).nbytes)
        return out

    def _move(self, arrays: list[torch.Tensor]) -> None:
        for x, t in zip(self.names, arrays):
            setattr(self.host, x, t)
        self._set_sides()

    def _slots(self):
        """(first, count) of the stretches of used slots."""
        used = sorted(self.host.meta)
        return ((s, n) for s, _, n in _runs(used, used))

    def to_file(self) -> None:
        """While the model sleeps. OSError: no room on the disk; nothing changed."""
        from ..hosting.host_memory import Image
        h = self.host
        if self.image is None:
            bases = self._bases()
            image = Image(bases[-1], will_write=self.nbytes())
            for (_, ram), base in zip(self.sides, bases):
                for s, n in self._slots():
                    image.write(base + s * ram[0].nbytes, ram[s:s + n])
            whole = image.mapped()
            self._move([whole[a:b].view(h.k.dtype).view(getattr(h, x).shape) for x, a, b in zip(self.names, bases, bases[1:])])
            self.image = image
        self.image.leave_ram()

    @torch.inference_mode()
    def to_ram(self) -> None:
        h = self.host
        if self.image is None:
            return
        if self.stream is not None:
            torch.cuda.synchronize(self.pool.k.device)
        arena = _Pinned(self.stream is not None)
        old = [getattr(h, x) for x in self.names]
        new = [arena.empty(t.shape, t.dtype) for t in old]
        for s, n in self._slots():
            for a, b in zip(new, old):
                a[s:s + n] = b[s:s + n]
        self._move(new)
        self.image = None

    def _disk_room(self, slots: list[int]) -> bool:
        """With a file behind the blocks: is there disk space for these?"""
        try:
            for s, _, n in _runs(slots, slots):
                for (_, ram), base in zip(self.sides, self._bases()):
                    self.image.reserve(base + s * ram[0].nbytes, n * ram[0].nbytes)
            return True
        except OSError:
            return False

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

    def save(self, blocks: list[int]):
        """Copy these registered blocks of the GPU pool to RAM (oldest first; if they don't all fit, the newest).
        Returns the CUDA event after the copies: until then nothing may write to the blocks (None: already done)."""
        h, meta = self.host, self.pool.meta
        new = [b for b in blocks[-h.n_blocks:] if not self._known(*meta[b])]
        slots = []
        if len(h.free) < len(new):                      # some room ahead, and slots in order: longer runs
            h._evict(len(new) - len(h.free) + h.n_blocks // 16)
            h.free.sort(reverse=True)
        try:
            while len(slots) < len(new):
                slots.append(h.alloc())
        except PoolFull:                                # the other slots are being restored right now: let these go
            new = new[:len(slots)]
        if self.image is not None and not self._disk_room(sorted(slots)):
            for s in slots:
                h.release(s)
            return None                                 # as without a store: these are forgotten
        if not new:
            return None
        slot_of = dict(zip(sorted(new), sorted(slots)))         # neighbours stay neighbours: fewer, larger copies
        for b in new:
            h.register(slot_of[b], *meta[b])
            h.release(slot_of[b])
        self.saved += len(new)
        if self.stream is None:
            self._copy_out(list(slot_of), list(slot_of.values()))
            return None
        self.stream.wait_stream(torch.cuda.current_stream(self.pool.k.device))
        with torch.cuda.stream(self.stream):
            self._copy_out(list(slot_of), list(slot_of.values()))
            self.last_save = self.stream.record_event()
        return self.last_save

    def steps_wait(self) -> None:
        """The GPU's next steps and copies start after the saves so far."""
        if self.last_save is not None:
            torch.cuda.current_stream(self.pool.k.device).wait_event(self.last_save)
            self.last_save = None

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
        # The block after the last match with the longest common start. Not without any match: thousands of unrelated
        # conversations start there, and a word in common is not worth a copy (Step 93b).
        if room and i:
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
        if plan:
            self.steps_wait()                           # a save into these slots may still be running
            self._copy_in(*zip(*plan))
        for b, slot in plan:
            pool.register(b, *h.meta[slot])
        for b in reversed(held):
            pool.release(b)
        for s in reversed(used):                        # last used: the newest again
            h.release(s)
        self.restored += len(plan)
        return len(plan)

    # ------------------------------------------------------------------ the copies
    @torch.inference_mode()
    def _copy_out(self, blocks: list[int], slots: list[int]) -> None:
        """GPU -> RAM. The blocks of a batch lie scattered in the pool, and one copy command each cost more time than
        the copying (Step 93b): so the GPU packs up to PACK of them, and each run of neighbouring slots is one copy."""
        for i in range(0, len(blocks), PACK):
            idx = torch.tensor(blocks[i:i + PACK]).to(self.pool.k.device, non_blocking=True)
            for dev, ram in self.sides:
                packed = dev.index_select(0, idx)
                for a, s, n in _runs(range(len(idx)), slots[i:i + PACK]):
                    ram[s:s + n].copy_(packed[a:a + n], non_blocking=True)

    @torch.inference_mode()
    def _copy_in(self, blocks: list[int], slots: list[int]) -> None:
        """RAM -> GPU."""
        for b, s, n in _runs(blocks, slots):
            for dev, ram in self.sides:
                dev[b:b + n].copy_(ram[s:s + n], non_blocking=True)


def _runs(a, b):
    """(a[i], b[i], n) for each stretch of n pairs in which both go up by one."""
    i = 0
    while i < len(a):
        n = 1
        while i + n < len(a) and a[i + n] == a[i] + n and b[i + n] == b[i] + n:
            n += 1
        yield a[i], b[i], n
        i += n
