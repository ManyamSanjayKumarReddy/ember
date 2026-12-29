"""A model that can leave the GPU and come back at the same addresses (BUILD_LOG Step 91).

Three arenas (ember/gpu/memory.py) hold everything big a model has on the device:
- base: every plain weight and the packed 4-bit matrices, in the order the layers use them;
- derived: the other layouts of the 4-bit matrices (tinygemm's, our CUDA kernel's), rebuilt from `base`. Since Step 100 only
  where our CUDA kernel is missing: else `base` holds its layout and there is no other;
- kv: the KV block pool.
A drafter (Step 110) lives in the same arenas, with a KV arena of its own: it sleeps and wakes with its model.
Weights never change, so their copy in pinned RAM is made once, when the model is loaded. Sleeping then copies nothing:
it unmaps. Waking maps, copies `base` layer by layer on a second stream, and rebuilds the derived layouts of each layer
once it has arrived. Recorded CUDA graphs, compiled kernels and small buffers stay on the GPU (the warm process, M2).

Deep sleep (Step 95): the pinned copy goes to a file too, and a wake reads the file through a few small pinned buffers.
On a CPU there is no second copy: the first sleep writes the weights to a file and maps it at their own addresses, so
sleeping only drops pages and waking reads them again.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..gpu.memory import Arena, pinned
from .host_memory import ram, trim


STAGE = 16 * 2**20              # deep wake: bytes per pinned buffer, and how many there are
STAGES = 6
START_RESERVE = 2**30           # RAM that must stay free after a model's copy was pinned while loading
_stages: list[torch.Tensor] = []        # shared by all models, since one wakes at a time


def _total(ts) -> int:
    from ..gpu.memory import ALIGN
    return sum(t.nbytes + ALIGN for t in ts)


def _is_q4(w) -> bool:
    """A Q4Weight? Asked without importing gpu_q4: that needs Triton, and a machine without a GPU has none (Step 117)."""
    q4 = sys.modules.get("ember.gpu.q4")
    return q4 is not None and isinstance(w, q4.Q4Weight)


def _parts(w) -> list:
    """The arrays a weight consists of."""
    from ..quant.linear import GGUFEmbedding, GGUFLinear, Int8Embedding, Int8Linear
    if isinstance(w, torch.Tensor):
        return [w]
    if _is_q4(w):
        return list(w._marlin) if w.single else [w.q, w.scale, w.min]
    if isinstance(w, (Int8Linear, Int8Embedding)):
        return [w.q, w.scale]
    if isinstance(w, GGUFLinear):
        return [raw for raw, _ in w.parts]
    if isinstance(w, GGUFEmbedding):
        return [w.raw]
    raise ValueError(f"{type(w).__name__} weights cannot sleep yet")


def _put_parts(w, new: list) -> None:
    if _is_q4(w) and w.single:
        w._marlin = tuple(new)
        return
    from ..quant.linear import GGUFEmbedding, GGUFLinear, Int8Linear
    if isinstance(w, GGUFLinear):
        w.parts = [(raw, tid) for raw, (_, tid) in zip(new, w.parts)]
    elif isinstance(w, GGUFEmbedding):
        w.raw = new[0]
    else:
        w.q, w.scale, *rest = new
        if rest:
            w.min = rest[0]
        if isinstance(w, Int8Linear):
            w._w8a8 = None                      # held the old addresses


class Sleeper:
    def __init__(self, model, drafter=None):
        """Moves the model's weights into arenas, and those of the drafter's model. Call before anything recorded their
        addresses, and before the KV pools exist."""
        models = [model] if drafter is None else [model, drafter]
        if any(getattr(m, "_kv_pool", None) is not None or getattr(m, "_graphs", None) is not None for m in models):
            raise RuntimeError("make a model sleepable before its first step")
        self.model, self.device = model, model.device
        self.cuda = self.device.type == "cuda"
        self.asleep = False
        self._wake: tuple | None = None                 # the last wake: (host seconds, start event, end event)
        # one matrix, two uses: stays one
        tied = [m for m in models if m.lm_head is m.embed]
        borrowed = drafter is not None and drafter.embed is model.embed
        owners = []
        for m in models:
            if not (borrowed and m is drafter):
                owners.append((m, ["embed"]))
            for L in m.layers:
                owners.append((L, [n for n in vars(L) if n not in ("moe", "window", "delta", "at")]))
                if L.delta is not None:
                    owners.append((L.delta, list(vars(L.delta))))
                if L.moe is not None:
                    owners.append((L.moe, list(L.moe.ARRAYS)))
                    owners += [(e, list(vars(e))) for e in getattr(L.moe, "experts", ())]
            owners.append((m, (["final_norm"] if m in tied else ["final_norm", "lm_head"]) + list(m.extra_weights)))
            if m.tap is not None:
                owners.append((m.tap, ["norm", "fc"]))
        weights = [getattr(o, name) for o, names in owners for name in names if getattr(o, name) is not None]
        size = sum(_total(_parts(w)) for w in weights)
        del weights
        for m in models:
            m._rust_args = m._rust_layers_obj = None            # hold addresses too
        if self.cuda:                                   # Step 129: what loading freed (a 7B's separate q, k, v, gate, up: 7 GB) is still
            torch.cuda.empty_cache()                    # PyTorch's, and the arena takes its memory from the GPU itself
        self.base = Arena(size, self.device)
        self._placed: dict = {}
        self.derived: Arena | None = None
        self.kvs: list[Arena] = []                      # the model's, the drafter's
        self.units: list[tuple[int, int, list]] = []    # (first byte, end, 4-bit matrices), in layer order
        for o, names in owners:
            start, q4s = self.base.used, []
            for name in names:
                w = getattr(o, name)
                if w is not None and not isinstance(w, torch.Tensor):
                    _put_parts(w, [self._place(t) for t in _parts(w)])
                    if _is_q4(w) and not w.single:
                        w.keep = self._keep
                        q4s.append(w)
                elif w is not None:
                    setattr(o, name, self.base.place(w))
                    if name == "embed" and o in tied:
                        o.lm_head = o.embed
                    if name == "embed" and borrowed:
                        drafter.embed = o.embed
            self.units.append((start, self.base.used, q4s))
            del w
            if self.cuda:
                torch.cuda.empty_cache()                # the layer's old memory, before the next one is mapped
        self._placed.clear()
        self.host: torch.Tensor | None = None           # the pinned copy (a GPU model that is not in deep sleep)
        self.image = None                               # the file (host_memory.Image), once one was needed
        self.deep = False
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch._C._host_emptyCache()                 # the pinned buffers loading went through
            if ram()[0] >= self.base.used + START_RESERVE:
                self.pin()
            else:                                       # Step 97: rather a slow wake than a machine without RAM
                print(f"Little RAM left ({ram()[0] / 2**30:.1f} GB): this model will sleep in a file", file=sys.stderr)
                self.image = self._write_image(self.base.bytes)
                self.image.leave_ram()
        self.copy_stream = torch.cuda.Stream(self.device) if self.cuda else None
        trim()                                          # what loading left behind

    # ------------------------------------------------------------------ used while the model is built
    def _place(self, t):
        """A copy in `base` of a tensor or numpy array. An array used twice (a GGUF file's embedding and output layer)
        stays one."""
        if isinstance(t, torch.Tensor):
            return self.base.place(t)
        key = (t.ctypes.data, t.shape, t.strides)
        if key not in self._placed:
            new = self.base.empty(t.shape, torch.uint8).numpy()
            np.copyto(new, t)
            self._placed[key] = (new, t)                # t too: its address may not be reused meanwhile
        return self._placed[key][0]

    def pin(self) -> None:
        """Make the copy in pinned RAM, from the weights on the GPU."""
        n = self.base.used
        host = pinned(n)
        host.copy_(self.base.bytes[:n])
        self.host = host

    def _keep(self, tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """A derived layout, moved into its arena (Q4Weight calls this for each layout it builds)."""
        if self.derived is None:
            self.derived = Arena(4 * self.base.capacity + 2**30, self.device)       # addresses only
        return tuple(self.derived.place(t) for t in tensors)

    def kv_arena(self, nbytes: int) -> Arena:
        from ..gpu.memory import ALIGN
        self.kvs.append(Arena(nbytes + 3 * ALIGN, self.device))
        return self.kvs[-1]

    @property
    def arenas(self) -> list[Arena]:
        return [a for a in (self.base, self.derived, *self.kvs) if a is not None]

    def device_bytes(self) -> int:
        """What sleeping frees (or, asleep, what waking needs)."""
        return sum(n for a in self.arenas for _, n, _ in a._pieces)

    # ------------------------------------------------------------------ sleep and wake
    def sleep(self, keep_memory: bool = False) -> float:
        """Free the arenas (keep_memory: for the model that wakes next, Step 94). The KV cache's contents are lost.
        Returns the seconds it took."""
        if self.asleep:
            return 0.0
        t0 = time.perf_counter()
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elif self.image is None:                        # OSError: no room on the disk; still awake, nothing changed
            image = self._write_image(self.base.bytes)
            self.base.back_with(image)
            self.image = image
        self.asleep, self.deep = True, self.cuda and self.host is None
        for a in self.arenas:
            a.unmap(keep_memory)
        if self.cuda:
            torch.cuda.empty_cache()
        return time.perf_counter() - t0

    def _write_image(self, src: torch.Tensor):
        from .host_memory import Image
        image = Image(self.base.used)
        for a in range(0, self.base.used, 2**26):       # in parts: from a GPU each goes through RAM
            image.write(a, src[a:min(a + 2**26, self.base.used)].cpu())
        return image

    def deepen(self) -> None:
        """From asleep to deep sleep: the weights leave RAM too. OSError: no room on the disk; nothing changed."""
        assert self.asleep
        if self.deep:
            return
        if self.image is None:
            self.image = self._write_image(self.host)
        self.host = None
        self.image.leave_ram()
        self.deep = True
        trim()

    def _pieces(self):
        """(source in pinned RAM, first byte, end, 4-bit matrices complete after it), in order; the source may be
        overwritten once its copy is done (`done`)."""
        if self.host is not None:
            for start, end, q4s in self.units:
                yield self.host[start:end], start, end, q4s, None
            return
        while len(_stages) < STAGES:
            _stages.append(torch.empty(STAGE, dtype=torch.uint8, pin_memory=True))
        todo = deque()
        for start, end, q4s in self.units:
            for a in range(start, end, STAGE):
                b = min(end, a + STAGE)
                todo.append((a, b, q4s if b == end else []))
        ring, busy, reads = list(_stages), deque(), deque()     # free buffers; (event, buffer); (read, buffer, piece)
        with ThreadPoolExecutor(STAGES) as pool:
            while todo or reads:
                while todo and ring:
                    buf, piece = ring.pop(), todo.popleft()
                    part = buf[:piece[1] - piece[0]]
                    reads.append((pool.submit(self.image.read, piece[0], part), buf, piece))
                if not reads:                                   # every buffer is being copied
                    ev, buf = busy.popleft()
                    ev.synchronize()
                    ring.append(buf)
                    continue
                read, buf, (a, b, q4s) = reads.popleft()
                read.result()
                yield buf[:b - a], a, b, q4s, lambda ev, buf=buf: busy.append((ev, buf))
                while busy and busy[0][0].query():
                    ring.append(busy.popleft()[1])
            for ev, _ in busy:                                  # the next wake may start with any buffer
                ev.synchronize()

    @torch.inference_mode()         # the derived layouts were built in it, and may only be written in it
    def wake(self) -> float:
        """Bring the weights back. Returns once all the work is queued (steps launched next wait for it on the GPU);
        the seconds it took. GPUMemoryFull: still asleep, nothing changed."""
        if not self.asleep:
            return 0.0
        t0 = time.perf_counter()
        if self.cuda:
            torch.cuda.empty_cache()                    # unused memory PyTorch holds could be in the way
        done = []
        try:
            for a in self.arenas:
                a.map()
                done.append(a)
        except Exception:
            for a in done:
                a.unmap()
            raise
        mapped, mark = time.perf_counter() - t0, None
        if self.cuda:
            mark = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            mark[0].record()
            try:
                for src, start, end, q4s, done in self._pieces():
                    with torch.cuda.stream(self.copy_stream):
                        self.base.bytes[start:end].copy_(src, non_blocking=True)
                        ev = self.copy_stream.record_event()
                    if done is not None:
                        done(ev)
                    torch.cuda.current_stream(self.device).wait_event(ev)
                    for w in q4s:
                        w.rebuild()
            except Exception:                           # the file could not be read
                torch.cuda.synchronize(self.device)
                for a in self.arenas:
                    a.unmap()
                raise
        else:
            for _, _, q4s in self.units:                # the weights come with the file's pages
                for w in q4s:
                    w.rebuild()
        self.asleep = self.deep = False
        if self.cuda:
            mark[1].record()
        self._wake = (mapped if self.cuda else time.perf_counter() - t0, mark)
        return time.perf_counter() - t0

    def wake_seconds(self, wait: bool = False) -> float | None:
        """Step 93: how long the last wake took until the weights were on the device, on the GPU's own clock. None: it
        is not done yet, unless `wait`."""
        if self._wake is None:
            return None
        host, mark = self._wake
        if mark is None:
            return host
        if wait:
            mark[1].synchronize()
        elif not mark[1].query():
            return None
        return host + mark[0].elapsed_time(mark[1]) / 1e3
