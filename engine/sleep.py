"""A model that can leave the GPU and come back at the same addresses (BUILD_LOG Step 91).

Three arenas (engine/gpu_memory.py) hold everything big a model has on the device:
- base: every plain weight and the packed 4-bit matrices, in the order the layers use them;
- derived: the other layouts of the 4-bit matrices (tinygemm's, our CUDA kernel's), rebuilt from `base`;
- kv: the KV block pool.
Weights never change, so their copy in pinned RAM is made once, when the model is loaded. Sleeping then copies nothing:
it unmaps. Waking maps, copies `base` layer by layer on a second stream, and rebuilds the derived layouts of each layer
once it has arrived. Recorded CUDA graphs, compiled kernels and small buffers stay on the GPU (the warm process, M2).
"""
from __future__ import annotations

import time

import torch

from .gpu_memory import Arena


def _total(ts) -> int:
    from .gpu_memory import ALIGN
    return sum(t.nbytes + ALIGN for t in ts)


class Sleeper:
    def __init__(self, model):
        """Moves the model's weights into arenas. Call before anything recorded their addresses, and before the KV
        pool exists."""
        from .gpu_q4 import Q4Weight
        if getattr(model, "_kv_pool", None) is not None or getattr(model, "_graphs", None) is not None:
            raise RuntimeError("make a model sleepable before its first step")
        self.model, self.device = model, model.device
        self.cuda = self.device.type == "cuda"
        self.asleep = False
        self._wake: tuple | None = None                 # the last wake: (host seconds, start event, end event)
        tied = model.lm_head is model.embed             # one matrix, two uses: stays one
        owners = [(model, ["embed"])] + [(L, list(vars(L))) for L in model.layers] + \
            [(model, ["final_norm"] if tied else ["final_norm", "lm_head"])]
        weights = [getattr(o, name) for o, names in owners for name in names if getattr(o, name) is not None]
        for w in weights:
            if not isinstance(w, (torch.Tensor, Q4Weight)):
                raise ValueError(f"{type(w).__name__} weights cannot sleep yet (float and our 4-bit ones can)")
        size = sum(_total((w.q, w.scale, w.min) if isinstance(w, Q4Weight) else (w,)) for w in weights)
        del weights, w
        self.base = Arena(size, self.device)
        self.derived: Arena | None = None
        self.kv: Arena | None = None
        self.units: list[tuple[int, int, list]] = []    # (first byte, end, 4-bit matrices), in layer order
        for o, names in owners:
            start, q4s = self.base.used, []
            for name in names:
                w = getattr(o, name)
                if isinstance(w, Q4Weight):
                    w.q, w.scale, w.min = (self.base.place(t) for t in (w.q, w.scale, w.min))
                    w.keep = self._keep
                    q4s.append(w)
                elif w is not None:
                    setattr(o, name, self.base.place(w))
                    if tied and name == "embed":
                        model.lm_head = model.embed
            self.units.append((start, self.base.used, q4s))
            del w
            if self.cuda:
                torch.cuda.empty_cache()                # the layer's old memory, before the next one is mapped
        n = self.base.used
        self.host = torch.empty(n, dtype=torch.uint8, pin_memory=self.cuda)
        self.host.copy_(self.base.bytes[:n])
        self.copy_stream = torch.cuda.Stream(self.device) if self.cuda else None

    # ------------------------------------------------------------------ used while the model is built
    def _keep(self, tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """A derived layout, moved into its arena (Q4Weight calls this for each layout it builds)."""
        if self.derived is None:
            self.derived = Arena(4 * self.base.capacity + 2**30, self.device)       # addresses only
        return tuple(self.derived.place(t) for t in tensors)

    def kv_arena(self, nbytes: int) -> Arena:
        from .gpu_memory import ALIGN
        self.kv = Arena(nbytes + 2 * ALIGN, self.device)
        return self.kv

    @property
    def arenas(self) -> list[Arena]:
        return [a for a in (self.base, self.derived, self.kv) if a is not None]

    def device_bytes(self) -> int:
        """What sleeping frees (or, asleep, what waking needs)."""
        return sum(n for a in self.arenas for _, n, _ in a._pieces)

    # ------------------------------------------------------------------ sleep and wake
    def sleep(self, keep_memory: bool = False) -> float:
        """Free the arenas (keep_memory: for the model that wakes next, Step 94). The KV cache's contents are lost. Returns the seconds it took."""
        if self.asleep:
            return 0.0
        t0 = time.perf_counter()
        if self.cuda:
            torch.cuda.synchronize(self.device)
        self.asleep = True
        for a in self.arenas:
            a.unmap(keep_memory)
        if self.cuda:
            torch.cuda.empty_cache()
        return time.perf_counter() - t0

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
        for start, end, q4s in self.units:
            dst, src = self.base.bytes[start:end], self.host[start:end]
            if self.cuda:
                with torch.cuda.stream(self.copy_stream):
                    dst.copy_(src, non_blocking=True)
                    ev = self.copy_stream.record_event()
                torch.cuda.current_stream(self.device).wait_event(ev)
            else:
                dst.copy_(src)
            for w in q4s:
                w.rebuild()
        self.asleep = False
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
