"""Several models on one GPU: who is on it, and who takes the next step (BUILD_LOG Step 94; VISION F15-F17, M7).

All of this runs on the one worker thread that owns the engines (server.Scheduler).
- A request for a model that is not on the GPU makes room: idle models leave, least recently used first; if that is not
  enough, busy ones whose turn is over are paused (their requests wait, KV cache in RAM) and get their turn again later.
- When RAM gets short (Step 95), sleeping models go into deep sleep, the longest unused first. On a CPU, where the
  device is RAM, idle models that are awake then sleep.
- Of the busy models on the GPU, the one that has used the least time steps next.
"""
from __future__ import annotations

import time

import torch

from ..gpu.memory import GPUMemoryFull, release_spare, spare_bytes
from .host_memory import ram
from .lifecycle import ModelHost

CHECK_S = 5.0           # how often to look at the RAM
QUIET_S = 10.0          # idle for this long: time to pin RAM again after a deep sleep
EXPECT_S = 5.0          # how long an announced request (server.Scheduler.expect) may take to arrive


class ModelPool:
    def __init__(self, hosts: list[ModelHost], limit_bytes: int | None = None, turn: float = 2.0,
                 ram_reserve: int | None = None):
        """limit_bytes: what the weights and KV pools of the awake models may take together (None: what the GPU has).
        turn: seconds a busy model may stay when another one waits for its place.
        ram_reserve: bytes of RAM to keep available for everything else (None: a tenth of it)."""
        self.hosts = {h.name: h for h in hosts}
        if len(self.hosts) != len(hosts):
            raise ValueError("two models have the same name; give one another: --model DIR,name=NAME")
        self.limit, self.turn = limit_bytes, turn
        self.reserve = ram()[1] // 10 if ram_reserve is None else ram_reserve
        self.cuda = any(h.cuda for h in hosts)
        self.next_check = time.perf_counter() + CHECK_S

    # ------------------------------------------------------------------ room
    def _free(self) -> int:
        """Bytes a model could take now."""
        free = []
        if self.limit is not None:
            free.append(self.limit - sum(h.device_bytes() for h in self.hosts.values()))
        if self.cuda:
            unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()       # a wake returns these first
            free.append(torch.cuda.mem_get_info()[0] + spare_bytes() + unused)
        else:
            free.append(ram()[0] - self.reserve)
        return min(free)

    def activate(self, host: ModelHost, evict: bool = True) -> bool:
        """Get this model onto the GPU. False: not yet (a busy model still has its turn). GPUMemoryFull: it can't be
        done."""
        if host.state == "active":
            return True
        need, now = host.bytes_needed(), time.perf_counter()
        others = [h for h in self.hosts.values() if h is not host and h.state == "active" and h.can_sleep]
        idle = sorted((h for h in others if not h.busy()), key=lambda h: h.last_used)
        busy = sorted((h for h in others if h.busy()), key=lambda h: h.active_since)
        over = [h for h in busy if now - h.active_since >= self.turn]
        if not self.cuda and self.limit is None:        # RAM is a guess and can be swapped: idle models leave, no turns
            busy = over = []
        leave, free = [], self._free()
        for h in idle + over:
            if free >= need:
                break
            leave.append(h)
            free += h.device_bytes()
        if free < need and (self.cuda or self.limit is not None):
            if free + sum(h.device_bytes() for h in busy if h not in over) >= need:
                return False                            # there will be room when their turns are over
            raise GPUMemoryFull(f"{host.name} needs {need / 2**20:.0f} MB on the GPU; at most {free / 2**20:.0f} MB "
                                f"can be made free")
        if leave and not evict:
            return False
        try:
            for h in leave:
                h.sleep("room", pause=True, keep_memory=True)
            while True:
                try:
                    host.ensure_active()
                    return True
                except GPUMemoryFull:                   # less was free than counted: one more leaves
                    more = [h for h in idle + over if h.state == "active"]
                    if not more:
                        raise
                    more[0].sleep("room", pause=True, keep_memory=True)
        finally:
            release_spare()

    # ------------------------------------------------------------------ RAM (Step 95)
    def _by_age(self, state: str) -> list[ModelHost]:
        return sorted((h for h in self.hosts.values() if h.state == state and h.can_sleep and not h.busy()),
                      key=lambda h: h.last_used)

    def check_in(self) -> float | None:
        """Seconds until `check_ram` is due; None: there is nothing it could do."""
        if not any(not h.deep for h in self._by_age("asleep")) and not self._by_age("active"):
            return None
        return max(0.0, self.next_check - time.perf_counter())

    def check_ram(self) -> None:
        """One model at a time leaves the RAM while too little is available."""
        now = time.perf_counter()
        if now < self.next_check:
            return
        self.next_check = now + CHECK_S
        if any(h.deepening() for h in self.hosts.values()):
            return
        free = ram()[0]
        if free < self.reserve:
            for h in self._by_age("asleep"):
                if not h.deep and now >= h.deep_retry:
                    return h.start_deepening()
            if not self.cuda:
                for h in self._by_age("active"):
                    if now >= h.deep_retry:
                        h.deep_retry = now + 60         # only matters if this fails
                        return h.sleep("ram")
        elif self.cuda and self.next_to_step() is None:
            for h in self._by_age("active"):            # after a deep sleep: prepare the next, ordinary one
                e = h.engine
                if e.model.sleeper.host is None and now - h.idle_since > QUIET_S:
                    store = e.prefix_cache.store
                    size = e.model.sleeper.base.used + (store.host.n_blocks * store.host.block_bytes() if store else 0)
                    if free - size > 2 * self.reserve:
                        return e.to_ram()

    # ------------------------------------------------------------------ turns
    def waiting(self) -> list[ModelHost]:
        """Models not on the GPU that have something to do, the longest waiting first."""
        now, out = time.perf_counter(), []
        for h in self.hosts.values():
            if h.expected is not None and now - h.expected > EXPECT_S:
                h.expected = None
            if h.state != "active" and h.waiting_since() is not None:
                out.append(h)
        return sorted(out, key=ModelHost.waiting_since)

    def next_to_step(self) -> ModelHost | None:
        busy = [h for h in self.hosts.values() if h.state == "active" and h.engine.has_work()]
        if not busy:
            return None
        # The one with the lowest level goes next. What a model used, or left unused, before it joined does not count:
        # it joins at the lowest level of those already busy.
        def level(h):
            return h.gpu_time + h.head_start

        join = min((level(h) for h in busy if h.stepping), default=0.0)
        for h in busy:
            if not h.stepping:
                h.head_start = join - h.gpu_time
        for h in self.hosts.values():
            h.stepping = h in busy
        return min(busy, key=level)
