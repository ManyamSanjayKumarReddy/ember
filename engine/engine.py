"""The engine: loads a model and runs requests with continuous batching.

Each request's prompt is prefilled, then it decodes one token per step:

    prompt ids ──► PREFILL (many tokens per forward pass, fills KV cache)
                       │
                       ▼
               ┌─► logits ─► sampler ─► new token ─► stop? ─► done
               │                              │
               └──── DECODE (1 token per forward pass) ◄┘

Prefill is compute-bound (big matrix x matrix multiplies, fast per token).
Decode is memory-bound (every token re-reads all weights from RAM), which is
why "tokens per second" during decode is roughly RAM bandwidth / model size.

Continuous batching (Stage 5): `step()` advances *all* running requests with a
single forward pass, so the weights are read once per step for everyone.
Requests join and leave between steps. Per-request state is in batch.py.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterator

import torch

from .batch import Chunk, GenerationStats, Sequence  # noqa: F401  (re-exported)
from .batch_sampler import SeenTokens, _dev, sample
from .host_memory import free_ram_mb
from .model import BLOCK_SIZE, Transformer
from .prefix_cache import PrefixCache
from .sampler import Sampler, SamplingParams
from .speculative import Acceptance, StepCosts, choose_k, ngram_propose, verify
from .tokenizer import Tokenizer



def detect_threads() -> int:
    """fast_cores(), but no more than the CPUs this process may use (cpus_allowed, Step 74)."""
    return max(1, min(fast_cores(), cpus_allowed()))


def fast_cores() -> int:
    """One thread per *performance* core.

    Measured in BUILD_LOG Steps 10 and 16: work is split evenly between threads,
    so every layer waits for the slowest one. On hybrid Intel CPUs (P-cores +
    E-cores) adding slow E-cores or hyper-threads makes decode *slower*.
    We count physical cores running at the highest max frequency.
    """
    import os
    from pathlib import Path
    cores: dict[tuple, int] = {}
    for cpu in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        try:
            freq = int((cpu / "cpufreq/cpuinfo_max_freq").read_text())
            pkg = (cpu / "topology/physical_package_id").read_text().strip()
            core = (cpu / "topology/core_id").read_text().strip()
        except (OSError, ValueError):
            continue
        cores[(pkg, core)] = freq
    if not cores:                       # not Linux, or no cpufreq info
        n = max(1, (os.cpu_count() or 2) // 2)
    else:
        top = max(cores.values())
        n = sum(1 for f in cores.values() if f >= top * 0.95)
    return max(1, n)


def cpus_allowed(root: str = "/sys/fs/cgroup") -> int:
    """How many CPUs this process may really use (Step 74).

    The /sys/devices/system/cpu count above is the *machine's*. In a container
    the process may be pinned to fewer CPUs (affinity) or given a time quota:
    cgroup v2 `cpu.max` holds "quota period", e.g. "400000 100000" = 4 CPUs.
    More threads than that take turns on the CPUs they share, and every layer
    waits for the slowest thread (oversubscription).
    """
    import math
    import os
    from pathlib import Path
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path(root, "cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        try:                            # cgroup v1
            quota = int(Path(root, "cpu/cpu.cfs_quota_us").read_text())
            period = int(Path(root, "cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                n = min(n, max(1, math.ceil(quota / period)))
        except (OSError, ValueError):
            pass
    return max(1, n)


DEFAULT_THREADS = detect_threads()

# Step 75: EMBER_STEP_LOG=200 prints every step slower than 200 ms, with what it held, to stderr.
# EMBER_BATCH_SAMPLING=0: sample as before Step 71 (each sequence's logits row copied to the host and sampled alone),
# to measure what batched sampling on the device is worth on its own.
BATCH_SAMPLING = __import__("os").environ.get("EMBER_BATCH_SAMPLING", "1") != "0"
STEP_LOG_MS = float(__import__("os").environ.get("EMBER_STEP_LOG", "0") or 0)
# Step 80a: EMBER_TRACE=1 prints one "[trace]" line per step (times in s since the process started, then what the step
# held) and every garbage-collector pause over 2 ms, for gpu/diag128.py.
TRACE = __import__("os").environ.get("EMBER_TRACE") == "1"
# Step 80b: EMBER_ASYNC=0 turns off launching the next decode step before this one's tokens are handled.
ASYNC = __import__("os").environ.get("EMBER_ASYNC", "1") != "0"


def _install_gc_trace() -> None:
    import gc
    import sys
    start: dict = {}

    def cb(phase, info):
        if phase == "start":
            start["t"] = time.perf_counter()
        elif "t" in start:
            ms = (time.perf_counter() - start.pop("t")) * 1e3
            if ms > 2:
                print(f"[gc] {time.perf_counter():.4f} gen {info['generation']} {ms:.1f} ms "
                      f"collected {info['collected']}", file=sys.stderr, flush=True)
    gc.callbacks.append(cb)


if TRACE:
    _install_gc_trace()

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}



PREFIX_WAIT_MIN = int(os.environ.get("EMBER_PREFIX_WAIT", "256"))   # Step 80e; 0 turns the wait off
# Step 88: while any running user is decoding, a step takes at most this many prompt rows (0: the full prefill chunk).
# Smaller prompt steps keep the decoding users' tokens flowing while new users are admitted. Step 89: on by default
# (128 users: worst gap while admitting ~480 -> ~180 ms, for ~4% throughput).
MIXED_CHUNK = int(os.environ.get("EMBER_MIXED_CHUNK", "2048") or 0)


def _common_prefix(a: list[int], b: list[int]) -> int:
    """Length of the common prefix of two token lists (binary search on slice equality, which runs in C)."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _waits_for_prefix(prompt: list[int], filling: list) -> bool:
    """Step 80e: should this request wait for a running one that is still prefilling a prefix they share? Yes when
    they share at least PREFIX_WAIT_MIN tokens and at least one more block of it is still to be computed. The prefix
    cache is looked up at admission, so a request admitted together with others that share its prefix (the same
    files, the same long system prompt) computes it all again."""
    if PREFIX_WAIT_MIN <= 0:
        return False
    for r in filling:
        if r.computed + BLOCK_SIZE <= r.fill:
            common = _common_prefix(prompt, r.to_read())
            if common >= PREFIX_WAIT_MIN and common - r.computed >= BLOCK_SIZE:
                return True
    return False

class _Chain:
    """Step 80b: a step's sampled tokens, still on the device, and their copy to the host under way."""

    def __init__(self, seqs: list, tokens: torch.Tensor, events: tuple | None = None):
        self.seqs, self.tokens = seqs, tokens
        cuda = tokens.device.type == "cuda"
        self.host = torch.empty(tokens.shape, dtype=tokens.dtype, pin_memory=cuda)
        self.host.copy_(tokens, non_blocking=cuda)
        self.event = None
        self.events = events          # Step 86c: (before input copy, after replay) of this step, from DecodeGraphs
        if cuda:
            self.event = torch.cuda.Event(enable_timing=events is not None)
            self.event.record()

    def gpu_times(self, prev_end) -> str:
        """Step 86c, once host_tokens() returned: ' gpu <copy+replay> <sampling+copy out> <idle before>' in ms, the
        idle time measured from the previous traced step's end (its token copy) to this step's start."""
        if self.events is None:
            return ""
        e0, e1 = self.events
        idle = prev_end.elapsed_time(e0) if prev_end is not None else -1.0
        return f" gpu {e0.elapsed_time(e1):.3f} {e1.elapsed_time(self.event):.3f} {idle:.3f}"

    def host_tokens(self) -> list[int]:
        if self.event is not None:
            self.event.synchronize()
        return self.host.tolist()


class Engine:
    def __init__(self, model_dir: str | Path, dtype: str = "float32",
                 max_seq: int = 4096, threads: int | None = None,
                 prefill_chunk: int | None = None, quant: str = "auto",
                 prefix_cache_mb: int = 512, max_batch: int = 8,
                 draft: str | None = None, spec_k: int = 4, adaptive: bool = True,
                 prefill: str = "auto", kv_cache_mb: int = 2048, device: str = "cpu",
                 sleepable: bool = False, kv_ram_mb: int | None = None):
        """sleepable (Step 91): the model can leave the GPU (`sleep`) and come back (`wake`, or the next request).
        kv_ram_mb (Step 92): RAM for cached conversations that leave the GPU, pinned at the start (default if
        sleepable: a quarter of the free RAM, at most 4096, on a CPU at most prefix_cache_mb; else 0: they are
        forgotten)."""
        torch.set_num_threads(threads or DEFAULT_THREADS)
        self.model_dir = Path(model_dir)
        self.name = self.model_dir.name
        self.tokenizer = Tokenizer(model_dir)
        # kv_cache_mb: the KV block pool (Step 53), shared by running requests and the prefix cache.
        self.model = Transformer.load(model_dir, dtype=DTYPES[dtype], max_seq=max_seq,
                                       quant=quant, prefill=prefill, kv_cache_mb=kv_cache_mb,
                                       device=device)
        if sleepable:
            if draft and draft != "ngram":
                raise ValueError("a model with a draft model cannot sleep yet")
            self.model.make_sleepable()
        self.cfg = self.model.cfg
        # Max tokens processed per step (decode tokens + prompt chunks).
        # Prompt tokens per step (with the decode tokens): 256 on a CPU; 2,048 on a GPU, where a step of 2,048 rows
        # costs about as much as one of 256 and 128 users' prompts otherwise queue for ~64 steps (Step 71).
        # Prompt tokens per step: 8,192 on a GPU since Step 79 (vLLM's default too; 2,048 in Step 71), so a prompt
        # of up to 8k tokens is one step and a 4-bit model unpacks its weights once for it, not once per chunk.
        self.prefill_chunk = prefill_chunk or (8192 if self.model.device.type == "cuda" else 256)
        # Max sequences running at once; more wait in `self.waiting`.
        self.max_batch = max_batch
        # Keeps KV caches of finished requests so a prompt that starts the same
        # way (e.g. the next chat turn) skips recomputing that part. 0 = off.
        if kv_ram_mb is None:
            kv_ram_mb = min(4096 if self.model.device.type == "cuda" else prefix_cache_mb, free_ram_mb() // 4) \
                if sleepable else 0
        self.prefix_cache = PrefixCache(self.model, prefix_cache_mb * 1024 * 1024, kv_ram_mb * 1024 * 1024)

        stop_ids = set(self.cfg.eos_token_ids)
        eos = self.tokenizer.token_id(self.tokenizer.eos_token)
        if eos is not None:
            stop_ids.add(eos)
        self.stop_ids = stop_ids

        # Step 71: all sequences of a step sample at once, where the logits are.
        self.seen = SeenTokens(max_batch, self.cfg.vocab_size, self.model.device)
        self.gen = torch.Generator(device=self.model.device)
        self.gen.seed()

        self.waiting: list[Sequence] = []   # submitted, no KV cache yet
        self.running: list[Sequence] = []   # prefilling or decoding
        # Step 80b: a step whose sampled tokens are still on the device, not yet handled (see _chain_step)
        self._chain: _Chain | None = None
        self.async_steps = ASYNC
        self.chained_steps = 0              # steps launched before the last one's tokens were handled
        self._gpu_prev_end = None           # Step 86c: the last traced step's end event (EMBER_GPU_TRACE=1)

        # Speculative decoding (Stage 6): "ngram" (guess by copying earlier text)
        # or a directory with a smaller model that shares this model's tokenizer.
        self.draft = draft
        self.spec_k = spec_k                # max guesses per round
        # Adaptive: pick 0..spec_k guesses each round from the recent acceptance
        # rate and the measured step costs (Step 30). False = always spec_k.
        self.adaptive = adaptive
        self.spec_costs = StepCosts()
        self.draft_model: Transformer | None = None
        if draft and draft != "ngram":
            self.draft_model = Transformer.load(draft, dtype=DTYPES[dtype], max_seq=max_seq,
                                                quant=quant, prefill=prefill, kv_cache_mb=kv_cache_mb,
                                                device=device)
            if Tokenizer(draft).vocab_size != self.tokenizer.vocab_size or \
                    self.draft_model.cfg.vocab_size != self.cfg.vocab_size:
                raise ValueError(f"Draft model {draft} doesn't share {self.name}'s tokenizer")
            self.draft_prefix_cache = PrefixCache(self.draft_model, prefix_cache_mb * 1024 * 1024 // 2)

    @property
    def max_seq(self) -> int:
        return self.model.max_seq

    # ------------------------------------------------- sleep and wake (Step 91)
    @property
    def asleep(self) -> bool:
        return self.model.sleeper is not None and self.model.sleeper.asleep

    def sleep(self, pause: bool = False, keep_memory: bool = False) -> float:
        """The model leaves the device; the next request (or `wake`) brings it back. Only between requests, unless
        `pause` (Step 94). Cached conversations go to RAM (Step 92) and return one by one, when continued. keep_memory:
        see gpu_memory.Arena.unmap. Returns the seconds it took."""
        if self.model.sleeper is None:
            raise RuntimeError("this engine was not made sleepable (Engine(sleepable=True))")
        if self.asleep:
            return 0.0
        t0 = time.perf_counter()
        if pause:
            self.pause()
        elif self.has_work():
            raise RuntimeError("requests are running")
        self.prefix_cache.put_away()
        self.model.sleeper.sleep(keep_memory)           # waits for the copies, then frees the memory
        return time.perf_counter() - t0

    def pause(self) -> None:
        """Running requests go back to the front of the queue (Step 94). Their KV blocks become cached ones, so that
        when they are admitted again only their last token is read again."""
        if self._chain is not None:
            self._chain_step(time.perf_counter(), launch=False)
        paused, self.running = self.running, []
        for seq in paused:
            self.seen.give_back(seq.slot)
            seq.slot = None
            self.prefix_cache.release(seq.cache, seq.cached_tokens())
            seq.cache, seq.computed, seq.fill = None, 0, len(seq.history)
        self.waiting = paused + self.waiting

    def deepen(self) -> None:
        """Asleep, and out of RAM as well (Step 95): weights and conversations go to files. OSError: the disk is full;
        the model sleeps on as it was."""
        if not self.asleep:
            raise RuntimeError("only a sleeping model can go into deep sleep")
        store = self.prefix_cache.store
        if store is not None:
            store.to_file()
        self.model.sleeper.deepen()
        if self.model.device.type == "cuda":
            torch._C._host_emptyCache()                 # PyTorch would keep the pinned RAM

    def to_ram(self) -> None:
        """After a deep sleep, awake again on a GPU: pin RAM for the next sleep."""
        if self.model.sleeper.host is None:
            self.model.sleeper.pin()
        if self.prefix_cache.store is not None:
            self.prefix_cache.store.to_ram()

    def sleep_ram_bytes(self) -> int:
        """RAM held only for sleeping: the copy of the weights and the conversations that left the device."""
        s, store = self.model.sleeper, self.prefix_cache.store
        return (s.host.nbytes if s is not None and s.host is not None else 0) + (store.ram_bytes() if store else 0)

    def wake(self) -> float:
        return self.model.sleeper.wake() if self.asleep else 0.0

    # ------------------------------------------------- continuous batching
    def new_sequence(self, prompt_ids: list[int], params: SamplingParams,
                     on_chunk=None) -> Sequence:
        return Sequence(prompt_ids, params, tokenizer=self.tokenizer, stop_ids=self.stop_ids,
                        max_seq=self.max_seq, on_chunk=on_chunk)

    def submit(self, seq: Sequence) -> None:
        pool = self.model.kv_pool()
        need = pool.blocks_for(len(seq.prompt) + seq.max_new)
        if need > pool.n_blocks:
            raise ValueError(
                f"This request needs up to {need * pool.block_bytes() / 2**20:.0f} MB of KV cache "
                f"(prompt + max_tokens = {len(seq.prompt) + seq.max_new} tokens), more than the whole pool "
                f"({pool.n_blocks * pool.block_bytes() / 2**20:.0f} MB); lower max_tokens or raise --kv-cache-mb")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.running or self.waiting or self._chain)

    def _reserved_blocks(self) -> int:
        """Pool blocks the running requests may still take, up to their maximum length."""
        return sum(s.cache.blocks_needed(len(s.prompt) + s.max_new) for s in self.running)

    @staticmethod
    def _has_room(pool, blocks: int) -> bool:
        """Are `blocks` blocks available? Cached blocks nobody uses count: the pool takes them
        back, oldest first, when it hands out a block (Step 54)."""
        return pool.n_free >= blocks

    def _admit(self) -> None:
        # Admission control (Step 53): start a request only if the pool can hold every running
        # request at its maximum length plus this one, so no step can run out of blocks.
        # (Conservative: blocks this request will share from the prefix cache are counted too.)
        pool = self.model.kv_pool()
        if not self.waiting or len(self.running) >= self.max_batch:
            return
        # Step 78: the running requests' reserved blocks are summed once and kept up to date as requests are
        # admitted (recomputing the sum per admitted request cost ~50 ms when 128 arrived at once).
        reserved = self._reserved_blocks()
        new_slots = []
        filling = [s for s in self.running if s.prefilling] if self.prefix_cache.enabled else []
        i = 0                               # waiting[:i] are held back this step (Step 80e)
        while i < len(self.waiting) and len(self.running) < self.max_batch:
            seq = self.waiting[i]
            if seq.cancelled:
                self.waiting.pop(i)
                continue
            tokens = seq.to_read()
            if filling and _waits_for_prefix(tokens, filling):
                i += 1
                continue
            need = pool.blocks_for(len(seq.prompt) + seq.max_new)
            if not self._has_room(pool, reserved + need):
                if not self.running:   # nothing will ever free blocks: a bug, not a wait
                    raise RuntimeError(f"KV pool: {pool.n_free} of {pool.n_blocks} blocks free with no "
                                       f"request running; a cache is held outside the engine")
                break               # wait until running requests finish and return their blocks
            self.waiting.pop(i)
            # A KV cache with room for this request, possibly already holding a
            # prefix of its prompt from an earlier request (Stage 4).
            seq.cache, reused = self.prefix_cache.acquire(tokens, len(seq.prompt) + seq.max_new)
            seq.computed = reused
            if tokens is seq.prompt:                # not after a pause (Step 94)
                seq.stats.cached_tokens = reused
            seq.slot, seq.seen_done = self.seen.take(clear=False), 0
            new_slots.append(seq.slot)
            self.running.append(seq)
            reserved += seq.cache.blocks_needed(len(seq.prompt) + seq.max_new)
            if seq.prefilling and self.prefix_cache.enabled:
                filling.append(seq)
        self.seen.clear(new_slots)          # one call, not one per request (Step 78)

    def _retire(self, seq: Sequence) -> None:
        self.running.remove(seq)
        if seq.slot is not None:
            self.seen.give_back(seq.slot)
            seq.slot = None
        # cached_tokens() is exactly what the cache holds, so the stored entry is
        # consistent even if the request was cancelled midway.
        self.prefix_cache.release(seq.cache, seq.cached_tokens())
        if seq.draft_cache is not None:
            self.draft_prefix_cache.release(seq.draft_cache, seq.history[:seq.draft_computed])
        # The prefix cache (if anything) holds the caches now; dropping the sequence's references
        # lets their blocks go back to the pool when that entry is evicted, even if the caller
        # keeps the Sequence object (Step 53).
        seq.cache = seq.draft_cache = None

    def warmup(self) -> float:
        """Run every step shape a server will meet once, before the first request (Step 71's fixes): Triton compiles
        and autotunes our kernels and the CUDA graphs are recorded now, not during a user's request (vLLM does the
        same at start-up). Decode steps of 1, 2, 4, ... max_batch sequences, their 8-token prompts (8 to 8 x
        max_batch rows) and one full prompt chunk. Returns the seconds it took."""
        from . import autotune_cache
        t0 = time.perf_counter()
        params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
        n, sizes = 1, []
        while n <= self.max_batch:
            sizes.append(n)
            n *= 2
        jobs = [[[(i * 7 + j) % 1000 + 10 for j in range(8)] for i in range(n)] for n in sizes]
        jobs.append([[(j % 1000) + 10 for j in range(min(self.prefill_chunk + 1, self.max_seq - 4))]])
        # Step 75: steps without a graph (more than 512 rows) compile Triton kernels per kind of shape: one or several
        # sequences, and row counts that are or aren't multiples of 16 (Triton specialises integer arguments). The
        # first such step while serving took ~2.6 s. So: several prompts in one step, 750 rows (6 x 125); several
        # filling a whole chunk (17 x 125 > 2,048); one odd-length prompt (1,001).
        def prompts(k, n):
            return [[(i * 31 + j) % 1000 + 10 for j in range(n)] for i in range(min(k, self.max_batch))]
        if self.max_seq > 1100:
            jobs += [prompts(6, 125), prompts(17, 125), prompts(1, 1001)]
        for prompts in jobs:
            seqs = [self.new_sequence(p, params) for p in prompts]
            for s in seqs:
                self.submit(s)
            while not all(s.done for s in seqs):
                self.step()
            for s in seqs:
                s.drain()
        autotune_cache.save()
        import sys
        if self.model.device.type == "cuda" and not isinstance(self.model.layers[0].wqkv, torch.Tensor):
            from . import q4_marlin           # Step 85: a 4-bit model says which kernel serves it, never silently
            if q4_marlin.available.cache_info().currsize == 0:
                state = "not asked during warm-up (Triton kernels only)"
            elif q4_marlin.available() is None:
                state = f"ours, {q4_marlin.source()}"
            else:
                state = f"unavailable: {q4_marlin.available()}"
            print(f"[ember q4 kernel] {state}", file=sys.stderr, flush=True)
        if STEP_LOG_MS and self.model.device.type == "cuda":     # Step 80c: what the timed 4-bit choices found
            import sys
            from . import gpu_q4
            if gpu_q4.tiny_timings:
                print(f"[ember tiny] {json.dumps(gpu_q4.tiny_timings)}", file=sys.stderr, flush=True)
            if gpu_q4.marlin_timings:                           # Step 82
                print(f"[ember marlin] {json.dumps(gpu_q4.marlin_timings)}", file=sys.stderr, flush=True)
        # Step 80a: everything alive now (the model, kernels, graphs, tables) lives as long as the server; moved out
        # of the garbage collector's view, a full collection while serving no longer walks it (one took 118 ms).
        import gc
        gc.collect()
        gc.freeze()
        return time.perf_counter() - t0

    def _cleanup(self) -> None:
        ended = [s for s in self.running if s.done or s.cancelled]
        for seq in ended:
            self._retire(seq)
        if ended:
            self.prefix_cache.trim()
            if self.draft_model is not None:
                self.draft_prefix_cache.trim()
        self.waiting = [s for s in self.waiting if not s.cancelled]

    def abort_all(self) -> list[Sequence]:
        """Drop every request (used after an error). Returns the dropped sequences."""
        dropped = self.running + self.waiting
        self._chain = None
        for seq in dropped:
            seq.cancelled = True
        self._cleanup()
        return dropped

    def step(self) -> bool:
        """One iteration: every running sequence advances by one forward pass.

        Decoding sequences contribute 1 token each; the rest of the token
        budget goes to prompt chunks of prefilling sequences, oldest first.
        Returns False if there was nothing to do.
        """
        t0 = time.perf_counter()
        if self.asleep:                     # Step 91: a request wakes the model
            if not self.waiting:
                return False
            self.wake()
        if self._chain is not None:
            return self._chain_step(t0)
        self._cleanup()
        n_waiting = len(self.waiting)
        self._admit()
        if not self.running:
            return False

        # Alone and decoding: use the spare capacity to check guesses (Stage 6).
        if (self.draft and len(self.running) == 1 and not self.waiting
                and not self.running[0].prefilling):
            self._speculative_step(self.running[0])
            self._cleanup()
            return True

        batch: list[tuple[Sequence, list[int]]] = []
        budget = self.prefill_chunk
        for seq in self.running:
            if not seq.prefilling:
                batch.append((seq, seq.next_tokens(1)))
                budget -= 1
        if MIXED_CHUNK and batch:           # Step 88: others are decoding: a smaller prompt share
            budget = min(budget, MIXED_CHUNK)
        budget = max(budget, 16)   # always make some progress on waiting prompts
        for seq in self.running:
            if seq.prefilling and budget > 0:
                tokens = seq.next_tokens(budget)
                batch.append((seq, tokens))
                budget -= len(tokens)

        t1 = time.perf_counter()
        self._take_events()                 # Step 86c: drop a stale pair (an eager step records none)
        logits = self.model.forward_batch(
            [(tokens, seq.cache, seq.computed) for seq, tokens in batch], on_device=True,
            raw=self._raw_ok([seq for seq, _ in batch]))
        due = [i for i, (seq, tokens) in enumerate(batch) if seq.feed(len(tokens))]
        if due and len(due) == len(batch) and self._async_ok([seq for seq, _ in batch]):
            # Step 80b: every sequence got a token; keep them on the device and handle them in the next call, after
            # launching the step that follows (if it can be launched without them).
            seqs = [seq for seq, _ in batch]
            self._chain = _Chain(seqs, self._sample(seqs, logits, due, to_host=False), self._take_events())
        elif due:
            seqs = [batch[i][0] for i in due]
            for seq, tok in zip(seqs, self._sample(seqs, logits, due)):
                seq.take(tok)
        t2 = time.perf_counter()
        for seq, _ in batch:
            # newly completed blocks become findable for other requests right away (Step 54)
            self.prefix_cache.note(seq.cache, seq.history, seq.computed)
        self._cleanup()
        if STEP_LOG_MS and (time.perf_counter() - t0) * 1e3 > STEP_LOG_MS:
            self._log_step(t0, t1, t2, batch, n_waiting)
        if TRACE:
            import sys
            pool = self.model.kv_pool()
            rows = [len(t) for _, t in batch]
            print(f"[trace] {t0:.4f} {t1 - t0:.4f} {t2 - t1:.4f} {time.perf_counter() - t2:.4f} {len(batch)} "
                  f"{sum(rows)} {sum(r for r in rows if r > 1)} {n_waiting} {len(self.waiting)} {len(pool.free)} "
                  f"{len(pool.idle)}", file=sys.stderr, flush=True)
        return True

    def _log_step(self, t0, t1, t2, batch, n_waiting) -> None:
        import sys
        end = time.perf_counter()
        rows = [len(t) for _, t in batch]
        prompt = [r for r in rows if r > 1]
        print(f"[ember step] {(end - t0) * 1e3:.0f} ms (admit {(t1 - t0) * 1e3:.1f}, model+sample "
              f"{(t2 - t1) * 1e3:.1f}, after {(end - t2) * 1e3:.1f}): {len(batch)} seqs, {sum(rows)} rows, "
              f"prompt chunks {prompt}, waiting {n_waiting}->{len(self.waiting)}, "
              f"kv free {self.model.kv_pool().n_free}", file=sys.stderr, flush=True)

    def _sample(self, seqs: list[Sequence], logits: torch.Tensor, rows: list[int], to_host: bool = True):
        """One token for each of seqs (their logits: rows of `logits`), all at once (Step 71). to_host=False
        (Step 80b): a device tensor, no wait."""
        if len(rows) < logits.shape[0]:
            logits = logits[_dev(rows, logits.device)]
        if not BATCH_SAMPLING:      # Step 70's way, for comparisons: every row to the host, one sequence at a time
            host = logits.float().cpu()
            return [s.sampler(host[i], s.history) for i, s in enumerate(seqs)]
        params = [s.params for s in seqs]
        seen = rows = None
        if any(p.repetition_penalty != 1.0 for p in params):
            slots = [s.slot for s in seqs]
            done = self.seen.update(slots, [s.history for s in seqs], [s.seen_done for s in seqs])
            for s, d in zip(seqs, done):
                s.seen_done = d
            # Step 86c: the whole mask and each row's slot, not a gathered [B, V] copy of the rows
            seen, rows = self.seen.mask, _dev(slots, self.seen.mask.device)
        return sample(logits, params, seen, self.gen, [s.sampler for s in seqs], [s.history for s in seqs],
                      to_host=to_host, seen_rows=rows)

    # ----------------------------------------------- Step 80b: async scheduling
    def _async_ok(self, seqs: list[Sequence]) -> bool:
        """May these sequences' sampled tokens stay on the device for a step (no host-side sampling needed)?"""
        return (self.async_steps and BATCH_SAMPLING and not self.draft
                and all(s.params.seed is None or s.params.temperature <= 0 for s in seqs))

    def _raw_ok(self, seqs: list[Sequence]) -> bool:
        """Step 88: may the forward return the graph's raw logits? Only when this step samples every row greedily on
        the device right away (batch_sampler's fused path), so nothing reads them after the next replay."""
        return (BATCH_SAMPLING and self.model.device.type == "cuda" and not self.draft
                and all(s.params.temperature <= 0 for s in seqs))

    def _take_events(self) -> tuple | None:
        """Step 86c: the timing events of the step just launched (EMBER_GPU_TRACE=1, graph steps only)."""
        g = getattr(self.model, "_graphs", None)
        if g is None or g.last_events is None:
            return None
        ev, g.last_events = g.last_events, None
        return ev

    def _chainable(self, prev: "_Chain") -> bool:
        """Can the next step be launched before prev's tokens are known on the host? Only a plain decode step of
        exactly prev's sequences, none of which can finish by length with prev's token, none cancelled, and nobody
        waiting who could be admitted instead."""
        if self.waiting and len(self.running) < self.max_batch:
            return False
        if len(prev.seqs) != len(self.running) or any(a is not b for a, b in zip(prev.seqs, self.running)):
            return False
        return all(not s.cancelled and not s.done and s.stats.completion_tokens + 1 < s.max_new
                   for s in prev.seqs)

    def _chain_step(self, t0: float, launch: bool = True) -> bool:
        """Launch the next decode step with prev's tokens as its inputs (on the device), then handle prev's tokens
        on the host while the GPU runs it. launch=False: only the latter (`pause`)."""
        prev, self._chain = self._chain, None
        n_waiting = len(self.waiting)
        nxt = None
        t1 = time.perf_counter()
        t_fwd = 0.0
        if launch and self._chainable(prev):
            seqs = prev.seqs
            if any(s.params.repetition_penalty != 1.0 for s in seqs):       # prev's tokens count as seen now
                self.seen.mark(_dev([s.slot for s in seqs], self.seen.mask.device), prev.tokens)
            self._take_events()
            logits = self.model.forward_batch([([0], s.cache, s.computed) for s in seqs], on_device=True,
                                              tokens_dev=prev.tokens, raw=self._raw_ok(seqs))
            t_fwd = time.perf_counter() - t1       # Step 80b: forward launch alone (the rest is sampling)
            for s in seqs:
                s.feed(1)
            nxt = _Chain(seqs, self._sample(seqs, logits, list(range(len(seqs))), to_host=False), self._take_events())
            self.chained_steps += 1
        t2 = time.perf_counter()
        toks = prev.host_tokens()
        t_wait = time.perf_counter() - t2         # Step 80b: waiting for the GPU to reach prev's token copy
        gpu = ""
        if prev.events is not None:               # Step 86c
            gpu = prev.gpu_times(self._gpu_prev_end)
            self._gpu_prev_end = prev.event
        for s, tok in zip(prev.seqs, toks):
            if not s.done and not s.cancelled:
                s.take(tok)
        for s in prev.seqs:
            # positions past the history (a token that turned out to be a stop) are never registered; a sequence
            # that finished on prev's predecessor is retired already (its row in prev was wasted)
            if s.cache is not None:
                self.prefix_cache.note(s.cache, s.history, min(s.computed, len(s.history)))
        self._chain = nxt
        self._cleanup()
        if TRACE:
            import sys
            pool = self.model.kv_pool()
            B = len(nxt.seqs) if nxt else 0
            print(f"[trace] {t0:.4f} {t1 - t0:.4f} {t2 - t1:.4f} {time.perf_counter() - t2:.4f} {B} {B} 0 "
                  f"{n_waiting} {len(self.waiting)} {len(pool.free)} {len(pool.idle)} wait {t_wait:.4f} fwd {t_fwd:.4f}{gpu}",
                  file=sys.stderr, flush=True)
        return True

    # ----------------------------------------------- speculative decoding
    def _speculative_step(self, seq: Sequence) -> None:
        """Draft up to k tokens, verify them with ONE target forward pass, keep the
        accepted ones (+ one target token), roll back the rest. BUILD_LOG Stage 6."""
        # Never guess past max_tokens (also keeps every position inside the caches).
        k_max = min(self.spec_k, seq.max_new - seq.stats.completion_tokens)
        k = self._choose_k(seq, k_max) if self.adaptive else k_max
        probe = None
        if self.draft == "ngram":
            drafts = ngram_propose(seq.history, k) if k > 0 else []
            q_rows: list = [None] * len(drafts)
            if self.adaptive and k == 0 and k_max > 0:
                # Free probe: would the n-gram guess have been right? For a guess
                # that is certain, P(target samples d) = p(d) = P(accept d), so
                # this measures the acceptance rate without paying for a verify.
                probe = ngram_propose(seq.history, 1)
        else:
            drafts, q_rows = self._draft_model_propose(seq, k) if k > 0 else ([], [])

        old = seq.computed                       # history[old] is the pending token
        pending = seq.history[-1]
        t = time.perf_counter()
        logits = self.model.forward(torch.tensor([pending] + drafts), seq.cache, start=old,
                                    all_logits=True)          # [len(drafts) + 1, V]
        self.spec_costs.observe_target(len(drafts) + 1, time.perf_counter() - t)
        if not drafts:                           # nothing to check: a plain decode step
            before = len(seq.history)
            seq.advance(1, logits[-1])
            if probe and len(seq.history) > before:
                seq.spec_acc.update(1, int(seq.history[-1] == probe[0]))
            return

        # The target's distribution at each position, given the guesses before it.
        p_rows = [seq.sampler.distribution(logits[i], seq.history + drafts[:i])
                  for i in range(len(drafts) + 1)]
        tokens, n_accepted = verify(p_rows, q_rows, drafts, seq.sampler.rng)

        # Hand the kept tokens to the normal output path (stop strings, streaming,
        # max_tokens). It may finish early, e.g. on a stop token.
        before = len(seq.history)
        for t in tokens:
            if seq.done:
                break
            seq._accept(t)
        appended = len(seq.history) - before

        # Rollback: the cache holds [pending, d1..dk]; only pending and the accepted
        # guesses that made it into history are valid. Later writes overwrite the rest.
        valid = old + 1 + min(n_accepted, appended)
        seq.computed = seq.cache.length = valid
        self.prefix_cache.note(seq.cache, seq.history, seq.computed)
        if seq.draft_cache is not None:
            # The draft cache holds history up to `pending` plus d1..d(k-1).
            seq.draft_computed = min(seq.draft_computed, old + 1 + min(n_accepted, appended))
            seq.draft_cache.length = seq.draft_computed

        seq.stats.spec_rounds += 1
        seq.stats.spec_drafted += len(drafts)
        seq.stats.spec_accepted += n_accepted
        if seq.spec_acc is not None:
            seq.spec_acc.update(len(drafts), n_accepted)

    PROBE_GAP = (8, 64)  # model drafter: rounds without guessing before a 1-guess probe

    def _choose_k(self, seq: Sequence, k_max: int) -> int:
        if seq.spec_acc is None:
            seq.spec_acc = Acceptance()
            seq.spec_probe_gap = self.PROBE_GAP[0]
        if k_max <= 0 or self.spec_costs.target_time(1) is None:
            return 0                             # first, measure a plain decode step
        model_draft = self.draft != "ngram"
        k = choose_k(seq.spec_acc.alpha, k_max, self.spec_costs, model_draft=model_draft)
        if k > 0:
            seq.spec_idle = 0
            seq.spec_probe_gap = self.PROBE_GAP[0]     # guessing pays: probe eagerly again
        elif model_draft:
            # Guessing looks unprofitable. Still try 1 guess now and then: the text
            # may have changed (prose -> code) and we'd never notice otherwise. A
            # probe isn't free (the draft must catch up first), so if probes keep
            # failing, wait twice as long before the next one.
            seq.spec_idle += 1
            if seq.spec_idle >= seq.spec_probe_gap:
                seq.spec_idle = 0
                seq.spec_probe_gap = min(2 * seq.spec_probe_gap, self.PROBE_GAP[1])
                k = 1
        return k

    def _draft_model_propose(self, seq: Sequence, k: int) -> tuple[list[int], list]:
        dm = self.draft_model
        if seq.draft_cache is None:
            # Speculation runs for a lone request only, so the draft pool just needs room for it.
            dpool = dm.kv_pool()
            if not self._has_room(dpool, dpool.blocks_for(len(seq.prompt) + seq.max_new)):
                raise RuntimeError("the draft model's KV pool is too small for this request")
            seq.draft_cache, seq.draft_computed = self.draft_prefix_cache.acquire(
                seq.history, len(seq.prompt) + seq.max_new)
            seed = None if seq.params.seed is None else seq.params.seed + 1
            seq.draft_sampler = Sampler(SamplingParams(**{**seq.params.__dict__, "seed": seed}))

        # Catch up on tokens the draft hasn't seen (the prompt on the first round,
        # or tokens produced by normal batched steps), ending with the pending token.
        t_start = time.perf_counter()
        hist = seq.history
        todo = torch.tensor(hist[seq.draft_computed:])
        for s in range(0, len(todo), self.prefill_chunk):
            logits = dm.forward(todo[s:s + self.prefill_chunk], seq.draft_cache,
                                start=seq.draft_computed + s)
        seq.draft_computed = len(hist)

        drafts, q_rows = [], []
        for i in range(k):
            q = seq.draft_sampler.distribution(logits[-1], hist + drafts)
            d = seq.draft_sampler.draw(q)
            drafts.append(d)
            q_rows.append(q)
            if d in self.stop_ids or i == k - 1:
                break                            # no point guessing past an end token
            logits = dm.forward(torch.tensor([d]), seq.draft_cache, start=len(hist) + i)
            seq.draft_computed += 1
        # Cost per guess, overheads included (Step 30): the whole call / guesses.
        # Skip calls that first caught up on a backlog (the prompt, idle rounds).
        if len(todo) <= 2:
            self.spec_costs.observe_draft((time.perf_counter() - t_start) / len(drafts))
        return drafts, q_rows

    # ------------------------------------------------ single-request API
    def generate(self, prompt_ids: list[int], params: SamplingParams) -> Iterator[Chunk]:
        """Generate for one prompt, streaming chunks. Runs the same scheduler as
        the server (a batch of one, unless other sequences are also submitted)."""
        seq = self.new_sequence(prompt_ids, params)
        self.submit(seq)
        try:
            while not seq.done:
                self.step()
                yield from seq.drain()
            yield from seq.drain()
        finally:
            # Consumer stopped early (Ctrl-C, closed generator): free the slot now.
            if not seq.done:
                seq.cancelled = True
                self._cleanup()

    def chat(self, messages: list[dict], params: SamplingParams) -> Iterator[Chunk]:
        return self.generate(self.tokenizer.encode_chat(messages), params)

    def complete(self, messages_or_prompt, params: SamplingParams) -> tuple[str, Chunk]:
        """Non-streaming: returns (full_text, final_chunk)."""
        it = (self.chat(messages_or_prompt, params) if isinstance(messages_or_prompt, list)
              else self.generate(self.tokenizer.encode(messages_or_prompt), params))
        parts, last = [], None
        for chunk in it:
            parts.append(chunk.text)
            last = chunk
        return "".join(parts), last
