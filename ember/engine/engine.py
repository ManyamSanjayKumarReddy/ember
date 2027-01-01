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

from .. import screen
from ..hosting.host_memory import free_ram_mb
from ..kv.blocks import BLOCK_SIZE
from ..kv.prefix_cache import PrefixCache
from ..kv.state import places
from ..model.graphs import MAX_LOGIT_ROWS, DecodeGraphs
from ..model.tokenizer import Tokenizer
from ..model.transformer import Transformer
from ..quant.linear import SMALL_M
from ..speculative import eagle
from ..speculative.accept import Acceptance, RoundCosts, accept, best_plan
from ..speculative.drafters import ModelDrafter, NgramDrafter
from .batch import Chunk, Sequence
from .batch_sampler import SeenTokens, _dev, sample
from .sampler import SamplingParams
from .threads import DEFAULT_THREADS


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


AHEAD = 1024            # Step 120f: tokens of its reply a request has room for in the KV pool; it gets as many again when they are used up
MARGIN = 64             # ... or nearly: the steps launched ahead (Step 80b) and guessed tokens (Stage 6) are written before they are known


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


# Step 136: while several prompts are read, up to 1/this of a step's prompt rows go to the ones with the least left to read; the rest goes
# to the oldest, as before, so a long prompt never stops. A 64-token request behind four prompts of 16,000 tokens waited for all four.
# 0: only the oldest first.
QUICK_SHARE = int(os.environ.get("EMBER_QUICK_SHARE", "4") or 0)


# Step 137: what is read ahead while nobody waits is read in steps of at most this many tokens (and a quarter of the prefill chunk: 64
# on a CPU), because a request that comes meanwhile has to wait until the running step ends.
BACKGROUND_CHUNK = int(os.environ.get("EMBER_BACKGROUND_CHUNK", "1024"))


SPEC_USERS = 64          # Step 107: with more users than this nobody's text is guessed (a step is then no longer mostly reading)
PROBE_GAP = (16, 256)    # a drafter that costs time: plain steps before guessing is tried again, doubled up to the second
PROBE = (3, 4)           # a trial: rounds, and the most users that take part (Step 110)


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
                 draft: str | None = None, spec_k: int | None = None, adaptive: bool = True,
                 prefill: str = "auto", kv_cache_mb: int = 2048, device: str = "cpu",
                 sleepable: bool = False, kv_ram_mb: int | None = None,
                 state_ram_mb: int | None = None):
        """sleepable (Step 91): the model can leave the GPU (`sleep`) and come back (`wake`, or the next request).
        kv_ram_mb (Step 92): RAM for cached conversations that leave the GPU, pinned at the start (default if
        sleepable: a quarter of the free RAM, at most 4096, on a CPU at most prefix_cache_mb; else 0: they are
        forgotten).
        state_ram_mb (Step 123): RAM for the saved states of a hybrid model such as Qwen3.5 (default: as much as prefix_cache_mb on a
        CPU, a quarter of the free RAM on a GPU, at most 4096)."""
        torch.set_num_threads(threads or DEFAULT_THREADS)
        self.model_dir = Path(model_dir)
        self.name = self.model_dir.name
        self.tokenizer = Tokenizer(model_dir)
        # kv_cache_mb: the KV block pool (Step 53), shared by running requests and the prefix cache.
        self.model = Transformer.load(model_dir, dtype=DTYPES[dtype], max_seq=max_seq,
                                       quant=quant, prefill=prefill, kv_cache_mb=kv_cache_mb,
                                       device=device)
        draft = None if draft == "none" else draft
        if draft and self.model.cfg.hybrid:         # a wrong guess is taken back by cutting the cache, and a running state cannot be cut
            if draft != "ngram":
                raise ValueError(f"{self.name} does not work with a draft model yet")
            draft = None
        dm = None                           # the drafter's model
        if draft and draft != "ngram":
            if eagle.is_head(draft):        # Step 109; before the KV pool is made: it gets the tap's part
                dm = eagle.load(draft, self.model)
            else:
                dm = Transformer.load(draft, dtype=DTYPES[dtype], max_seq=max_seq, quant=quant, prefill=prefill, device=device)
                # (the models' own vocab_size may differ: Qwen2.5 pads its score table to 151,936 entries, the 7B to 152,064)
                if Tokenizer(draft).vocab_size != self.tokenizer.vocab_size:
                    raise ValueError(f"Draft model {draft} doesn't share {self.name}'s tokenizer")
            # Step 110: kv_cache_mb is for both, each with room for the same number of tokens
            a, b = self.model.kv_block_bytes(), dm.kv_block_bytes()
            self.model.kv_cache_mb, dm.kv_cache_mb = kv_cache_mb * a / (a + b), kv_cache_mb * b / (a + b)
        self.cfg = self.model.cfg
        gpu = self.model.device.type == "cuda"
        if self.cfg.hybrid and (gpu or self.model.state_slots):
            from ..loading.choose import state_slots
            max_batch, mb = state_slots(self.cfg, kv_cache_mb, max_batch)
            self.model.state_slots = max_batch
            self.model.kv_cache_mb = max(0, self.model.kv_cache_mb - mb)
        if sleepable:
            self.model.make_sleepable(dm)
        # Max tokens processed per step (decode tokens + prompt chunks).
        # Prompt tokens per step (with the decode tokens): 256 on a CPU; 2,048 on a GPU, where a step of 2,048 rows
        # costs about as much as one of 256 and 128 users' prompts otherwise queue for ~64 steps (Step 71).
        # Prompt tokens per step: 8,192 on a GPU since Step 79 (vLLM's default too; 2,048 in Step 71), so a prompt
        # of up to 8k tokens is one step and a 4-bit model unpacks its weights once for it, not once per chunk.
        self.prefill_chunk = prefill_chunk or (((1024 if self.cfg.hidden_size > 4096 else 2048) if self.cfg.hybrid else 8192) if gpu else 256)
        # (a running state needs work memory per prompt token, about 0.5 GB for 1,024 with a 27B model: Step 124)
        # Max sequences running at once; more wait in `self.waiting`.
        self.max_batch = max_batch
        # Keeps KV caches of finished requests so a prompt that starts the same
        # way (e.g. the next chat turn) skips recomputing that part. 0 = off.
        if kv_ram_mb is None:
            kv_ram_mb = min(4096 if self.model.device.type == "cuda" else prefix_cache_mb, free_ram_mb() // 4) \
                if sleepable else 0
        if state_ram_mb is None:
            state_ram_mb = min(4096, free_ram_mb() // 4) if self.model.device.type == "cuda" else prefix_cache_mb
        self.prefix_cache = PrefixCache(self.model, prefix_cache_mb * 1024 * 1024, kv_ram_mb * 1024 * 1024,
                                        state_ram_mb * 1024 * 1024)

        stop_ids = set(self.cfg.eos_token_ids)
        eos = self.tokenizer.token_id(self.tokenizer.eos_token)
        if eos is not None:
            stop_ids.add(eos)
        self.stop_ids = stop_ids
        t = self.tokenizer                  # where a chat's messages begin (Step 123)
        self._marks = (t.token_id("<|im_start|>"), t.token_id("<tool_response>"), t.token_id("user"))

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

        # Speculative decoding (Stage 6, Step 107): "ngram" (guess by copying earlier text) or a directory with a
        # smaller model that shares this model's tokenizer.
        self.drafter = None
        if draft == "ngram":
            self.drafter = NgramDrafter()
        elif dm is not None and isinstance(dm, eagle.EagleHead):
            self.drafter = eagle.EagleDrafter(dm, self.model, self.seen)
        elif dm is not None:
            self.drafter = ModelDrafter(dm, self.seen, self.cfg.vocab_size, prefix_cache_mb // 4, self.prefill_chunk)
        # Step 110: copying is always there too; each round the plan that promises more wins.
        self.copier = NgramDrafter() if self.drafter is not None and self.drafter.costs_time else None
        gpu = self.model.device.type == "cuda"
        # Most guesses per user and round: 15 copied ones on a GPU, where a check of 16 rows costs little more than one of 2.
        self.copy_k = 15 if gpu else 8
        self.spec_k = spec_k or (self.copy_k if draft == "ngram" else (7 if gpu else 4))
        # Adaptive: how many guesses each round from the recent acceptance rates and the measured times (Steps 30, 107).
        # False = always spec_k.
        self.adaptive = adaptive
        # Rows in one check. On a CPU at most what a plain step's kernel takes: larger steps go through the prompt kernel,
        # whose 8-bit inputs move the scores (by up to 1.4 in the test model), and the text would no longer be the same.
        self.spec_rows = MAX_LOGIT_ROWS if gpu else SMALL_M
        self.spec_costs = RoundCosts(slope=0.02 if gpu else 0.18)
        self._spec_wanted = False           # guessing looks worth it: don't launch the next plain step ahead
        self._spec_idle = 0                 # plain steps since the drafter's last check
        self._spec_gap: dict[int, int] = {}     # per number of users (graph size): how many until a new trial
        self._spec_rate = Acceptance(prior_weight=1.0, decay=0.98)      # the drafter's rate over all requests
        self._trial = 0                     # rounds left of a trial
        self._spec_rounds = 0               # checks in a row
        self._plain_end: tuple[int, float] | None = None    # (users, time) at the end of the last chained step
        self._lone_start: float | None = None               # start of a plain step that nothing ran before
        self._ahead = True                  # the last step was a plain one (then a check breaks the chain)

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
        for d in self._drafters():
            d.forget()
        self.model.sleeper.sleep(keep_memory)           # waits for the copies, then frees the memory
        return time.perf_counter() - t0

    def pause(self) -> None:
        """Running requests go back to the front of the queue (Step 94). Their KV blocks become cached ones, so that
        when they are admitted again only their last token is read again."""
        if self._chain is not None:
            self._chain_step(time.perf_counter(), launch=False)
        self._step_back(self.running)

    def _step_back(self, paused: list[Sequence]) -> None:
        paused = list(paused)
        self.running = [s for s in self.running if s not in paused]
        for seq in paused:
            for d in self._drafters():
                d.retire(seq)
            seq.spec_peek = None
            self.seen.give_back(seq.slot)
            seq.slot = None
            self.prefix_cache.release(seq.cache, seq.cached_tokens(), seq.places)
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
        return (s.host.nbytes if s is not None and s.host is not None else 0) + (store.ram_bytes() if store else 0) \
            + (self.prefix_cache.states.nbytes() if self.prefix_cache.states is not None else 0)

    def wake(self) -> float:
        return self.model.sleeper.wake() if self.asleep else 0.0

    # ------------------------------------------------- continuous batching
    def new_sequence(self, prompt_ids: list[int], params: SamplingParams,
                     on_chunk=None) -> Sequence:
        seq = Sequence(prompt_ids, params, tokenizer=self.tokenizer, stop_ids=self.stop_ids,
                       max_seq=self.max_seq, on_chunk=on_chunk)
        if self.prefix_cache.states is not None:
            seq.places = places(seq.prompt, *self._marks)
        return seq

    def submit(self, seq: Sequence) -> None:
        pool = self.model.kv_pool()
        if seq.params.max_tokens < 0:           # Step 119b: as long as there is room. The pool keeps blocks for the longest reply
            share = max(512, pool.n_blocks * BLOCK_SIZE // 4)            # possible, so one request may write a quarter of it at most:
            left = pool.n_blocks * BLOCK_SIZE - len(seq.prompt)          # a model that never stops would push the others out
            seq.max_new = max(1, min(seq.max_new, share, left))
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
        """Pool blocks the running requests may still take, up to where they have room (Step 120f)."""
        return sum(s.cache.blocks_needed(s.room) for s in self.running)

    @staticmethod
    def _short(seq: Sequence) -> bool:
        """Is this request about to pass the place up to which it has room?"""
        return seq.room < len(seq.prompt) + seq.max_new and len(seq.history) + MARGIN > seq.room

    def _make_room(self) -> None:
        """Step 120f: running requests that used up their room get more. If there is none, the request that came last steps back to the
        front of the queue (its blocks become cached ones, so usually little is read again); the first one always goes on."""
        if not any(map(self._short, self.running)):
            return
        pool = self.model.kv_pool()
        for seq in sorted(self.running, key=lambda s: s.t_arrival):
            if seq not in self.running or not self._short(seq):         # (it may have stepped back meanwhile)
                continue
            seq.room = seq.room_for(AHEAD)
            while not self._has_room(pool, self._reserved_blocks()) and len(self.running) > 1:
                last = max(self.running, key=lambda s: s.t_arrival)
                last.stats.stepped_back += 1
                self._step_back([last])
                if last is seq:
                    break

    @staticmethod
    def _has_room(pool, blocks: int) -> bool:
        """Are `blocks` blocks available? Cached blocks nobody uses count: the pool takes them
        back, oldest first, when it hands out a block (Step 54)."""
        return pool.n_free >= blocks

    def _admit(self) -> None:
        # Admission control (Step 53): start a request only if the pool can hold every running
        # request up to where it has room, plus this one, so no step can run out of blocks.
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
            seq.room = seq.room_for(AHEAD)
            need = pool.blocks_for(seq.room)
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
                seq.stats.no_state = seq.cache.lost
                seq.stats.waited_seconds = time.perf_counter() - seq.t_arrival
            seq.slot, seq.seen_done = self.seen.take(clear=False), 0
            new_slots.append(seq.slot)
            self.running.append(seq)
            reserved += seq.cache.blocks_needed(seq.room)
            if seq.prefilling and self.prefix_cache.enabled:
                filling.append(seq)
        if new_slots:
            for s in self.running:
                s.stats.at_once = max(s.stats.at_once, len(self.running))
        self.seen.clear(new_slots)          # one call, not one per request (Step 78)

    def _retire(self, seq: Sequence) -> None:
        self.running.remove(seq)
        if seq.slot is not None:
            self.seen.give_back(seq.slot)
            seq.slot = None
        # cached_tokens() is exactly what the cache holds, so the stored entry is
        # consistent even if the request was cancelled midway.
        self.prefix_cache.release(seq.cache, seq.cached_tokens(), seq.places)
        for d in self._drafters():
            d.retire(seq)
        # The prefix cache (if anything) holds the caches now; dropping the sequence's references
        # lets their blocks go back to the pool when that entry is evicted, even if the caller
        # keeps the Sequence object (Step 53).
        seq.cache = None

    def warmup(self) -> float:
        """Run every step shape a server will meet once, before the first request (Step 71's fixes): Triton compiles
        and autotunes our kernels and the CUDA graphs are recorded now, not during a user's request (vLLM does the
        same at start-up). Decode steps of 1, 2, 4, ... max_batch sequences, their 8-token prompts (8 to 8 x
        max_batch rows) and one full prompt chunk. Returns the seconds it took."""
        from ..gpu import autotune as autotune_cache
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
        self._warm_buckets()
        if self.drafter is not None:
            self.drafter.warmup()
        autotune_cache.save()
        if self.model.device.type == "cuda" and not isinstance(self.model.layers[0].w_down, (torch.Tensor, type(None))):
            from ..gpu import q4_marlin           # Step 85: a 4-bit model says which kernel serves it, never silently
            if q4_marlin.available.cache_info().currsize == 0:
                state = "not asked during warm-up (Triton kernels only)"
            elif q4_marlin.available() is None:
                state = f"ours, {q4_marlin.source()}"
            else:
                state = f"unavailable: {q4_marlin.available()}"
            screen.step("", f"4-bit kernel: {state}")
        if STEP_LOG_MS and self.model.device.type == "cuda":     # Step 80c: what the timed 4-bit choices found
            import sys
            from ..gpu import q4 as gpu_q4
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

    @torch.inference_mode()
    def _warm_buckets(self) -> None:
        """Step 111: a step of several prompts in every row bucket up to a whole chunk (1,024, 2,048, 4,096, 8,192 rows). The 4-bit
        kernels are timed once per matrix and bucket; a bucket the warm-up had not met cost the first users who came together 7-18 s.
        Directly on the model: in the jobs above the prefix cache knows some of the prompts, and their steps are smaller than they look."""
        m, rows = self.model, 1024
        while m.device.type == "cuda" and rows <= self.prefill_chunk:
            n = max(1, min(384, self.max_seq - 4))
            if self.cfg.hybrid and rows * 3 // 4 // n > self.max_batch:         # fewer, longer ones: each needs a running state
                n = max(1, min(rows * 3 // 4 // self.max_batch, self.max_seq - 4))
            shape = [n] * min(rows * 3 // 4 // n, self.max_batch)
            if m.kv_pool().n_free < len(shape) * m.kv_pool().blocks_for(n):
                break
            m.forward_batch([(list(range(10, 10 + n)), m.new_cache(), 0) for _ in shape], on_device=True)
            rows *= 2

    def clean_up(self) -> None:
        """Let go of cancelled requests now, not at the next step."""
        self._cleanup()
        if not self.running:
            self._chain = None                  # a last token that nobody wants

    def _cleanup(self) -> None:
        ended = [s for s in self.running if s.done or s.cancelled]
        for seq in ended:
            self._retire(seq)
        if ended:
            self.prefix_cache.trim()
            if self.drafter is not None:
                self.drafter.trim()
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
        budget goes to prompt chunks of prefilling sequences (`_share`).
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
        self._make_room()
        n_waiting = len(self.waiting)
        self._admit()
        if not self.running:
            return False

        if self.drafter is not None:        # check guesses instead of taking a plain step? (Stage 6, Step 107)
            plan = self._spec_plan()
            if plan is not None:
                self._spec_step(*plan, t0)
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
        if any(s.background for s in self.running):
            budget = min(budget, BACKGROUND_CHUNK, self.prefill_chunk // 4)
        budget = max(budget, 16)   # always make some progress on waiting prompts
        for seq, n in self._share(budget):
            batch.append((seq, seq.next_tokens(n)))

        t1 = time.perf_counter()
        self._take_events()                 # Step 86c: drop a stale pair (an eager step records none)
        logits = self.model.forward_batch(
            [(tokens, seq.cache, seq.computed) for seq, tokens in batch], on_device=True,
            raw=self._raw_ok([seq for seq, _ in batch]))
        if self.model.device.type == "cuda" and any(s.background for s in self.running):
            torch.cuda.synchronize()        # a step in the middle of a prompt is only launched: without this many would be, and a request waits for all
        due = [i for i, (seq, tokens) in enumerate(batch) if seq.feed(len(tokens))]
        if due and len(due) == len(batch) and self._async_ok([seq for seq, _ in batch]):
            # Step 80b: every sequence got a token; keep them on the device and handle them in the next call, after
            # launching the step that follows (if it can be launched without them).
            seqs = [seq for seq, _ in batch]
            self._chain = _Chain(seqs, self._sample(seqs, logits, due, to_host=False), self._take_events())
            self._lone_start = t0 if all(len(tokens) == 1 for _, tokens in batch) else None
        elif due:
            seqs = [batch[i][0] for i in due]
            for seq, tok in zip(seqs, self._sample(seqs, logits, due)):
                seq.take(tok)
            if self.drafter is not None:
                if all(len(tokens) == 1 for _, tokens in batch):
                    self.spec_costs.observe("plain", self._spec_size(len(batch)), time.perf_counter() - t0)
                self._after_plain_step()
        self._plain_end = None
        t2 = time.perf_counter()
        for seq, _ in batch:
            # newly completed blocks become findable for other requests right away (Step 54)
            self.prefix_cache.note(seq.cache, seq.history, seq.computed)
            if seq.computed in seq.places:
                self.prefix_cache.save_state(seq.cache, seq.history)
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

    def _share(self, budget: int) -> list[tuple[Sequence, int]]:
        """Who reads how many prompt tokens in this step: first the prompts that end within the quick share (Step 136), then oldest first."""
        filling = [s for s in self.running if s.prefilling]
        part = {}
        if QUICK_SHARE and len(filling) > 1:
            quick = budget // QUICK_SHARE
            for seq in sorted(filling, key=lambda s: s.fill - s.computed):
                left = seq.fill - seq.computed
                if left > quick:
                    break
                part[seq] = len(seq.next_tokens(left))          # (a hybrid model's piece ends where a state is saved)
                quick -= part[seq]
                budget -= part[seq]
        for seq in filling:
            if seq not in part and budget > 0:
                part[seq] = len(seq.next_tokens(budget))
                budget -= part[seq]
        return [(seq, part[seq]) for seq in filling if seq in part]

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
        return (self.async_steps and BATCH_SAMPLING
                and all(s.params.seed is None or s.params.temperature <= 0 for s in seqs))

    def _raw_ok(self, seqs: list[Sequence]) -> bool:
        """Step 88: may the forward return the graph's raw logits? Only when this step samples every row greedily on
        the device right away (batch_sampler's fused path), so nothing reads them after the next replay."""
        return (BATCH_SAMPLING and self.model.device.type == "cuda"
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
        return all(not s.cancelled and not s.done and s.stats.completion_tokens + 1 < s.max_new and not self._short(s)
                   for s in prev.seqs)

    def _chain_step(self, t0: float, launch: bool = True) -> bool:
        """Launch the next decode step with prev's tokens as its inputs (on the device), then handle prev's tokens
        on the host while the GPU runs it. launch=False: only the latter (`pause`)."""
        prev, self._chain = self._chain, None
        n_waiting = len(self.waiting)
        nxt = None
        t1 = time.perf_counter()
        t_fwd = 0.0
        if launch and not self._spec_wanted and self._chainable(prev):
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
        if self.drafter is not None:
            now, B = time.perf_counter(), len(prev.seqs)
            # (a step that launched none is shorter: on a CPU its work was done when the one before it launched it)
            if nxt is not None and self._plain_end is not None and self._plain_end[0] == B:
                self.spec_costs.observe("plain", self._spec_size(B), now - self._plain_end[1])
            elif nxt is None and self._lone_start is not None and len(self.running) == B:
                self.spec_costs.observe("lone", self._spec_size(B), now - self._lone_start)
            self._lone_start = None
            self._plain_end = (B, now) if nxt is not None else None
            self._after_plain_step()
        self._cleanup()
        if TRACE:
            import sys
            pool = self.model.kv_pool()
            B = len(nxt.seqs) if nxt else 0
            print(f"[trace] {t0:.4f} {t1 - t0:.4f} {t2 - t1:.4f} {time.perf_counter() - t2:.4f} {B} {B} 0 "
                  f"{n_waiting} {len(self.waiting)} {len(pool.free)} {len(pool.idle)} wait {t_wait:.4f} fwd {t_fwd:.4f}{gpu}",
                  file=sys.stderr, flush=True)
        return True

    # ----------------------------------------------- speculative decoding (Stage 6, Step 107)
    def _spec_size(self, rows: int) -> int:
        """The rows a step of `rows` rows really computes: a CUDA graph's size."""
        return DecodeGraphs.size_for(rows) or rows if self.model.device.type == "cuda" else rows

    def _drafters(self) -> list:
        return [d for d in (self.drafter, self.copier) if d is not None]

    def _spec_plan(self) -> tuple | None:
        """(drafter, guesses per running sequence, the guesses if they are known already), or None: take a plain step."""
        run = self.running
        if not run or len(run) > SPEC_USERS or not BATCH_SAMPLING or any(s.prefilling or s.done for s in run):
            return None
        best, best_rate = None, 0.0
        margin = 1.03 if self._ahead else 1.0       # near the break-even point, don't change sides at every round
        for d in self._drafters():
            # The last token needs no guess. None either for a sampled request with a seed: how many draws it takes would
            # depend on the timing, and its text must not.
            k = self.spec_k if d is self.drafter else self.copy_k
            most = [0 if s.params.seed is not None and s.params.temperature > 0 else
                    max(0, min(k, s.max_new - s.stats.completion_tokens - 1)) for s in run]
            known = None
            if d is self.drafter:
                most_of_drafter = most
            if not d.costs_time:
                known = d.propose(run, most)
                most = [len(g) for g in known]
                for s, g in zip(run, known):
                    s.spec_peek = (len(s.history), g) if g else None
            if not self.adaptive:
                if d is self.drafter:
                    room = max(0, self.spec_rows - len(run))
                    ks, rate = [min(k, room // len(run)) for k in most], 1.0
                else:
                    continue
            else:
                ks, rate = best_plan([s.spec_acc.near(self._spec_rate) if d.costs_time else s.copy_acc.alpha for s in run], most,
                                     self.spec_costs, self._spec_size, self.spec_rows, d.costs_time, margin,
                                     running_ahead=self._ahead and self.async_steps, at_once=d.at_once)
            if any(ks) and rate > best_rate:
                best, best_rate = (d, ks, [g[:k] for g, k in zip(known, ks)] if known is not None else None), rate
        if best is None and self._trial > 0 and self.adaptive:      # find out what guesses are worth now, with a few users
            n = 0
            ks = [0] * len(run)
            for i, s in enumerate(run):
                if n < PROBE[1] and most_of_drafter[i] > 0:
                    ks[i], n = min(most_of_drafter[i], self.spec_k if self.drafter.at_once else 3), n + 1
            if n:
                return self.drafter, ks, None
        return best

    def _judge_peek(self, s) -> None:
        """The free guess of the last round: how much of it was right?"""
        if s.spec_peek is not None:
            at, g = s.spec_peek
            new = s.history[at:at + len(g)]
            if new:
                right = next((i for i, (a, b) in enumerate(zip(new, g)) if a != b), len(new))
                s.copy_acc.update(len(new), right)
            s.spec_peek = None

    def _after_plain_step(self) -> None:
        """Was the free guess right? And is guessing worth it from here on?"""
        for s in self.running:
            self._judge_peek(s)
        self._ahead = True
        if self.drafter.costs_time and self.running:
            users = self._spec_size(len(self.running))
            gap = self._spec_gap.get(users, PROBE_GAP[0])
            self._spec_idle, self._spec_rounds = self._spec_idle + 1, 0
            if self._spec_idle >= gap:
                # Try again: the text may have changed (prose -> code), and without guesses nobody would notice. A few rounds with
                # a few users, whatever the plan says, and only what they show counts. (One guess now and then was not enough to
                # win the rate back: Step 108. All users: a draft model then has to read all their texts first: Step 110.)
                self._spec_idle, self._spec_gap[users], self._trial = 0, min(2 * gap, PROBE_GAP[1]), PROBE[0]
                self._spec_rate.forget()
                for s in self.running:
                    s.spec_acc.forget()
        self._spec_wanted = self._spec_plan() is not None

    def _spec_step(self, drafter, ks: list[int], drafts: list[list[int]] | None, t_start: float) -> None:
        """One round: guess, check every guess of every sequence with ONE forward pass, keep the right ones and one
        token of the model's own, roll back the rest."""
        run, costs = self.running, self.spec_costs
        users = self._spec_size(len(run))
        t0 = time.perf_counter()
        if any(s.params.repetition_penalty != 1.0 for s in run):
            done = self.seen.update([s.slot for s in run], [s.history for s in run], [s.seen_done for s in run])
            for s, d in zip(run, done):
                s.seen_done = d
        if drafts is None:
            drafts = drafter.propose(run, ks)
            if drafter.caught_up:
                costs.observe("draft", self._spec_size(sum(k > 0 for k in ks)), (time.perf_counter() - t0) / (1 if drafter.at_once else max(ks)))
            self._spec_idle, self._spec_rounds = 0, self._spec_rounds + 1
            if self._spec_rounds >= 16:
                self._spec_gap[users] = PROBE_GAP[0]    # it pays: when it stops paying, try again soon
        t_draft = time.perf_counter() - t0
        rows = [(s, g[:i]) for s, g in zip(run, drafts) for i in range(len(g) + 1)]
        logits = self.model.forward_batch([([s.history[-1]] + g, s.cache, s.computed) for s, g in zip(run, drafts)],
                                          all_logits=True, on_device=True, raw=self._raw_ok(run))
        toks = self._sample_check(rows, logits)
        at = 0
        for s, g in zip(run, drafts):
            tokens, right = accept(toks[at:at + len(g) + 1], g)
            at += len(g) + 1
            old = len(s.history)
            for t in tokens:                            # the normal output path; it may finish early (stop, length)
                if s.done or s.cancelled:
                    break
                s.take(t)
            # Rollback: the cache holds the last token and all its guesses, but only those that made it into the history
            # are valid. Later steps overwrite the rest.
            valid = old + min(right, len(s.history) - old)
            s.computed = s.cache.length = valid
            for d in self._drafters():
                d.keep(s, valid)
            self.prefix_cache.note(s.cache, s.history, valid)
            if drafter.costs_time:
                self._judge_peek(s)
            s.spec_peek = None
            if g:
                s.stats.spec_rounds += 1
                s.stats.spec_drafted += len(g)
                s.stats.spec_accepted += right
                if drafter.costs_time:
                    s.spec_acc.update(len(g), right)
                    self._spec_rate.update(len(g), right)
                else:
                    s.copy_acc.update(len(g), right)
        self._spec_wanted, self._plain_end, self._ahead = False, None, False
        if drafter.costs_time:
            self._trial = max(0, self._trial - 1)
        # everything but the drafter's part: planning and handling the tokens belong to the price
        costs.observe("check", self._spec_size(len(rows)), time.perf_counter() - t_start - t_draft)
        if STEP_LOG_MS and (time.perf_counter() - t_start) * 1e3 > STEP_LOG_MS:
            import sys
            print(f"[ember step] {(time.perf_counter() - t_start) * 1e3:.0f} ms: a round of {type(drafter).__name__}, {len(run)} seqs, "
                  f"{len(rows)} rows, guesses {ks} in {t_draft * 1e3:.0f} ms", file=sys.stderr, flush=True)

    def _sample_check(self, rows: list[tuple[Sequence, list[int]]], logits: torch.Tensor) -> list[int]:
        """A token for every row of a check. Row (s, g): what sequence s says after its history and the guesses g, so
        its repetition penalty has to count g as well."""
        params = [s.params for s, _ in rows]
        mask = None
        if any(p.repetition_penalty != 1.0 for p in params):
            mask = self.seen.mask[_dev([s.slot for s, _ in rows], logits.device)]          # a copy, one line per row
            extra = [(r, t) for r, (_, g) in enumerate(rows) for t in g]
            if extra:
                r, t = zip(*extra)
                mask.index_put_((_dev(r, mask.device), _dev(t, mask.device)), self.seen.true)
        return sample(logits, params, mask, self.gen, [s.sampler for s, _ in rows], [s.history for s, _ in rows])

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
