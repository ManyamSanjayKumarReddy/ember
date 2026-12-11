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

from pathlib import Path
from typing import Iterator

import torch

from .batch import Chunk, GenerationStats, Sequence  # noqa: F401  (re-exported)
from .model import Transformer
from .prefix_cache import PrefixCache
from .sampler import SamplingParams
from .tokenizer import Tokenizer



def detect_threads() -> int:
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
        return max(1, (os.cpu_count() or 2) // 2)
    top = max(cores.values())
    return sum(1 for f in cores.values() if f >= top * 0.95)


DEFAULT_THREADS = detect_threads()

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class Engine:
    def __init__(self, model_dir: str | Path, dtype: str = "float32",
                 max_seq: int = 4096, threads: int | None = None,
                 prefill_chunk: int = 256, quant: str = "none",
                 prefix_cache_mb: int = 512, max_batch: int = 8):
        torch.set_num_threads(threads or DEFAULT_THREADS)
        self.model_dir = Path(model_dir)
        self.name = self.model_dir.name
        self.tokenizer = Tokenizer(model_dir)
        self.model = Transformer.load(model_dir, dtype=DTYPES[dtype], max_seq=max_seq,
                                       quant=quant)
        self.cfg = self.model.cfg
        # Max tokens processed per step (decode tokens + prompt chunks).
        self.prefill_chunk = prefill_chunk
        # Max sequences running at once; more wait in `self.waiting`.
        self.max_batch = max_batch
        # Keeps KV caches of finished requests so a prompt that starts the same
        # way (e.g. the next chat turn) skips recomputing that part. 0 = off.
        self.prefix_cache = PrefixCache(self.model, prefix_cache_mb * 1024 * 1024)

        stop_ids = set(self.cfg.eos_token_ids)
        eos = self.tokenizer.token_id(self.tokenizer.eos_token)
        if eos is not None:
            stop_ids.add(eos)
        self.stop_ids = stop_ids

        self.waiting: list[Sequence] = []   # submitted, no KV cache yet
        self.running: list[Sequence] = []   # prefilling or decoding

    @property
    def max_seq(self) -> int:
        return self.model.max_seq

    # ------------------------------------------------- continuous batching
    def new_sequence(self, prompt_ids: list[int], params: SamplingParams,
                     on_chunk=None) -> Sequence:
        return Sequence(prompt_ids, params, tokenizer=self.tokenizer, stop_ids=self.stop_ids,
                        max_seq=self.max_seq, on_chunk=on_chunk)

    def submit(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.running or self.waiting)

    def _admit(self) -> None:
        while self.waiting and len(self.running) < self.max_batch:
            seq = self.waiting.pop(0)
            if seq.cancelled:
                continue
            # A KV cache with room for this request, possibly already holding a
            # prefix of its prompt from an earlier request (Stage 4).
            seq.cache, reused = self.prefix_cache.acquire(seq.prompt, len(seq.prompt) + seq.max_new)
            seq.computed = seq.stats.cached_tokens = reused
            self.running.append(seq)

    def _retire(self, seq: Sequence) -> None:
        self.running.remove(seq)
        # cached_tokens() is exactly what the cache holds, so the stored entry is
        # consistent even if the request was cancelled midway.
        self.prefix_cache.release(seq.cache, seq.cached_tokens())

    def _cleanup(self) -> None:
        for seq in [s for s in self.running if s.done or s.cancelled]:
            self._retire(seq)
        self.waiting = [s for s in self.waiting if not s.cancelled]

    def abort_all(self) -> list[Sequence]:
        """Drop every request (used after an error). Returns the dropped sequences."""
        dropped = self.running + self.waiting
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
        self._cleanup()
        self._admit()
        if not self.running:
            return False

        batch: list[tuple[Sequence, list[int]]] = []
        budget = self.prefill_chunk
        for seq in self.running:
            if not seq.prefilling:
                batch.append((seq, seq.next_tokens(1)))
                budget -= 1
        budget = max(budget, 16)   # always make some progress on waiting prompts
        for seq in self.running:
            if seq.prefilling and budget > 0:
                tokens = seq.next_tokens(budget)
                batch.append((seq, tokens))
                budget -= len(tokens)

        logits = self.model.forward_batch(
            [(torch.tensor(tokens), seq.cache, seq.computed) for seq, tokens in batch])
        for (seq, tokens), row in zip(batch, logits):
            seq.advance(len(tokens), row)
        self._cleanup()
        return True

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
