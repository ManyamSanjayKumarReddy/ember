"""The generation loop: prefill the prompt, then decode one token at a time.

    prompt ids ──► PREFILL (many tokens per forward pass, fills KV cache)
                       │
                       ▼
               ┌─► logits ─► sampler ─► new token ─► stop? ─► done
               │                              │
               └──── DECODE (1 token per forward pass) ◄┘

Prefill is compute-bound (big matrix x matrix multiplies, fast per token).
Decode is memory-bound (every token re-reads all weights from RAM), which is
why "tokens per second" during decode is roughly RAM bandwidth / model size.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch

from .model import Transformer
from .prefix_cache import PrefixCache
from .sampler import Sampler, SamplingParams
from .tokenizer import StreamDecoder, Tokenizer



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


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0         # prompt tokens reused from the prefix cache
    completion_tokens: int = 0
    prefill_seconds: float = 0.0   # = time to first token (minus sampling, ~0)
    decode_seconds: float = 0.0

    @property
    def prefill_tps(self) -> float:
        computed = self.prompt_tokens - self.cached_tokens
        return computed / self.prefill_seconds if self.prefill_seconds else 0.0

    @property
    def decode_tps(self) -> float:
        # The first completion token comes from prefill, so decode produced n-1.
        n = self.completion_tokens - 1
        return n / self.decode_seconds if self.decode_seconds and n > 0 else 0.0

    def summary(self) -> str:
        cached = f" ({self.cached_tokens} cached)" if self.cached_tokens else ""
        return (f"prompt {self.prompt_tokens} tok{cached} @ {self.prefill_tps:.1f} tok/s "
                f"(TTFT {self.prefill_seconds * 1000:.0f} ms) | "
                f"output {self.completion_tokens} tok @ {self.decode_tps:.1f} tok/s")


@dataclass
class Chunk:
    text: str                           # new text since the previous chunk (may be "")
    token_id: int | None = None
    finish_reason: str | None = None    # set on the final chunk: "stop" or "length"
    stats: GenerationStats | None = None


class Engine:
    def __init__(self, model_dir: str | Path, dtype: str = "float32",
                 max_seq: int = 4096, threads: int | None = None,
                 prefill_chunk: int = 256, quant: str = "none",
                 prefix_cache_mb: int = 512):
        torch.set_num_threads(threads or DEFAULT_THREADS)
        self.model_dir = Path(model_dir)
        self.name = self.model_dir.name
        self.tokenizer = Tokenizer(model_dir)
        self.model = Transformer.load(model_dir, dtype=DTYPES[dtype], max_seq=max_seq,
                                       quant=quant)
        self.cfg = self.model.cfg
        self.prefill_chunk = prefill_chunk
        # Keeps KV caches of finished requests so a prompt that starts the same
        # way (e.g. the next chat turn) skips recomputing that part. 0 = off.
        self.prefix_cache = PrefixCache(self.model, prefix_cache_mb * 1024 * 1024)

        stop_ids = set(self.cfg.eos_token_ids)
        eos = self.tokenizer.token_id(self.tokenizer.eos_token)
        if eos is not None:
            stop_ids.add(eos)
        self.stop_ids = stop_ids

    @property
    def max_seq(self) -> int:
        return self.model.max_seq

    # ------------------------------------------------------------------
    def generate(self, prompt_ids: list[int], params: SamplingParams) -> Iterator[Chunk]:
        if not prompt_ids:
            raise ValueError("Prompt is empty")
        if len(prompt_ids) >= self.max_seq:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens; the limit is {self.max_seq - 1}")
        max_new = min(params.max_tokens, self.max_seq - len(prompt_ids))

        # Get a KV cache with room for this request, possibly already holding a
        # prefix of this prompt from an earlier request (Stage 4).
        t0 = time.perf_counter()
        cache, reused = self.prefix_cache.acquire(prompt_ids, len(prompt_ids) + max_new)
        history = list(prompt_ids)
        try:
            yield from self._run(prompt_ids, params, cache, reused, max_new, history, t0)
        finally:
            # Runs on normal finish, on error, and when the consumer stops early
            # (e.g. the HTTP client disconnected). history[:cache.length] is exactly
            # what the cache holds, so the entry is always consistent.
            self.prefix_cache.release(cache, history[:cache.length])

    def _run(self, prompt_ids, params, cache, reused, max_new, history, t0) -> Iterator[Chunk]:
        sampler = Sampler(params)
        decoder = StreamDecoder(self.tokenizer)
        stats = GenerationStats(prompt_tokens=len(prompt_ids), cached_tokens=reused)

        # ---- Prefill the part of the prompt that isn't cached yet, in chunks so a
        # long prompt doesn't need one gigantic [T x T] attention score matrix.
        tokens = torch.tensor(prompt_ids, dtype=torch.long)
        for s in range(reused, len(prompt_ids), self.prefill_chunk):
            logits = self.model.forward(tokens[s:s + self.prefill_chunk], cache, start=s)
        next_id = sampler(logits[-1], history)
        stats.prefill_seconds = time.perf_counter() - t0

        # ---- Decode loop.
        text, sent = "", 0          # all text generated / how much was yielded
        stops = [s for s in params.stop if s]
        hold = max((len(s) for s in stops), default=1) - 1
        finish = "length"
        t1 = time.perf_counter()
        while True:
            if next_id in self.stop_ids:
                finish = "stop"
                break
            stats.completion_tokens += 1
            history.append(next_id)
            text += decoder.push(next_id)

            # Stop strings: if one appears, cut the text right before it.
            if stops:
                window = max(0, sent - hold)
                hits = [i for i in (text.find(s, window) for s in stops) if i != -1]
                if hits:
                    text = text[:min(hits)]
                    finish = "stop"
                    break
            # Hold back the last few characters: they might be the start of a stop string.
            safe = len(text) - hold if stops else len(text)
            if safe > sent:
                yield Chunk(text[sent:safe], token_id=next_id)
                sent = safe

            if stats.completion_tokens >= max_new:
                break
            logits = self.model.forward(torch.tensor([next_id]), cache, start=cache.length)
            next_id = sampler(logits[-1], history)

        stats.decode_seconds = time.perf_counter() - t1
        yield Chunk(text[sent:], finish_reason=finish, stats=stats)

    # Convenience wrappers ------------------------------------------------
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
