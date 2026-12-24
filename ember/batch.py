"""One request's state for continuous batching (BUILD_LOG Stage 5).

A Sequence moves through:

    prefilling ──(last prompt chunk done: sample first token)──► decoding ──► finished
        prompt fed in chunks, cached prefix skipped                1 token per step

Engine.step() asks each sequence which tokens to feed (`next_tokens`), runs
one batched forward pass for all of them, and hands each its logits row
(`advance`). Everything per-request (sampling, stop strings, streaming text,
stats) lives here, so the engine only has to schedule.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch

from .model import KVCache
from .sampler import Sampler, SamplingParams
from .speculative import Acceptance
from .tokenizer import Tokenizer


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0         # prompt tokens reused from the prefix cache
    completion_tokens: int = 0
    prefill_seconds: float = 0.0   # arrival -> first token (time to first token)
    decode_seconds: float = 0.0    # first token -> finished
    spec_rounds: int = 0           # speculative decoding (Stage 6): rounds run,
    spec_drafted: int = 0          # tokens guessed by the drafter,
    spec_accepted: int = 0         # and guesses the target model accepted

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
        spec = ""
        if self.spec_drafted:
            spec = (f" | speculative: {self.spec_accepted}/{self.spec_drafted} guesses accepted "
                    f"({self.spec_accepted / self.spec_drafted:.0%}), "
                    f"{1 + self.spec_accepted / max(self.spec_rounds, 1):.1f} tok/round")
        return (f"prompt {self.prompt_tokens} tok{cached} @ {self.prefill_tps:.1f} tok/s "
                f"(TTFT {self.prefill_seconds * 1000:.0f} ms) | "
                f"output {self.completion_tokens} tok @ {self.decode_tps:.1f} tok/s{spec}")


@dataclass
class Chunk:
    text: str                           # new text since the previous chunk (may be "")
    token_id: int | None = None
    finish_reason: str | None = None    # set on the final chunk: "stop" or "length"
    stats: GenerationStats | None = None
    thinking: str = ""                  # new text of the model's thinking, which is not part of the answer (Step 104)


class Sequence:
    def __init__(self, prompt_ids: list[int], params: SamplingParams, *,
                 tokenizer: Tokenizer, stop_ids: set[int], max_seq: int,
                 on_chunk: Callable[[Chunk], None] | None = None):
        if not prompt_ids:
            raise ValueError("Prompt is empty")
        if len(prompt_ids) >= max_seq:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens; the limit is {max_seq - 1}")
        self.prompt = list(prompt_ids)
        self.params = params
        room = max_seq - len(prompt_ids)
        self.max_new = min(params.max_tokens, room) if params.max_tokens >= 0 else room      # -1: as long as there is room (Step 119b)
        self.stop_ids = set() if params.ignore_eos else stop_ids
        self.sampler = Sampler(params)
        self.decoder = tokenizer.decoder_for(prompt_ids)
        self.thought = 0                   # how much of the decoder's `thinking` was emitted (gpt-oss, Step 104)
        self.stats = GenerationStats(prompt_tokens=len(prompt_ids))

        # history[i] is the token at position i. `computed` = positions whose K/V
        # are in the cache (always equal to cache.length).
        self.history = list(prompt_ids)
        self.cache: KVCache | None = None
        self.computed = 0
        self.fill = len(prompt_ids)        # history[:fill] is read as a prompt (more after a pause, Step 94)
        # Speculative decoding (Steps 30, 107): the drafter's own state for this sequence, the recent acceptance
        # rate, and the guess for one position (length of the history then, token), compared without a check.
        self.draft = self.copy = None
        self.spec_acc, self.copy_acc = Acceptance(prior_weight=0.0), Acceptance()       # of the model's guesses, of copied ones (Step 110)
        self.spec_peek: tuple[int, list[int]] | None = None             # (tokens so far, the free guess)

        self.text, self.sent = "", 0       # generated text / how much was emitted
        self.stops = [s for s in params.stop if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1

        self.finish_reason: str | None = None
        self.cancelled = False
        self.on_chunk = on_chunk           # push-style output (server)
        self.outbox: list[Chunk] = []      # pull-style output (Engine.generate)
        self.owner = None                  # whoever submitted it (e.g. the HTTP request)
        self.t_arrival = time.perf_counter()
        self.t_first: float | None = None
        self.slot: int | None = None       # row in the engine's SeenTokens (Step 71), while running
        self.seen_done = 0                 # history[:seen_done] is marked in that row

    # ------------------------------------------------------------- state
    @property
    def prefilling(self) -> bool:
        return self.computed < self.fill

    @property
    def done(self) -> bool:
        return self.finish_reason is not None

    def next_tokens(self, budget: int) -> list[int]:
        """Tokens to feed this step: a prompt chunk, or the last sampled token."""
        if self.prefilling:
            return self.history[self.computed:min(self.computed + budget, self.fill)]
        return [self.history[-1]]          # sampled last step, not yet in the cache

    def advance(self, n_fed: int, logits: torch.Tensor) -> None:
        """Called after the forward pass with this sequence's last-token logits."""
        if self.feed(n_fed):
            self.take(self.sampler(logits, self.history))

    def feed(self, n_fed: int) -> bool:
        """n_fed tokens went through the model; True if a new token is due (not mid-prompt)."""
        self.computed += n_fed
        return not self.prefilling

    def take(self, token: int) -> None:
        """The token sampled for this step (the engine samples all sequences at once, Step 71)."""
        if self.t_first is None:
            self.t_first = time.perf_counter()
            self.stats.prefill_seconds = self.t_first - self.t_arrival
        self._accept(token)

    # ----------------------------------------------------------- output
    def _accept(self, token: int) -> None:
        if token in self.stop_ids:
            return self._finish("stop")
        self.stats.completion_tokens += 1
        self.history.append(token)
        self.text += self.decoder.push(token)

        # Stop strings: if one appears, cut the text right before it.
        if self.stops:
            window = max(0, self.sent - self.hold)
            hits = [i for i in (self.text.find(s, window) for s in self.stops) if i != -1]
            if hits:
                self.text = self.text[:min(hits)]
                return self._finish("stop")
        # Hold back the last few characters: they might be the start of a stop string.
        safe = max(self.sent, len(self.text) - self.hold) if self.stops else len(self.text)
        if safe > self.sent or len(getattr(self.decoder, "thinking", "")) > self.thought:
            self._emit(Chunk(self.text[self.sent:safe], token_id=token, thinking=self._new_thinking()))
            self.sent = safe
        if self.stats.completion_tokens >= self.max_new:
            self._finish("length")

    def _finish(self, reason: str) -> None:
        self.finish_reason = reason
        self.stats.decode_seconds = time.perf_counter() - (self.t_first or self.t_arrival)
        self._emit(Chunk(self.text[self.sent:], finish_reason=reason, stats=self.stats, thinking=self._new_thinking()))
        self.sent = len(self.text)

    def _new_thinking(self) -> str:
        text = getattr(self.decoder, "thinking", "")[self.thought:]
        self.thought += len(text)
        return text

    def _emit(self, chunk: Chunk) -> None:
        if self.on_chunk is not None:
            self.on_chunk(chunk)
        else:
            self.outbox.append(chunk)

    def drain(self) -> list[Chunk]:
        out, self.outbox = self.outbox, []
        return out

    def to_read(self) -> list[int]:
        """What must be in the KV cache before the next token: the prompt; after a pause also the reply so far."""
        return self.prompt if self.fill == len(self.prompt) else self.history[:self.fill]

    def cached_tokens(self) -> list[int]:
        """Exactly the tokens whose K/V are in the cache (for the prefix cache)."""
        return self.history[:self.computed]
