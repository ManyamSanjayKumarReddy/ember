"""Choosing the next token from the model's logits.

The model outputs one score ("logit") per vocabulary entry. Sampling turns
those scores into a single chosen token. Order of operations matters and
follows what most engines (HF, vLLM, llama.cpp) do:

  repetition penalty -> temperature -> top-k -> top-p -> min-p -> random draw
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.7      # 0 => greedy (always pick the most likely token)
    top_k: int = 0                # keep only the k most likely tokens (0 = off)
    top_p: float = 1.0            # keep the smallest set whose probability sums to p
    min_p: float = 0.0            # drop tokens less likely than min_p * P(best token)
    repetition_penalty: float = 1.0  # >1 discourages repeating earlier tokens
    max_tokens: int = 512
    stop: list[str] = field(default_factory=list)  # stop when any of these strings appear
    seed: int | None = None
    tool_types: dict | None = None      # their parameters' schemas: function -> {parameter: schema} (Step 123b)
    tools: tuple[str, ...] = ()   # names of the functions the model may call (Step 120a); the prompt describes them
    ignore_eos: bool = False      # don't stop at end-of-sequence; only max_tokens ends it (benchmarks, Step 70)


class Sampler:
    def __init__(self, params: SamplingParams):
        self.p = params
        self.rng = torch.Generator()
        if params.seed is not None:
            self.rng.manual_seed(params.seed)
        else:
            self.rng.seed()

    def __call__(self, logits: torch.Tensor, history: list[int]) -> int:
        """Pick the next token. logits: float32 [V]; history: token ids so far."""
        if self.p.temperature <= 0:
            return int(torch.argmax(self._penalized(logits, history)))
        return self.draw(self.distribution(logits, history))

    def draw(self, probs: torch.Tensor) -> int:
        return int(torch.multinomial(probs, 1, generator=self.rng))

    def distribution(self, logits: torch.Tensor, history: list[int]) -> torch.Tensor:
        """The exact probabilities this sampler draws from (sums to 1).

        Greedy (temperature 0) is the distribution with all probability on the
        top token. Speculative decoding (Stage 6) needs these distributions to
        decide which draft tokens to accept.
        """
        p = self.p
        logits = self._penalized(logits, history)
        if p.temperature <= 0:
            probs = torch.zeros_like(logits)
            probs[torch.argmax(logits)] = 1.0
            return probs

        logits = logits / p.temperature

        if p.top_k > 0 and p.top_k < logits.shape[-1]:
            kth = torch.topk(logits, p.top_k).values[-1]
            logits[logits < kth] = float("-inf")

        probs = torch.softmax(logits, dim=-1)

        if p.top_p < 1.0:
            sorted_probs, order = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            # Remove a token if the tokens *before* it already reach top_p.
            remove = (cumulative - sorted_probs) > p.top_p
            sorted_probs[remove] = 0.0
            probs = torch.zeros_like(probs).scatter_(0, order, sorted_probs)

        if p.min_p > 0.0:
            probs[probs < p.min_p * probs.max()] = 0.0

        return probs / probs.sum()

    def _penalized(self, logits: torch.Tensor, history: list[int]) -> torch.Tensor:
        logits = logits.clone()
        if self.p.repetition_penalty != 1.0 and history:
            seen = torch.tensor(sorted(set(history)), dtype=torch.long)
            vals = logits[seen]
            # Positive scores are divided, negative ones multiplied:
            # both make the token less likely.
            logits[seen] = torch.where(vals > 0, vals / self.p.repetition_penalty,
                                       vals * self.p.repetition_penalty)
        return logits
