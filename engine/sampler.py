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


class Sampler:
    def __init__(self, params: SamplingParams):
        self.p = params
        self.rng = torch.Generator()
        if params.seed is not None:
            self.rng.manual_seed(params.seed)
        else:
            self.rng.seed()

    def __call__(self, logits: torch.Tensor, history: list[int]) -> int:
        """logits: float32 [V]; history: token ids seen so far (prompt + output)."""
        p = self.p
        logits = logits.clone()

        if p.repetition_penalty != 1.0 and history:
            seen = torch.tensor(sorted(set(history)), dtype=torch.long)
            vals = logits[seen]
            # Positive scores are divided, negative ones multiplied:
            # both make the token less likely.
            logits[seen] = torch.where(vals > 0, vals / p.repetition_penalty,
                                       vals * p.repetition_penalty)

        if p.temperature <= 0:
            return int(torch.argmax(logits))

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

        return int(torch.multinomial(probs / probs.sum(), 1, generator=self.rng))
