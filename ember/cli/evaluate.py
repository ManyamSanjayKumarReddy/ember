"""Perplexity: how well does the model predict real text?

For each position the model assigns a probability to the *actual* next token.
Perplexity = exp(average of -log(probability)). If the model were always 100%
sure and right, it would be 1.0; a perplexity of 10 means the model is about as
uncertain as choosing among 10 equally likely tokens. We use it to check that
quantization didn't damage the model: the number should barely move.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..model.transformer import Transformer


@torch.inference_mode()
def perplexity(model: Transformer, ids: list[int], window: int = 512) -> dict:
    total_nll, total_tokens = 0.0, 0
    # Non-overlapping windows; each is scored independently with a fresh cache.
    for s in range(0, len(ids) - 1, window):
        chunk = torch.tensor(ids[s:s + window + 1])
        if len(chunk) < 2:
            break
        inputs, targets = chunk[:-1], chunk[1:]
        logits = model.forward(inputs, model.new_cache(len(inputs)), start=0, all_logits=True)
        total_nll += F.cross_entropy(logits, targets, reduction="sum").item()
        total_tokens += len(targets)
    return {"ppl": math.exp(total_nll / total_tokens), "tokens": total_tokens}
