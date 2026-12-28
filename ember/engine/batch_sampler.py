"""Sampling every sequence of a step at once, where the logits are (BUILD_LOG Step 71).

`Sampler` (sampler.py) samples one sequence from a host copy of its logits row. With many users on a GPU that meant
copying every row of [B, 151936] to the host each step and B separate passes over it: ~1.4 ms per sequence per step
(Step 70). Here the whole step is a few batched operations on the device and **one** copy to the host: B token ids.

The distributions are exactly `Sampler.distribution`'s, row by row, with each row's own settings:
repetition penalty -> temperature -> top-k -> softmax -> top-p -> min-p -> renormalize; greedy rows take the argmax of
the penalized logits. Requests with a seed keep their own generator, so they go through `Sampler` (reproducible as
before); everything else draws from one generator on the device.

Repetition penalty needs the tokens each sequence has seen. `SeenTokens` keeps them on the device: one boolean row per
running sequence (slot), updated with one indexed write per step for every sequence's new tokens.
"""
from __future__ import annotations

import torch

from .sampler import Sampler, SamplingParams


def _dev(values, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """A small tensor from host values on `device` without waiting for the GPU (Step 80b): `torch.tensor(x,
    device="cuda")` copies with a stream synchronisation, which would wait for every step already queued and undo
    async scheduling. On a GPU the values go through pinned memory with a non-blocking copy instead."""
    t = torch.tensor(values, dtype=dtype)
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


class SeenTokens:
    """[slots, V] booleans on the device: which token ids each running sequence's history holds."""

    def __init__(self, slots: int, vocab: int, device: torch.device):
        self.mask = torch.zeros(slots, vocab, dtype=torch.bool, device=device)
        # Step 80b: `mask[rows, cols] = True` turns the Python True into a CPU tensor and copies it to the GPU from
        # ordinary memory, which waits for every queued step (sync debug mode found it). A device constant does not.
        self.true = torch.ones((), dtype=torch.bool, device=device)
        self.free = list(range(slots - 1, -1, -1))

    def take(self, clear: bool = True) -> int:
        """A free slot. clear=False: the caller clears it later with `clear` (Step 78: one call for many)."""
        slot = self.free.pop()
        if clear:
            self.mask[slot].zero_()
        return slot

    def clear(self, slots: list[int]) -> None:
        if slots:
            self.mask.index_fill_(0, _dev(slots, self.mask.device), False)

    def mark(self, rows: torch.Tensor, cols: torch.Tensor) -> None:
        """mask[rows, cols] = True, without a host-to-device copy (see __init__)."""
        self.mask.index_put_((rows, cols), self.true)

    def give_back(self, slot: int) -> None:
        self.free.append(slot)

    def update(self, slots: list[int], histories: list[list[int]], done: list[int]) -> list[int]:
        """Mark history[done[i]:] of each slot; returns the new `done` counts. One indexed write for all."""
        rows, cols = [], []
        for slot, hist, d in zip(slots, histories, done):
            new = hist[d:]
            rows += [slot] * len(new)
            cols += new
        if rows:
            dev = self.mask.device
            self.mark(_dev(rows, dev), _dev(cols, dev))
        return [len(h) for h in histories]


def _penalized(logits: torch.Tensor, pen: torch.Tensor | None, seen: torch.Tensor | None,
               seen_rows: torch.Tensor | None = None) -> torch.Tensor:
    """As Sampler._penalized for every row: seen tokens' positive scores divided by the row's penalty, negative ones
    multiplied (rows with penalty 1 unchanged). seen_rows (Step 86c): row i's seen tokens are seen[seen_rows[i]]
    (the whole SeenTokens mask, not a gathered copy of its rows)."""
    if seen is None or pen is None:
        return logits
    if logits.is_cuda and logits.is_contiguous() and logits.dim() == 2 and seen.is_contiguous():
        return _penalized_gpu(logits, pen, seen, seen_rows)
    if seen_rows is not None:
        seen = seen[seen_rows]
    p = pen[:, None]
    hit = seen & (pen != 1.0)[:, None]
    return torch.where(hit, torch.where(logits > 0, logits / p, logits * p), logits)


def _penalized_gpu(logits, pen, seen, seen_rows):
    """Step 86c: the same arithmetic as the torch version in one Triton kernel (ember/gpu/penalty.py)."""
    from ..gpu.penalty import penalize
    return penalize(logits, pen, seen, seen_rows)


def _sampled_probs(logits: torch.Tensor, params: list[SamplingParams]) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rows with temperature > 0 (penalty already applied): (probs [B, C], token ids [B, C] or None when C = V).
    When every row has top-k, only the top max(k) candidates are kept (C = max k); the rest would be -inf anyway."""
    dev, V = logits.device, logits.shape[-1]
    B = len(params)
    temp = _dev([p.temperature for p in params], dev, logits.dtype)
    ks = [p.top_k if 0 < p.top_k < V else 0 for p in params]
    x = logits / temp[:, None]
    idx = None
    if all(ks):
        kmax = max(ks)
        x, idx = torch.topk(x, kmax, dim=-1)                       # sorted, largest first
        kth = x.gather(1, _dev(ks, dev)[:, None] - 1)
        x = x.masked_fill(x < kth, float("-inf"))
    elif any(ks):
        kmax = max(ks)
        top = torch.topk(x, kmax, dim=-1).values
        k_t = _dev([max(k, 1) for k in ks], dev)
        kth = top.gather(1, k_t[:, None] - 1)
        kth = torch.where(_dev(ks, dev)[:, None] > 0, kth, torch.full_like(kth, float("-inf")))
        x = x.masked_fill(x < kth, float("-inf"))
    probs = torch.softmax(x, dim=-1)

    top_p = [p.top_p for p in params]
    if any(t < 1.0 for t in top_p):
        if idx is not None:                     # already sorted by topk
            sorted_probs, order = probs, None
        else:
            sorted_probs, order = torch.sort(probs, dim=-1, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        limit = _dev([t if t < 1.0 else float("inf") for t in top_p], dev, probs.dtype)
        remove = (cumulative - sorted_probs) > limit[:, None]       # tokens before it already reach top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probs = sorted_probs if order is None else torch.zeros_like(probs).scatter_(1, order, sorted_probs)

    min_p = _dev([p.min_p for p in params], dev, probs.dtype)
    if any(p.min_p > 0 for p in params):
        probs = probs.masked_fill(probs < min_p[:, None] * probs.max(dim=-1, keepdim=True).values, 0.0)
    return probs / probs.sum(dim=-1, keepdim=True), idx


def distributions(logits: torch.Tensor, params: list[SamplingParams], seen: torch.Tensor | None = None) -> torch.Tensor:
    """[B, V] probabilities each row draws from (greedy rows: all on the argmax), as Sampler.distribution. For tests."""
    B, V = logits.shape
    pen = _dev([p.repetition_penalty for p in params], logits.device, logits.dtype)
    x = _penalized(logits, pen, seen)
    out = torch.zeros_like(x)
    greedy = [i for i, p in enumerate(params) if p.temperature <= 0]
    if greedy:
        g = _dev(greedy, x.device)
        out[g, x[g].argmax(dim=-1)] = 1.0
    rest = [i for i, p in enumerate(params) if p.temperature > 0]
    if rest:
        r = _dev(rest, x.device)
        probs, idx = _sampled_probs(x[r], [params[i] for i in rest])
        out[r] = probs if idx is None else torch.zeros(len(rest), V, device=x.device, dtype=x.dtype).scatter_(1, idx, probs)
    return out


def sample(logits: torch.Tensor, params: list[SamplingParams], seen: torch.Tensor | None = None,
           generator: torch.Generator | None = None, samplers: list[Sampler] | None = None,
           histories: list[list[int]] | None = None, to_host: bool = True,
           seen_rows: torch.Tensor | None = None):
    """One token per row. logits: float32 [B, V] (any device); seen: [B, V] bool rows for the repetition penalty
    (None when no row has one). Rows whose params have a seed use samplers[i] (their own generator) on a host copy
    of that row and need histories[i]. to_host=False (Step 80b): the tokens as a tensor [B] on the logits' device,
    no copy to the host and no wait (no seeded rows then). seen_rows (Step 86c): `seen` is the whole SeenTokens mask
    and row i's flags are seen[seen_rows[i]]."""
    B = len(params)
    if logits.is_cuda and all(p.temperature <= 0 for p in params):
        # Step 88: every row greedy: one fused kernel over the logits as they are (bf16 from the decode graph, or
        # float32), penalty included; the same tokens as the path below
        from ..gpu.penalty import greedy
        pen = None if all(p.repetition_penalty == 1.0 for p in params) else \
            _dev([p.repetition_penalty for p in params], logits.device, torch.float32)
        toks = greedy(logits, pen, seen, seen_rows)
        return toks if not to_host else toks.tolist()
    tokens: list[int | None] = [None] * B
    pen = None if all(p.repetition_penalty == 1.0 for p in params) else \
        _dev([p.repetition_penalty for p in params], logits.device, logits.dtype)
    seeded = [i for i, p in enumerate(params) if p.seed is not None and p.temperature > 0]
    for i in seeded:                        # own generator: as before, on the host
        tokens[i] = samplers[i](logits[i].cpu(), histories[i])
    x = _penalized(logits, pen, seen, seen_rows)
    picks = []                              # (rows, device tensor of their tokens)
    greedy = [i for i, p in enumerate(params) if p.temperature <= 0]
    if greedy:
        rows = greedy if len(greedy) < B else None
        sub = x if rows is None else x[_dev(rows, x.device)]
        picks.append((greedy, sub.argmax(dim=-1)))
    rest = [i for i, p in enumerate(params) if p.temperature > 0 and p.seed is None]
    if rest:
        sub = x[_dev(rest, x.device)]
        probs, idx = _sampled_probs(sub, [params[i] for i in rest])
        drawn = torch.multinomial(probs, 1, generator=generator)
        picks.append((rest, (drawn if idx is None else idx.gather(1, drawn))[:, 0]))
    if not to_host:
        assert not seeded, "seeded rows sample on the host"
        if len(picks) == 1:
            return picks[0][1]
        out = torch.empty(B, dtype=torch.long, device=logits.device)
        for r, t in picks:
            out[_dev(r, logits.device)] = t
        return out
    if picks:
        flat = torch.cat([t for _, t in picks]).tolist()          # the one copy to the host
        rows = [i for r, _ in picks for i in r]
        for i, t in zip(rows, flat):
            tokens[i] = t
    return tokens
