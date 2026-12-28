"""Who guesses the next tokens (BUILD_LOG Step 107). The engine checks the guesses; nothing here can change the output,
only how fast it comes.

A drafter has:
  costs_time            False: guessing is free, so the engine looks at the guesses before deciding whether to check them
  propose(seqs, ks)     up to ks[i] guesses for each sequence, following its history
  at_once               True: all guesses of a round come out of one step, more guesses take no longer
  keep(seq, n)          after the check: seq.history[:n] is what the target has read; forget guesses beyond it
  forget()              the device's memory is about to go (sleep): no cached conversations any more
  retire(seq), trim()   the sequence leaves the engine; end of a step
  warmup()              compile and record now what serving will need
"""
from __future__ import annotations

import torch

from ..engine.batch_sampler import SeenTokens, _dev, sample
from ..engine.sampler import SamplingParams
from ..kv.prefix_cache import PrefixCache
from ..model.graphs import GRAPH_SIZES
from ..model.transformer import Transformer
from .accept import NgramText


class NgramDrafter:
    """Copies what followed the same words earlier in the text."""
    costs_time, at_once = False, False

    def propose(self, seqs: list, ks: list[int]) -> list[list[int]]:
        out = []
        for s, k in zip(seqs, ks):
            if s.copy is None:
                s.copy = NgramText()
            out.append(s.copy.propose(s.history, k))
        return out

    def keep(self, seq, n: int) -> None:
        pass

    def retire(self, seq) -> None:
        seq.copy = None

    def trim(self) -> None:
        pass

    def forget(self) -> None:
        pass

    def warmup(self) -> None:
        pass


class _DraftState:
    """A sequence's place in the draft model: its KV cache holds history[:computed]."""

    def __init__(self, cache, computed: int):
        self.cache, self.computed = cache, computed


class ModelDrafter:
    """A smaller model with the target's tokenizer. Its guesses are its first choice (after the request's repetition
    penalty, as the target applies it), for all sequences at once."""
    costs_time, at_once = True, False

    def __init__(self, model: Transformer, seen: SeenTokens, vocab: int, prefix_cache_mb: int, chunk: int):
        """seen: the engine's; its rows are up to date with the histories when `propose` is called. vocab: the target's
        score table; guesses come from the entries both models have (the rest is padding)."""
        self.V = min(vocab, model.cfg.vocab_size)
        self.model, self.seen, self.chunk = model, seen, chunk
        self.prefix_cache = PrefixCache(model, prefix_cache_mb * 1024 * 1024)
        self.caught_up = True               # the last propose had only a token or two per sequence to read first

    def _open(self, seq) -> bool:
        pool = self.model.kv_pool()
        if pool.n_free < pool.blocks_for(len(seq.prompt) + seq.max_new) + sum(
                s.draft.cache.blocks_needed(len(s.prompt) + s.max_new) for s in self.open if s is not seq):
            return False                    # no room: this sequence goes without guesses
        cache, n = self.prefix_cache.acquire(seq.history, len(seq.prompt) + seq.max_new)
        seq.draft = _DraftState(cache, n)
        return True

    @torch.inference_mode()
    def propose(self, seqs: list, ks: list[int]) -> list[list[int]]:
        self.open = [s for s in seqs if s.draft is not None]
        act = []
        for i, (s, k) in enumerate(zip(seqs, ks)):
            if k > 0 and (s.draft is not None or self._open(s)):
                if s not in self.open:
                    self.open.append(s)
                act.append(i)
        out: list[list[int]] = [[] for _ in seqs]
        if not act:
            return out
        # Read what the draft model has not seen: the prompt on the first round, tokens of plain steps, and always the
        # last token. As many sequences as fit into each step; the last tokens of all of them in one step of their own.
        self.caught_up = all(len(seqs[i].history) - seqs[i].draft.computed <= 2 for i in act)
        behind = [seqs[i] for i in act if len(seqs[i].history) - seqs[i].draft.computed > 8]
        while behind:
            room, batch = self.chunk, []
            for s in behind:
                part = s.history[s.draft.computed:min(s.draft.computed + room, len(s.history) - 1)]
                if part:
                    batch.append((part, s.draft.cache, s.draft.computed))
                    s.draft.computed += len(part)
                    room -= len(part)
            self.model.forward_batch(batch, on_device=True)
            behind = [s for s in behind if s.draft.computed < len(s.history) - 1]
        logits = self.model.forward_batch([(seqs[i].history[seqs[i].draft.computed:], seqs[i].draft.cache,
                                            seqs[i].draft.computed) for i in act], on_device=True)
        for i in act:
            seqs[i].draft.computed = len(seqs[i].history)
        pens = [seqs[i].params.repetition_penalty for i in act]
        mask = None
        if any(p != 1.0 for p in pens):
            mask = self.seen.mask[:, :self.V][_dev([seqs[i].slot for i in act], logits.device)]      # a copy: guesses are marked in it
        greedy = [SamplingParams(temperature=0, repetition_penalty=p) for p in pens]
        steps = []                                      # (sequences, their guesses on the device)
        for depth in range(1, max(ks) + 1):
            toks = sample(logits[:, :self.V], greedy, mask, to_host=False)
            steps.append((act, toks))
            on = [j for j, i in enumerate(act) if ks[i] > depth]
            if not on:
                break
            if mask is not None:
                mask.index_put_((torch.arange(len(act), device=mask.device), toks), self.seen.true)
            if len(on) < len(act):
                pick = _dev(on, toks.device)
                act, greedy, toks = [act[j] for j in on], [greedy[j] for j in on], toks[pick]
                mask = mask[pick] if mask is not None else None
            logits = self.model.forward_batch([([0], seqs[i].draft.cache, seqs[i].draft.computed) for i in act],
                                              on_device=True, tokens_dev=toks)
            for i in act:
                seqs[i].draft.computed += 1
        flat = torch.cat([t for _, t in steps]).tolist()          # the one copy to the host
        at = 0
        for who, _ in steps:
            for i in who:
                out[i].append(flat[at])
                at += 1
        return out

    def keep(self, seq, n: int) -> None:
        d = seq.draft
        if d is not None and d.computed > n:
            d.computed = d.cache.length = n

    def retire(self, seq) -> None:
        if seq.draft is not None:
            self.prefix_cache.release(seq.draft.cache, seq.history[:seq.draft.computed])
            seq.draft = None

    def trim(self) -> None:
        self.prefix_cache.trim()

    def forget(self) -> None:
        self.prefix_cache.clear()

    def warmup(self) -> None:
        """Every graph size, then steps without a graph (Engine.warmup's shapes). Step 108: without it the first users of
        a new size waited up to 1 s for the draft model's compilation."""
        m = self.model
        if m.device.type != "cuda":
            return
        full = [1001] * (self.chunk // 1001)            # Step 111: a whole chunk, for the largest row bucket of the 4-bit kernels (32 prompts at once)
        shapes = [[n] for n in GRAPH_SIZES] + [[125] * 6, [125] * 17, [1001], [2048], full]
        for shape in shapes:
            room = m.kv_pool().n_free >= sum(m.kv_pool().blocks_for(n) for n in shape)
            if shape and room and max(shape) < m.max_seq and sum(shape) <= self.chunk:
                m.forward_batch([(list(range(10, 10 + n)), m.new_cache(), 0) for n in shape], on_device=True)
