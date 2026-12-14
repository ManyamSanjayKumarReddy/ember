"""Prefix caching: reuse KV caches from earlier requests (BUILD_LOG Stage 4).

The K/V stored for position p depend only on tokens 0..p, so if a new prompt
starts with tokens we've already processed, that part of the cache is valid
as-is. We keep a few finished caches around and, for each new prompt, start
from the one sharing the longest prefix.

This is the simplest form of the idea: a short LRU list of entries.
vLLM (hashed blocks) and SGLang (radix tree) do the same thing at a larger scale.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import KVCache, Transformer


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Entry:
    tokens: list[int]   # tokens whose K/V are in cache[:, :len(tokens)]
    cache: KVCache


class PrefixCache:
    def __init__(self, model: Transformer, max_bytes: int):
        self.model = model
        self.max_bytes = max_bytes
        self.entries: list[Entry] = []      # least recently used first
        self.hits = self.lookups = 0

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0

    def nbytes(self) -> int:
        return sum(e.cache.nbytes() for e in self.entries)

    def acquire(self, prompt: list[int], capacity: int) -> tuple[KVCache, int]:
        """Return (cache, n_reused): a cache whose first n_reused positions already
        hold correct K/V for prompt[:n_reused], with room for `capacity` positions."""
        self.lookups += 1
        best, best_len = None, 0
        for e in self.entries:
            n = common_prefix_len(e.tokens, prompt)
            if n > best_len:
                best, best_len = e, n
        # Sampling needs logits for the last prompt token, and logits aren't
        # cached, so that token is always recomputed.
        reuse = min(best_len, len(prompt) - 1)
        if best is None or reuse == 0:
            return self.model.new_cache(capacity), 0

        self.hits += 1
        if 2 * best_len >= len(best.tokens):
            # The prompt continues most of this entry (typical chat turn):
            # take its cache over; the part after `reuse` will be overwritten.
            self.entries.remove(best)
            cache = best.cache
            cache.length = reuse
            cache.ensure_capacity(capacity, self.model.max_seq)
        else:
            # Only a short shared start (e.g. the same system prompt in another
            # conversation): share that part's blocks (Step 53: no copy; copy-on-write
            # keeps the other entry intact) so it stays usable.
            cache = best.cache.copy_prefix(reuse, max(capacity, reuse + 1))
            self.entries.remove(best)
            self.entries.append(best)            # mark as recently used
        return cache, reuse

    def release(self, cache: KVCache, tokens: list[int]) -> None:
        """Store a finished cache. `tokens` must be exactly the tokens in cache[:, :len]."""
        if not self.enabled or not tokens:
            return
        assert len(tokens) <= cache.max_seq
        # An entry that is a prefix of the new one is now redundant.
        self.entries = [e for e in self.entries
                        if common_prefix_len(e.tokens, tokens) < len(e.tokens)]
        self.entries.append(Entry(list(tokens), cache))
        while self.entries and self.nbytes() > self.max_bytes:
            self.entries.pop(0)                  # evict least recently used

    def evict_oldest(self) -> bool:
        """Drop the least recently used entry (its blocks go back to the pool unless a running
        request shares them). False if there was none."""
        if not self.entries:
            return False
        self.entries.pop(0)
        return True

    def clear(self) -> None:
        self.entries.clear()
