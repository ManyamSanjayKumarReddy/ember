"""Prefix caching: reuse keys/values already computed for the same start of a prompt.

The K/V stored for position p depend only on tokens 0..p, so if a new prompt starts with
tokens we've already processed, that part of the cache is valid as-is.

Stage 4 kept a short list of finished requests' caches. Since Step 54 the cache is made of
the KV pool's blocks themselves (vLLM's automatic prefix caching):
- every full block of 16 positions gets a fingerprint (its tokens + the previous block's
  fingerprint) as soon as it is computed, so requests running at the same time share them too;
- a finished request also leaves its partly filled last block, so a chat's next turn reuses
  every token of the previous one, not just whole blocks;
- a new prompt walks its blocks by fingerprint and shares every match (no compute, no copy),
  then the block with the longest common start after the last match;
- cached blocks nobody uses stay in the pool (oldest first) until it needs them, or until they
  exceed the budget.
The pool and the fingerprints live in model.BlockPool; this class decides what to register.
"""

from __future__ import annotations

from ..model.transformer import Transformer
from .blocks import BLOCK_SIZE, KVCache
from .state import SavedStates


TRIM_AHEAD = 128        # blocks


class PrefixCache:
    def __init__(self, model: Transformer, max_bytes: int, ram_bytes: int = 0, state_bytes: int = 0):
        """ram_bytes (Step 92): cached blocks that leave the pool go to RAM, up to this much, and come back when a
        prompt needs them. 0: they are forgotten.
        state_bytes (Step 123): RAM for the saved states of a hybrid model, which can only go on from one of them."""
        self.model = model
        self.max_bytes = max_bytes            # cap on cached blocks that nobody is using
        self.hits = self.lookups = 0
        self.store = None
        if ram_bytes > 0 and max_bytes > 0:
            from .store import KVStore
            self.store = KVStore(self.pool, ram_bytes)
            self.pool.spill = self.store.save
        self.states = SavedStates(state_bytes, self._has_kv, pin=model.device.type == "cuda") if model.cfg.hybrid and max_bytes > 0 else None
        self.last_tokens: list[int] = []      # tokens of the most recent release (for tests/debugging)

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0

    def _has_kv(self, digest: bytes) -> bool:
        return digest in self.pool.full or (self.store is not None and digest in self.store.host.full)

    @property
    def pool(self):
        return self.model.kv_pool()

    def nbytes(self) -> int:
        """Memory of cached blocks nobody is using (those in use count as the requests')."""
        return len(self.pool.idle) * self.pool.block_bytes()

    def n_cached(self) -> int:
        """Registered blocks, in use or not."""
        return len(self.pool.meta)

    def acquire(self, prompt: list[int], capacity: int) -> tuple[KVCache, int]:
        """Return (cache, n_reused): a cache whose first n_reused positions already hold correct
        K/V for prompt[:n_reused], allowed to grow to `capacity` positions."""
        cache = self.model.new_cache(capacity)
        if not self.enabled:
            return cache, 0
        self.lookups += 1
        if self.store is not None:
            self.store.restore(prompt)
        blocks, n, digests = self.pool.match(prompt)
        # Sampling needs logits for the last prompt token, and logits aren't cached, so that
        # token is always recomputed (into a copy of its block, if that block is cached).
        reuse = min(n, len(prompt) - 1)
        if self.states is not None:                     # Step 123: back to the last place whose state was saved
            known, reuse = reuse, 0
            cache.on_way = self.states.find(prompt, digests, known)
            if cache.on_way:
                cache.state.load(self.states.use(cache.on_way[0]))
                reuse = cache.state.length
            cache.lost = known - reuse
        if reuse == 0:
            return cache, 0
        self.hits += 1
        cache.blocks = [self.pool.share(b) for b in blocks[:-(-reuse // BLOCK_SIZE)]]
        cache.length = reuse
        cache.n_registered = min(len(digests), reuse // BLOCK_SIZE)
        cache.parent = digests[cache.n_registered - 1] if cache.n_registered else b""
        return cache, reuse

    def note(self, cache: KVCache, history: list[int], computed: int) -> None:
        """Register the full blocks among cache positions 0..computed-1 (history[:computed]) that
        aren't yet: called after every step, so concurrent requests can share them."""
        if not self.enabled:
            return
        pool = self.pool
        while (cache.n_registered + 1) * BLOCK_SIZE <= computed:
            i = cache.n_registered
            tokens = tuple(history[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE])
            cache.parent = pool.register(cache.blocks[i], cache.parent, tokens)
            cache.n_registered += 1

    def save_state(self, cache: KVCache, history: list[int]) -> None:
        """Keep a copy of a hybrid model's running state as it is now, after history[:cache.length] (call `note` before)."""
        n = cache.length
        if self.states is None or not n or cache.state.length != n or len(history) < n or cache.n_registered != n // BLOCK_SIZE:
            return
        self.states.save((cache.parent, tuple(history[n - n % BLOCK_SIZE:n])), cache.state)

    def release(self, cache: KVCache, tokens: list[int], places: list[int] = ()) -> None:
        """A request is done: register what its cache holds (`tokens` = exactly the tokens in
        cache[:len], including a partly filled last block), then give its blocks back. Cached
        ones stay findable until the pool needs them. places: where this prompt's states were saved."""
        if self.enabled and tokens:
            assert len(tokens) <= cache.length, (len(tokens), cache.length)
            self.note(cache, tokens, len(tokens))
            tail = len(tokens) % BLOCK_SIZE
            if tail:
                i = len(tokens) // BLOCK_SIZE
                self.pool.register(cache.blocks[i], cache.parent, tuple(tokens[i * BLOCK_SIZE:]))
            self.last_tokens = list(tokens)
            if self.states is not None and len(tokens) == cache.length:
                self.save_state(cache, tokens)
                # earlier states of this conversation that the next request will hardly go back to
                self.states.spent.update(n for n in cache.on_way if n in self.states.kept
                                         and self.states.kept[n].length not in places)
        cache.free()

    def trim(self) -> None:
        """Evict what exceeds the cache's budget. Once per step, after all of the step's `release`s: one save of many
        blocks costs far less than one per request (Step 93b). With a RAM store it makes some room ahead, so that
        requests ending one by one don't each cause a small save."""
        most = self.max_bytes // self.pool.block_bytes()
        if len(self.pool.idle) > most:
            self.pool.trim_idle(most - min(TRIM_AHEAD, most // 8) if self.store is not None else most)

    def evict_oldest(self) -> bool:
        """Forget the oldest unused cached block. False if there was none."""
        if not self.pool.idle:
            return False
        self.pool.unregister(next(iter(self.pool.idle)))
        return True

    def clear(self) -> None:
        """Forget every cached block (blocks in use stay with their requests)."""
        if self.store is not None:
            self.store.clear()
        if self.states is not None:
            self.states.clear()
        self._forget_pool()

    def put_away(self) -> None:
        """Every cached block leaves the pool, into RAM if there is a store (Step 92: the model goes to sleep)."""
        if self.store is not None:
            self.store.save(list(self.pool.idle))
            self.store.steps_wait()                     # the blocks count as free from here on
        self._forget_pool()

    def _forget_pool(self) -> None:
        pool = self.pool
        for b in list(pool.meta):
            pool.unregister(b)
