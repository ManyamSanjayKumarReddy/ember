"""Prefix cache tests (BUILD_LOG Stage 4; blocks with fingerprints since Step 54).

Run:  python tests/kv/test_prefix_cache.py      (uses SmolLM, ~1 minute)
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember import Engine, SamplingParams  # noqa: E402

MODEL = os.environ.get("MODEL", str(ROOT / "models/SmolLM2-135M-Instruct"))
GREEDY = SamplingParams(temperature=0, max_tokens=40)
_engines: dict = {}


def engine(cache_mb: int) -> Engine:
    if cache_mb not in _engines:
        _engines[cache_mb] = Engine(MODEL, prefix_cache_mb=cache_mb)
    _engines[cache_mb].prefix_cache.clear()
    return _engines[cache_mb]


def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def first_logits(eng: Engine, prompt: list[int]) -> torch.Tensor:
    """Logits for the first generated token, going through the cache machinery."""
    cache, reused = eng.prefix_cache.acquire(prompt, len(prompt) + 1)
    t = torch.tensor(prompt)
    logits = eng.model.forward(t[reused:], cache, start=reused)
    eng.prefix_cache.release(cache, prompt)
    eng.prefix_cache.trim()
    return logits[-1], reused


def test_multi_turn_chat_matches_no_cache():
    cached, plain = engine(256), engine(0)
    convo = [{"role": "system", "content": "You are concise."}]
    for turn, question in enumerate(["What is 2+2?", "And times 10?", "Name a prime number."]):
        convo.append({"role": "user", "content": question})
        ids = cached.tokenizer.encode_chat(convo)
        in_cache = len(cached.prefix_cache.last_tokens) if turn else 0
        text_c, last_c = cached.complete(convo, GREEDY)
        text_p, last_p = plain.complete(convo, GREEDY)
        print(f"turn {turn}: prompt {len(ids)} tok, {in_cache} in cache, "
              f"{last_c.stats.cached_tokens} reused | same text: {text_c == text_p}")
        assert text_c == text_p, (text_c, text_p)
        # Everything the previous turn left in the cache (prompt + reply) must be
        # reused. This also proves the chat template re-encodes the reply to the
        # exact tokens that were generated.
        assert last_c.stats.cached_tokens == in_cache, (last_c.stats.cached_tokens, in_cache)
        assert last_p.stats.cached_tokens == 0
        convo.append({"role": "assistant", "content": text_c})


def test_logits_identical_with_reuse():
    eng, ref = engine(256), engine(0)
    a = eng.tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 4)
    b = a + eng.tokenizer.encode(" Then it ran into the forest", add_special_tokens=False)
    first_logits(eng, a)                       # fills the cache with prompt a
    got, reused = first_logits(eng, b)         # b starts with a
    want, _ = first_logits(ref, b)
    diff = (got - want).abs().max().item()
    print(f"reused {reused}/{len(b)} tokens, max logit diff {diff:.1e}")
    assert reused == len(a)
    assert diff < 1e-3


def test_branches_share_system_prompt_without_clobbering():
    eng = engine(256)
    system = eng.tokenizer.encode("You are a helpful assistant who answers briefly.")  # 9 tokens
    # B shares only the start of A's first block: it reuses those positions from that block
    # (a partial match) and must copy it before writing its own tokens into it, leaving A's intact.
    conv_a = system + eng.tokenizer.encode(" Question A: tell me about the ocean and the sky and"
                                           " the mountains and rivers and forests and deserts"
                                           " and all the animals living there", add_special_tokens=False)
    conv_b = system + eng.tokenizer.encode(" Question B: what is red?", add_special_tokens=False)
    first_logits(eng, conv_a)
    _, reused_b = first_logits(eng, conv_b)    # shares only the system prompt -> copy
    shared = common_prefix_len(conv_a, conv_b)    # the system prompt + " Question"
    assert len(system) <= shared < len(conv_a) // 2
    assert reused_b == shared, (reused_b, shared)
    _, reused_a = first_logits(eng, conv_a)    # A's entry must still be intact
    print(f"cached blocks {eng.prefix_cache.n_cached()}, B reused {reused_b}, A again reused {reused_a}")
    assert reused_a == len(conv_a) - 1         # everything except the last token


def test_cancelled_generation_leaves_valid_entry():
    eng, ref = engine(256), engine(0)
    prompt = eng.tokenizer.encode_chat([{"role": "user", "content": "Tell me a long story."}])
    gen = eng.generate(prompt, SamplingParams(temperature=0, max_tokens=100))
    for i, _ in enumerate(gen):
        if i == 5:
            break
    gen.close()                                # what the server does on disconnect
    tokens = eng.prefix_cache.last_tokens
    assert len(tokens) > len(prompt)
    probe = tokens + eng.tokenizer.encode(" and then", add_special_tokens=False)
    got, reused = first_logits(eng, probe)
    want, _ = first_logits(ref, probe)
    print(f"after cancel: {len(tokens)} tok cached, reused {reused}, "
          f"diff {(got - want).abs().max().item():.1e}")
    assert reused == len(tokens)
    assert (got - want).abs().max().item() < 1e-3


def test_eviction_respects_budget():
    eng = engine(256)
    pool = eng.model.kv_pool()   # an empty paged cache takes no memory (Step 53): size 200 positions
    eng.prefix_cache.max_bytes = 3 * pool.blocks_for(200) * pool.block_bytes()
    for i in range(10):
        first_logits(eng, eng.tokenizer.encode(f"Document number {i}: " + "words " * 150))
    print(f"unused cached blocks {len(pool.idle)}, "
          f"{eng.prefix_cache.nbytes() / 2**20:.1f} MB of {eng.prefix_cache.max_bytes / 2**20:.1f} MB")
    assert eng.prefix_cache.nbytes() <= eng.prefix_cache.max_bytes
    assert len(pool.idle) > 0
    last = eng.tokenizer.encode("Document number 9: " + "words " * 150)
    assert first_logits(eng, last)[1] == len(last) - 1     # the newest document is still cached


def test_walk_stops_exactly_where_prompts_differ():
    """Step 54: a prompt equal to a cached one except at position 40 (inside block 2) reuses
    blocks 0-1 by fingerprint plus the first 8 positions of block 2 (a partial match), and
    gets the same logits as without the cache."""
    eng, ref = engine(256), engine(0)
    a = eng.tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 7)[:60]
    first_logits(eng, a)
    b = a[:40] + [a[40] + 1] + a[41:]
    got, reused = first_logits(eng, b)
    want, _ = first_logits(ref, b)
    print(f"differs at 40: reused {reused}, max logit diff {(got - want).abs().max():.1e}")
    assert reused == 40 and (got - want).abs().max() < 1e-3


def test_running_requests_share_blocks():
    """Step 54: a request arriving while another with the same 40-token start is still running
    shares its 2 full blocks (the same physical blocks), and its text is unchanged."""
    eng = engine(256)
    start = eng.tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 7)[:40]
    a_ids = start + eng.tokenizer.encode(" Once upon a time", add_special_tokens=False)
    b_ids = start + eng.tokenizer.encode(" In a galaxy far away", add_special_tokens=False)
    params = SamplingParams(temperature=0, max_tokens=12)
    alone_b = "".join(c.text for c in eng.generate(b_ids, params))
    eng.prefix_cache.clear()
    a, b = eng.new_sequence(a_ids, params), eng.new_sequence(b_ids, params)
    eng.submit(a)
    while a.prefilling:
        eng.step()
    eng.submit(b)
    while b.cache is None:                       # admits b (a chained step, Step 80b, admits on the step after)
        eng.step()
    shared = b.cache.blocks[:2] == a.cache.blocks[:2]
    while eng.has_work():
        eng.step()
    text_b = "".join(c.text for c in b.drain())
    print(f"b reused {b.stats.cached_tokens} tokens while a was running; same blocks: {shared}; "
          f"same text as alone: {text_b == alone_b}")
    assert b.stats.cached_tokens == 32 and shared and text_b == alone_b



def test_admission_waits_for_shared_prefix():
    """Step 80e: requests arriving together that share a long start. The second waits while the first prefills it,
    then reuses it; an unrelated request is not held up. Texts are unchanged."""
    import ember.engine.engine as ee
    eng = Engine(MODEL, prefix_cache_mb=256, prefill_chunk=128)
    start = eng.tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 60)[:600]
    a_ids = start + eng.tokenizer.encode(" Once upon a time", add_special_tokens=False)
    b_ids = start + eng.tokenizer.encode(" In a galaxy far away", add_special_tokens=False)
    c_ids = eng.tokenizer.encode("Write a haiku about rain.")
    params = SamplingParams(temperature=0, max_tokens=8)
    alone = ["".join(x.text for x in eng.generate(ids, params)) for ids in (a_ids, b_ids, c_ids)]
    results = {}
    for wait in (ee.PREFIX_WAIT_MIN, 0):
        ee.PREFIX_WAIT_MIN = wait
        eng.prefix_cache.clear()
        seqs = [eng.new_sequence(ids, params) for ids in (a_ids, b_ids, c_ids)]
        eng.async_steps = False                  # admission on every step, to look at step 1
        while eng.has_work():                    # a chained step left over from generate()
            eng.step()
        for s in seqs:
            eng.submit(s)
        eng.step()
        admitted_together = [s.cache is not None or s.done for s in seqs]      # (since Step 136 c is read at once, and its reply is empty)
        while eng.has_work():
            eng.step()
        texts = ["".join(x.text for x in s.drain()) for s in seqs]
        results[wait] = (seqs[1].stats.cached_tokens, admitted_together, texts == alone)
        print(f"wait {wait}: b reused {seqs[1].stats.cached_tokens}; admitted in step 1 {admitted_together}; "
              f"texts as alone: {texts == alone}")
    ee.PREFIX_WAIT_MIN = 256
    reused, together, same = results[256]
    assert reused >= 576 and together == [True, False, True] and same
    assert results[0][0] == 0 and results[0][2]

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
