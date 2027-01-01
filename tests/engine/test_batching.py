"""Continuous batching tests (BUILD_LOG Stage 5).

Run:  python tests/engine/test_batching.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember import Engine, SamplingParams  # noqa: E402

MODEL = os.environ.get("MODEL", str(ROOT / "models/SmolLM2-135M-Instruct"))
QUESTIONS = ["What is the capital of France?", "Write a haiku about rain.",
             "List three colors.", "Why is the sky blue? Explain in detail please."]


def run_together(eng: Engine, prompts, params, stagger=0):
    """Submit all prompts, step the engine until all finish. With stagger > 0,
    request i only joins after i*stagger steps (requests arriving over time)."""
    seqs = [eng.new_sequence(p, params) for p in prompts]
    steps = 0
    while not all(s.done for s in seqs):
        for i, s in enumerate(seqs):
            if steps == i * stagger:
                eng.submit(s)
        eng.step()
        steps += 1
    return ["".join(c.text for c in s.drain()) for s in seqs], steps


def check(quant: str, stagger: int):
    # Exact W8A16: with W8A8 prompts the text can differ by batch (alone, a prompt runs in the
    # Rust layers; in a mixed batch through PyTorch; a last-bit difference can flip an int8
    # rounding, BUILD_LOG Step 36). This test is about the scheduler, so keep the math exact.
    eng = Engine(MODEL, quant=quant, prefix_cache_mb=0, prefill="w8a16")
    params = SamplingParams(temperature=0, max_tokens=48)
    prompts = [eng.tokenizer.encode_chat([{"role": "user", "content": q}]) for q in QUESTIONS]
    alone = [eng.complete([{"role": "user", "content": q}], params)[0] for q in QUESTIONS]
    together, steps = run_together(eng, prompts, params, stagger)
    same = [a == b for a, b in zip(alone, together)]
    print(f"quant={quant} stagger={stagger}: {sum(same)}/{len(same)} identical, {steps} steps")
    for a, b, ok in zip(alone, together, same):
        if not ok:
            print(f"   alone:    {a!r}\n   together: {b!r}")
    return same


def test_batched_greedy_matches_sequential():
    for quant in ("none", "int8"):
        for stagger in (0, 3):
            assert all(check(quant, stagger))


def test_more_requests_than_slots():
    eng = Engine(MODEL, quant="int8", prefix_cache_mb=0, max_batch=2)
    params = SamplingParams(temperature=0, max_tokens=16)
    prompts = [eng.tokenizer.encode_chat([{"role": "user", "content": q}]) for q in QUESTIONS]
    texts, steps = run_together(eng, prompts, params)
    print(f"max_batch=2, 4 requests: all finished in {steps} steps")
    assert all(texts) and not eng.has_work()


def test_short_prompt_among_long_ones(monkeypatch):
    """Step 136: a short prompt that comes behind long ones is read at once, the long ones go on, and nobody's text changes."""
    import ember.engine.engine as ee
    eng = Engine(MODEL, prefix_cache_mb=0, prefill_chunk=128, max_batch=8)
    words = eng.tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 90)
    long, short = [words[i:i + 800] for i in (0, 3)], eng.tokenizer.encode("Write a haiku about rain.")
    params = SamplingParams(temperature=0, max_tokens=6)
    alone = [run_together(eng, [p], params)[0][0] for p in (*long, short)]
    steps = {}
    for share in (0, 4):
        monkeypatch.setattr(ee, "QUICK_SHARE", share)
        seqs = [eng.new_sequence(p, params) for p in (*long, short)]
        for s in seqs[:2]:
            eng.submit(s)
        eng.step()
        eng.submit(seqs[2])
        n, at = 0, seqs[0].computed
        while seqs[2].prefilling:
            eng.step()
            n += 1
        assert seqs[0].computed >= min(800, at + 90 * n)            # the oldest keeps three quarters of every step
        while eng.has_work():
            eng.step()
        steps[share] = n
        assert ["".join(c.text for c in s.drain()) for s in seqs] == alone
    print("steps until the short prompt was read:", steps)
    assert steps[4] == 1 < steps[0]


def test_cancel_one_of_many():
    eng = Engine(MODEL, quant="int8", prefix_cache_mb=0)
    params = SamplingParams(temperature=0, max_tokens=30)
    prompts = [eng.tokenizer.encode_chat([{"role": "user", "content": q}]) for q in QUESTIONS]
    seqs = [eng.new_sequence(p, params) for p in prompts]
    for s in seqs:
        eng.submit(s)
    for _ in range(5):
        eng.step()
    seqs[1].cancelled = True
    while eng.has_work():
        eng.step()
    done = [s.done for s in seqs]
    print(f"after cancelling #1: finished = {done}, running = {len(eng.running)}")
    assert done == [True, False, True, True]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
