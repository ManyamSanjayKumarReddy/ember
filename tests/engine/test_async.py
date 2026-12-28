"""Step 80b: async scheduling (the next decode step launched before this step's tokens are handled) changes no
output. Same engine, chaining on and off; greedy and sampled rows, stop tokens, stop strings, max_tokens, the
repetition penalty, requests arriving over time, the prefix cache on.

    python tests/engine/test_async.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember import Engine, SamplingParams  # noqa: E402

MODEL = os.environ.get("MODEL", os.environ.get("SMOLLM", str(ROOT / "models/SmolLM2-135M-Instruct")))
QUESTIONS = ["What is the capital of France?", "Write a haiku about rain.", "List three colors.",
             "Why is the sky blue? Explain in detail please.", "Count from one to ten.", "Say hi."]
DEVICE = os.environ.get("DEVICE", "cpu")


def run(eng: Engine, prompts, params_list, stagger: int, chain: bool):
    eng.async_steps = chain
    eng.gen.manual_seed(1234)
    eng.prefix_cache.clear()
    before = eng.chained_steps
    seqs = [eng.new_sequence(p, params_list[i % len(params_list)]) for i, p in enumerate(prompts)]
    steps = 0
    while not all(s.done for s in seqs) or eng.has_work():
        for i, s in enumerate(seqs):
            if steps == i * stagger:
                eng.submit(s)
        eng.step()
        steps += 1
    texts = ["".join(c.text for c in s.drain()) for s in seqs]
    return texts, [s.finish_reason for s in seqs], eng.chained_steps - before


def test_async_matches_sync():
    # The GPU (through CUDA graphs) in float32: a stopped sequence's wasted row keeps a batch one row bigger for a step,
    # and in bf16 another row count can pick another matmul and flip a near-tie (Step 80b's first L4 run)
    kw = dict(dtype="float32", device=DEVICE) if DEVICE != "cpu" else {}
    eng = Engine(MODEL, quant="none", prefill="w8a16", **kw)
    prompts = [eng.tokenizer.encode_chat([{"role": "user", "content": q}]) for q in QUESTIONS]
    cases = {
        "greedy": [SamplingParams(temperature=0, max_tokens=40)],
        "mixed max_tokens": [SamplingParams(temperature=0, max_tokens=m) for m in (5, 17, 40)],
        "repetition penalty": [SamplingParams(temperature=0, max_tokens=40, repetition_penalty=1.3)],
        # no early stops: the same random draws in the same order, so the same text. (With stop tokens, a row of
        # the step launched ahead is wasted but still draws, so later draws differ: same distribution, other draws.)
        "sampled": [SamplingParams(temperature=0.8, top_k=20, max_tokens=40, ignore_eos=True)],
        "stop string": [SamplingParams(temperature=0, max_tokens=40, stop=["."])],
        "ignore_eos": [SamplingParams(temperature=0, max_tokens=24, ignore_eos=True)],
    }
    for name, params in cases.items():
        # Sampled rows: arrivals over time are counted in calls to step(), and a call that only handles chained
        # tokens counts too, so requests join at another point of the token stream: other batches, other draws.
        for stagger in ((0,) if name == "sampled" else (0, 3)):
            a = run(eng, prompts, params, stagger, chain=False)
            b = run(eng, prompts, params, stagger, chain=True)
            print(f"  {name}, stagger {stagger}: {b[2]} chained steps (off: {a[2]}); "
                  f"finish {b[1]}; {'same' if a[:2] == b[:2] else 'DIFFERENT'}")
            assert a[2] == 0 and b[2] > 0, (a[2], b[2])
            for x, y in zip(a[0], b[0]):
                if x != y:
                    print(f"    off: {x!r}\n    on:  {y!r}")
            assert a[:2] == b[:2]
    params = [SamplingParams(temperature=0.8, top_k=20, max_tokens=40)]
    texts, reasons, chained = run(eng, prompts, params, 0, chain=True)
    print(f"  sampled with stops: {chained} chained steps, finish {reasons} (draws may differ from sync)")
    assert all(texts) and all(r in ("stop", "length") for r in reasons)
    assert not eng.running and not eng.has_work() and eng.model.kv_pool().n_free > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
