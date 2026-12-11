"""Speculative decoding inside the engine must be lossless (BUILD_LOG Stage 6).

Greedy text with speculation must equal greedy text without it.
Run:  python tests/test_speculative.py          (SmolLM; fast)
      MODEL=models/Qwen2.5-1.5B-Instruct DRAFT=models/Qwen2.5-0.5B-Instruct python tests/test_speculative.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import Engine, SamplingParams  # noqa: E402

MODEL = os.environ.get("MODEL", str(ROOT / "models/SmolLM2-135M-Instruct"))
DRAFT = os.environ.get("DRAFT", MODEL)      # a model is a perfect draft for itself
QUESTIONS = ["List the days of the week.",
             "Repeat this sentence exactly: The quick brown fox jumps over the lazy dog.",
             "Write a Python function that adds two numbers."]


def run(draft, k=4, max_tokens=60):
    eng = Engine(MODEL, quant="int8", prefix_cache_mb=256, draft=draft, spec_k=k)
    out = []
    for q in QUESTIONS:
        text, last = eng.complete([{"role": "user", "content": q}],
                                  SamplingParams(temperature=0, max_tokens=max_tokens))
        out.append((text, last.stats))
    return out


def test_greedy_is_lossless():
    base = run(None)
    for draft in (DRAFT, "ngram"):
        for k in (2, 5):
            spec = run(draft, k)
            same = [a[0] == b[0] for a, b in zip(base, spec)]
            acc = sum(s.spec_accepted for _, s in spec) / max(1, sum(s.spec_drafted for _, s in spec))
            rounds = sum(s.spec_rounds for _, s in spec)
            toks = sum(s.completion_tokens for _, s in spec)
            print(f"draft={Path(draft).name} k={k}: {sum(same)}/{len(same)} identical, "
                  f"acceptance {acc:.0%}, {toks} tokens in {rounds} rounds")
            for (a, _), (b, _), ok in zip(base, spec, same):
                if not ok:
                    print(f"   base: {a!r}\n   spec: {b!r}")
            assert all(same)


def test_max_tokens_and_stop_respected():
    eng = Engine(MODEL, quant="int8", draft=DRAFT, spec_k=5)
    for n in (1, 2, 7):
        text, last = eng.complete([{"role": "user", "content": "Count from 1 to 50."}],
                                  SamplingParams(temperature=0, max_tokens=n))
        assert last.stats.completion_tokens == n, (n, last.stats.completion_tokens)
    text, last = eng.complete([{"role": "user", "content": "Count from 1 to 20, comma separated."}],
                              SamplingParams(temperature=0, max_tokens=80, stop=["7"]))
    print(f"max_tokens 1/2/7 respected; stop='7' -> {text!r} ({last.finish_reason})")
    assert "7" not in text and last.finish_reason == "stop"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
