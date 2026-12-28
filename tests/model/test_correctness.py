"""Compare our engine against Hugging Face transformers (the reference).

Run:  python -m pytest tests/ -q        (or)   python tests/model/test_correctness.py
Set MODEL=models/Qwen2.5-0.5B-Instruct to test another model.
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.model.transformer import Transformer  # noqa: E402

MODEL = os.environ.get("MODEL", str(ROOT / "models/SmolLM2-135M-Instruct"))
PROMPT = "The capital of France is Paris. The capital of Japan is"


def _ours_and_ref():
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    ids = Tokenizer.from_file(f"{MODEL}/tokenizer.json").encode(PROMPT).ids
    tokens = torch.tensor(ids)
    ours = Transformer.load(MODEL, dtype=torch.float32, max_seq=256)
    ref = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    ref.eval()
    with torch.inference_mode():
        ref_logits = ref(tokens[None]).logits[0].float()
    return ours, tokens, ref_logits


def test_logits_match_reference():
    ours, tokens, ref_logits = _ours_and_ref()
    our_logits = ours.forward(tokens, ours.new_cache(), start=0, all_logits=True)
    diff = (our_logits - ref_logits).abs().max().item()
    agree = (our_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    print(f"max |logit diff| = {diff:.2e}, top-1 agreement = {agree:.0%}")
    assert diff < 1e-2, diff
    assert agree == 1.0


def test_kv_cache_matches_full_pass():
    ours, tokens, _ = _ours_and_ref()
    full = ours.forward(tokens, ours.new_cache(), start=0)          # one pass
    cache = ours.new_cache()
    half = len(tokens) // 2
    ours.forward(tokens[:half], cache, start=0)                     # first half
    split = ours.forward(tokens[half:], cache, start=half)          # uses cache
    diff = (full - split).abs().max().item()
    print(f"full-vs-cached max diff = {diff:.2e}")
    assert diff < 1e-3, diff


def test_int8_close_to_float32():
    """Int8 can't match exactly, but must stay very close (BUILD_LOG Steps 13-15).

    Measured on 512 tokens: on a short prompt, a single near-tie flipping its
    top-1 choice swings the percentage a lot (that's what happened with 12 tokens).
    """
    from tokenizers import Tokenizer
    text = (ROOT / "docs/concepts.md").read_text()      # any real text in the repo
    tokens = torch.tensor(Tokenizer.from_file(f"{MODEL}/tokenizer.json").encode(text).ids[:512])
    f32 = Transformer.load(MODEL, max_seq=600)
    a = f32.forward(tokens, f32.new_cache(), start=0, all_logits=True)
    del f32
    # W8A16 throughout: this checks the exact int8 math (decode == prefill). W8A8 prompt
    # processing (the default when ember_rs is built) is checked in test_rust_kernels.py.
    i8 = Transformer.load(MODEL, max_seq=600, quant="int8", prefill="w8a16")
    b = i8.forward(tokens, i8.new_cache(), start=0, all_logits=True)
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    # KL divergence: how different the two probability distributions are (0 = same).
    kl = (a.softmax(-1) * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1).mean().item()

    # The decode path (M=1 kernel, via the KV cache) must equal the prefill path.
    c = i8.new_cache()
    i8.forward(tokens[:-1], c, start=0)
    last = i8.forward(tokens[-1:], c, start=len(tokens) - 1)
    step_diff = (last[0] - b[-1]).abs().max().item()
    print(f"int8 vs float32: top-1 agreement {agree:.1%}, KL {kl:.4f}, "
          f"decode-vs-prefill diff {step_diff:.1e}")
    assert agree >= 0.93, agree
    assert kl < 0.01, kl
    assert step_diff < 1e-2, step_diff


if __name__ == "__main__":
    test_logits_match_reference()
    test_kv_cache_matches_full_pass()
    test_int8_close_to_float32()
    print("OK")
