"""Compare our engine against Hugging Face transformers (the reference).

Run:  python -m pytest tests/ -q        (or)   python tests/test_correctness.py
Set MODEL=models/Qwen2.5-0.5B-Instruct to test another model.
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.model import Transformer  # noqa: E402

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


if __name__ == "__main__":
    test_logits_match_reference()
    test_kv_cache_matches_full_pass()
    print("OK")
