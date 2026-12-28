"""Step 103: mixture-of-experts models against Hugging Face, on the CPU.

    python tests/model/test_moe.py        # needs models/granite-3.1-1b-a400m-instruct
"""
import gc
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.engine.engine import Engine  # noqa: E402
from ember.model.transformer import Transformer  # noqa: E402
from ember.engine.sampler import SamplingParams  # noqa: E402
from ember.model.tokenizer import Tokenizer  # noqa: E402

GRANITE = Path(os.environ.get("GRANITE", ROOT / "models/granite-3.1-1b-a400m-instruct"))
_made: list = []
TEXT = (ROOT / "docs/concepts.md").read_text()


def _qwen(renormalise: bool) -> Path:
    """A small Qwen3-MoE with random weights (the smallest real one has 61 GB); its second layer has one ordinary MLP."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    torch.manual_seed(5)
    cfg = Qwen3MoeConfig(vocab_size=49155, hidden_size=128, intermediate_size=256, moe_intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=48, num_experts=16, num_experts_per_tok=4,
                         norm_topk_prob=renormalise, mlp_only_layers=[1], initializer_range=0.2, tie_word_embeddings=False)
    d = tempfile.TemporaryDirectory()
    _made.append(d)                                 # deleted when the test ends
    Qwen3MoeForCausalLM(cfg).save_pretrained(d.name)
    shutil.copy(GRANITE / "tokenizer.json", d.name)
    return Path(d.name)


def _reference(path, ids):
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
    with torch.inference_mode():
        return ref(torch.tensor(ids)[None]).logits[0].float()


def _all(model, ids):
    return model.forward(torch.tensor(ids), model.new_cache(), 0, all_logits=True)


def test_logits_match_hugging_face():
    for name, path in (("Qwen3-MoE, random", _qwen(True)), ("the same, weights not renormalised", _qwen(False)), ("Granite", GRANITE)):
        ids = Tokenizer(path).encode(TEXT)[:300]
        ref = _reference(path, ids)
        ours = _all(Transformer.load(path, max_seq=512), ids)
        diff = (ours - ref).abs().max().item()
        agree = (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
        print(f"  {name}: largest logit difference {diff:.1e} (logits up to {ref.abs().max():.0f}), same top token {agree:.0%}")
        assert diff < 1e-3 and agree == 1.0
        gc.collect()


def test_pieces_and_batches():
    """A prompt in pieces, and three sequences at once, give what each gives alone in one pass."""
    for path in (_qwen(True), GRANITE):
        m = Transformer.load(path, max_seq=512)
        ids = Tokenizer(path).encode(TEXT)[:200]
        whole = _all(m, ids)
        c = m.new_cache()
        for a, b in ((0, 7), (7, 120), (120, 121), (121, 200)):
            y = m.forward(torch.tensor(ids[a:b]), c, a)
            assert (y[0] - whole[b - 1]).abs().max() < 1e-3
        parts = [ids[:50], ids[3:120], ids[60:61]]
        alone = [_all(m, p)[-1] for p in parts]
        both = m.forward_batch([(torch.tensor(p), m.new_cache(), 0) for p in parts])
        assert max((a - b).abs().max().item() for a, b in zip(alone, both)) < 1e-3
        del m, c
        gc.collect()


def test_int8():
    ids = Tokenizer(GRANITE).encode(TEXT)[:512]
    a = _all(Transformer.load(GRANITE, max_seq=600), ids)
    m = Transformer.load(GRANITE, max_seq=600, quant="int8")
    b = _all(m, ids)
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    kl = (a.softmax(-1) * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1).mean().item()
    print(f"  int8 against float32: same top token {agree:.1%}, KL {kl:.4f}, {m.weight_bytes() / 1e9:.2f} GB")
    assert agree >= 0.93 and kl < 0.01


def test_sleep():
    """Experts sleep and wake with the rest of the model."""
    for quant in ("none", "int8"):
        e = Engine(GRANITE, quant=quant, max_seq=512, kv_cache_mb=64, sleepable=True, kv_ram_mb=16)
        p = SamplingParams(temperature=0, max_tokens=12)
        want = e.complete("The capital of France is", p)[0]
        e.prefix_cache.clear()
        e.sleep()
        assert e.asleep and e.complete("The capital of France is", p)[0] == want
        del e
        gc.collect()


def test_chat():
    e = Engine(GRANITE, max_seq=512, kv_cache_mb=64)
    text = e.complete([{"role": "user", "content": "What is the capital of Japan? One short sentence."}],
                      SamplingParams(temperature=0, max_tokens=30))[0]
    print("  ", text)
    assert "Tokyo" in text


if __name__ == "__main__":
    if not GRANITE.exists():
        sys.exit("needs models/granite-3.1-1b-a400m-instruct")
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            print("--", name, flush=True)
            f()
            print("ok", name, flush=True)
