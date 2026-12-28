"""Step 123: Qwen3.5 (a running state in three of four layers) against Hugging Face, in pieces, and in a batch.

    python tests/model/test_qwen3_5.py                       random weights (needs transformers >= 5.27)
    python tests/model/test_qwen3_5.py models/Qwen3.5-0.8B   the real model as well
"""
import sys
import tempfile
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.model.transformer import Transformer  # noqa: E402

SMALL = dict(vocab_size=4096, hidden_size=128, intermediate_size=320, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
             linear_key_head_dim=16, linear_value_head_dim=24, linear_num_key_heads=4, linear_num_value_heads=8, max_position_embeddings=8192,
             initializer_range=0.2, tie_word_embeddings=False,
             rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25, mrope_section=[2, 1, 1], mrope_interleaved=True))


def reference(folder):
    t = pytest.importorskip("transformers", minversion="5.0")
    torch.manual_seed(1)
    ref = t.Qwen3_5ForCausalLM(t.Qwen3_5TextConfig(**SMALL)).eval()
    with torch.no_grad():                               # the norms start at exactly 1: a wrong use of their weights would not show
        for name, p in ref.named_parameters():
            if "norm" in name:
                p += 0.3 * torch.randn_like(p)
    ref.save_pretrained(folder)
    return ref


def same(got, want, what, limit=3e-3):      # transformers, read in pieces, differs from itself by as much with the random weights
    diff, size = (got - want).abs().max().item(), want.std().item()
    top = (got.argmax(-1) == want.argmax(-1)).float().mean().item()
    print(f"{what}: largest difference {diff:.1e} (logits' spread {size:.1f}), same top token {top:.1%}")
    assert diff < limit * max(size, 1) and top > 0.995, what


def check(ours, tokens, want=None):
    full = ours.forward(tokens, ours.new_cache(), start=0, all_logits=True)
    if want is not None:
        same(full, want, "against transformers")
    # in pieces of awkward sizes, then token by token
    cache, at, parts = ours.new_cache(), 0, []
    for n in (1, 2, 3, 63, 64, 65, 130) + (1,) * 40:
        parts.append(ours.forward(tokens[at:at + n], cache, start=at, all_logits=True))
        at += n
    same(torch.cat(parts), full[:at], "in pieces")
    # a batch: three sequences at different places
    seqs = [(tokens[:100], ours.new_cache(), 0), (tokens[at:at + 1], cache, at), (tokens[50:57], ours.new_cache(), 0)]
    alone = [ours.forward(tokens[:100], ours.new_cache(), 0), full[at:at + 1], ours.forward(tokens[50:57], ours.new_cache(), 0)]
    same(ours.forward_batch(seqs), torch.cat(alone), "in a batch")
    # a running state cannot be cut back
    with pytest.raises(ValueError, match="running state"):
        ours.forward(tokens[5:6], cache, start=5)
    again = cache.copy_prefix(at + 1, 4000)
    a, b = (ours.forward(tokens[at + 1:at + 9], c, start=at + 1) for c in (cache, again))
    assert torch.equal(a, b), "a copied state goes on like the first"


def test_random_weights():
    with tempfile.TemporaryDirectory() as d:
        ref, tokens = reference(d), torch.randint(0, 4096, (700,), generator=torch.Generator().manual_seed(2))
        with torch.inference_mode():
            want = ref(tokens[None]).logits[0].float()
        check(Transformer.load(d, max_seq=4000, kv_cache_mb=64), tokens, want)


def real(folder):
    import transformers as t
    text = (Path(__file__).resolve().parents[2] / "README.md").read_text()
    tokens = torch.tensor(t.AutoTokenizer.from_pretrained(folder)(text)["input_ids"][:700])
    ref = t.Qwen3_5ForConditionalGeneration.from_pretrained(folder, dtype=torch.float32).eval()
    with torch.inference_mode():
        want = ref(input_ids=tokens[None]).logits[0].float()
    del ref
    check(Transformer.load(folder, max_seq=4000, kv_cache_mb=256), tokens, want)


if __name__ == "__main__":
    test_random_weights()
    if len(sys.argv) > 1:
        real(sys.argv[1])
