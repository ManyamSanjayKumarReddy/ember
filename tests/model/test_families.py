"""Step 119c: every family the README names, against Hugging Face: small models with random weights, whose logits are large enough to differ.
Llama 3's stretched positions, Mistral, Qwen2 and Qwen3; and config files as transformers 5 writes them (`rope_parameters`)."""
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.model.transformer import Transformer  # noqa: E402

SMALL = dict(vocab_size=4096, hidden_size=128, intermediate_size=320, num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=2,
             max_position_embeddings=8192, initializer_range=0.2)
LLAMA3 = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=1024)


def families():
    import transformers as t
    return {
        "Llama 2": (t.LlamaForCausalLM, t.LlamaConfig(**SMALL, tie_word_embeddings=False)),
        "Llama 3": (t.LlamaForCausalLM, t.LlamaConfig(**SMALL, rope_theta=500000.0, rope_scaling=dict(LLAMA3), tie_word_embeddings=True)),
        "Mistral": (t.MistralForCausalLM, t.MistralConfig(**SMALL, rope_theta=1000000.0, sliding_window=None)),
        "Qwen2": (t.Qwen2ForCausalLM, t.Qwen2Config(**SMALL, rope_theta=1000000.0)),
        "Qwen3": (t.Qwen3ForCausalLM, t.Qwen3Config(**SMALL, rope_theta=1000000.0, head_dim=32)),
    }


def compare(folder, ref, tokens):
    ours = Transformer.load(folder, dtype=torch.float32, max_seq=3000)
    with torch.inference_mode():
        want = ref(tokens[None]).logits[0].float()
    got = ours.forward(tokens, ours.new_cache(), start=0, all_logits=True)
    return (got - want).abs().max().item(), want.std().item(), (got.argmax(-1) == want.argmax(-1)).float().mean().item()


def new_form(folder):
    """The same config as transformers 5 writes it: theta and scaling together in `rope_parameters`."""
    p = Path(folder) / "config.json"
    c = json.loads(p.read_text())
    if "rope_parameters" in c:
        r = c.pop("rope_parameters")
        c["rope_theta"] = r.pop("rope_theta")
        c["rope_scaling"] = r if r.get("rope_type", "default") != "default" else None
    else:
        c["rope_parameters"] = {**(c.pop("rope_scaling", None) or {"rope_type": "default"}), "rope_theta": c.pop("rope_theta")}
    p.write_text(json.dumps(c))


def test_families():
    torch.manual_seed(1)
    tokens = torch.randint(0, 4096, (2500,))
    for name, (cls, cfg) in families().items():
        with tempfile.TemporaryDirectory() as d:
            ref = cls(cfg).eval()
            ref.save_pretrained(d)
            for form in ("as saved", "the other form"):
                diff, size, same = compare(d, ref, tokens)
                print(f"{name}, {form}: largest difference {diff:.1e} (logits' spread {size:.1f}), same top token {same:.1%}")
                assert size > 0.5 and diff < 1e-3 * max(size, 1) and same > 0.999, name
                new_form(d)


if __name__ == "__main__":
    test_families()
