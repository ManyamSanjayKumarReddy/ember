"""A GGUF model runs correctly in our engine (Stage 8).

- tokenizer rebuilt from the file == the Hugging Face tokenizer of the same model (if both are here)
- config from metadata == config.json (except fields GGUF stores differently)
- the packed 4-bit model predicts like the original model on real text (4-bit error only)
- whole Rust layers (Step 41) give the same predictions as the PyTorch path, prompt and decode
- several users in one call (Step 51) give the same results as each user alone
Skipped for files/models that aren't downloaded.
Run:  python tests/loading/test_gguf_model.py
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.model.config import ModelConfig  # noqa: E402
from ember.loading.gguf import GGUFFile  # noqa: E402
from ember.loading.gguf_model import config_from_gguf  # noqa: E402
from ember.model.tokenizer import Tokenizer  # noqa: E402
from ember.kernels import rust  # noqa: E402

GGUF = ROOT / "models/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf"
HF = ROOT / "models/Qwen2.5-1.5B-Instruct"
TEXT = next(p for p in (ROOT / "data/eval.txt", ROOT / "docs/concepts.md") if p.exists()).read_text()


def available():
    return GGUF.exists() and HF.exists()


pytestmark = pytest.mark.skipif(not available(), reason=f"needs models/gguf/{GGUF.name} and models/{HF.name}")
needs_rust = pytest.mark.skipif(rust() is None, reason="needs the Rust kernels (pip install ./rust)")


def test_tokenizer_identical():
    a, b = Tokenizer(GGUF), Tokenizer(HF)
    for s in (TEXT[:20000], "Tabs\tand  spaces, émojis 🦀, 日本語, 3.14159 `x += 1`\n\n",
              "<|im_start|>user\nhi<|im_end|>\n"):
        assert a.encode(s, add_special_tokens=False) == b.encode(s, add_special_tokens=False)
    msgs = [{"role": "user", "content": "What is 2+2?"}]
    assert a.apply_chat_template(msgs) == b.apply_chat_template(msgs)
    print("  tokenizer from GGUF == Hugging Face tokenizer")


def test_config_matches():
    cg, ch = config_from_gguf(GGUFFile(GGUF)), ModelConfig.from_dir(HF)
    for k in vars(ch):
        if k == "tie_word_embeddings":      # the file stores a separate (Q6_K) output layer
            continue
        a, b = getattr(cg, k), getattr(ch, k)
        assert (abs(a - b) < 1e-9 if isinstance(a, float) else a == b), (k, a, b)
    print("  config from GGUF metadata == config.json")


def test_packed_model_predicts_like_original():
    from ember.model.transformer import Transformer
    ids = torch.tensor(Tokenizer(HF).encode(TEXT[:6000], add_special_tokens=False)[:400])

    def logits(path, **kw):
        m = Transformer.load(path, max_seq=512, **kw)
        return m.forward(ids, m.new_cache(), 0, all_logits=True).float()

    q4 = logits(GGUF)                                # packed Q4_K/Q6_K, W4A8 kernels
    ref = logits(HF, quant="int8", prefill="w8a16")  # original model (int8: 0.3% from float32)
    lp, lq = F.log_softmax(ref, -1), F.log_softmax(q4, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1).mean().item()
    agree = (ref.argmax(-1) == q4.argmax(-1)).float().mean().item()
    print(f"  packed Q4_K_M vs original: KL {kl:.3f}, same top token {agree:.1%}")
    assert kl < 0.3 and agree > 0.75, (kl, agree)    # a wrong bit anywhere gives KL >> 1


@needs_rust
def test_rust_layers_match_pytorch():
    """Packed weights in whole Rust layers vs the PyTorch path with the same kernels. Inputs
    are rounded to int8 (W4A8), a discontinuous step (BUILD_LOG Step 35), so tiny float
    differences can flip a rounding: compare the distributions, not the bits. Nudging the
    input by 1e-6 moves the PyTorch path itself by as much (KL ~0.004; BUILD_LOG Step 41)."""
    from ember.model.transformer import Transformer
    m = Transformer.load(GGUF, max_seq=256)
    assert m.rust_layers and m.rust_chunks
    ids = torch.tensor(Tokenizer(GGUF).encode(TEXT[:3000], add_special_tokens=False)[:140])

    def run():   # a prompt chunk, then teacher-forced decode steps
        c = m.new_cache()
        out = [m.forward(ids[:100], c, 0, all_logits=True)]
        out += [m.forward(ids[i:i + 1], c, i) for i in range(100, len(ids))]
        return torch.cat(out).float()

    rs = run()
    m.rust_layers = False
    pt = run()
    lp, lq = F.log_softmax(pt, -1), F.log_softmax(rs, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1).mean().item()
    agree = (rs.argmax(-1) == pt.argmax(-1)).float().mean().item()
    print(f"  Q4_K_M, Rust layers vs PyTorch path: KL {kl:.5f}, same top token {agree:.1%}")
    assert kl < 0.02 and agree > 0.95, (kl, agree)



@needs_rust
def test_rust_batch_matches_alone():
    """Step 51: several users in one forward_batch == each of them alone.
    - Decode rows only: the same kernels run either way, and each row's input is rounded to int8
      on its own, so the logits are bit-identical.
    - A prompt chunk among decode rows: the prompt user is bit-identical too, but with 43 rows in
      the call the Q6_K matrices use the tiled prompt kernel instead of the row kernel, which adds
      floats in another order: the decoding users then differ by rounding (measured KL <= 2e-4,
      20x below the 0.004 that a 1e-6 nudge of the input causes; Step 41)."""
    from ember.model.transformer import Transformer
    m = Transformer.load(GGUF, max_seq=256)
    assert m.rust_layers and m.rust_chunks
    ids = torch.tensor(Tokenizer(GGUF).encode(TEXT[:3000], add_special_tokens=False)[:200])

    def caches():   # user 0 starts fresh; users 1 and 2 already hold 60 and 130 tokens
        cs = [m.new_cache() for _ in range(3)]
        m.forward(ids[:60], cs[1], 0)
        m.forward(ids[:130], cs[2], 0)
        return cs

    def compare(work):
        together = m.forward_batch(work(caches()))
        alone = torch.cat([m.forward_batch([w]) for w in work(caches())])
        lp, lq = F.log_softmax(alone, -1), F.log_softmax(together, -1)
        return (together == alone).all(dim=-1), (lp.exp() * (lp - lq)).sum(-1), together, alone

    same, _, _, _ = compare(lambda cs: [(ids[40:41], cs[0], 0), (ids[60:61], cs[1], 60), (ids[130:131], cs[2], 130)])
    print(f"  Q4_K_M, 3 decoding users in one call vs alone: bit-identical {same.tolist()}")
    assert same.all()

    same, kl, t, a = compare(lambda cs: [(ids[:40], cs[0], 0), (ids[60:61], cs[1], 60), (ids[130:132], cs[2], 130)])
    print(f"  Q4_K_M, 40-token prompt chunk + 2 decoding users vs alone: bit-identical {same.tolist()}, "
          f"KL {', '.join(f'{v:.1e}' for v in kl.tolist())}")
    assert same[0] and kl.max() < 1e-3 and torch.equal(t.argmax(-1), a.argmax(-1)), kl

if __name__ == "__main__":
    if not available():
        print(f"SKIP: needs {GGUF.name} and {HF.name}")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
