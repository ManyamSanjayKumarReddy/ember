"""A GGUF model runs correctly in our engine (Stage 8).

- tokenizer rebuilt from the file == the Hugging Face tokenizer of the same model (if both are here)
- config from metadata == config.json (except fields GGUF stores differently)
- the packed 4-bit model predicts like the original model on real text (4-bit error only)
Skipped for files/models that aren't downloaded.
Run:  python tests/test_gguf_model.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.config import ModelConfig  # noqa: E402
from engine.gguf import GGUFFile  # noqa: E402
from engine.gguf_model import config_from_gguf  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

GGUF = ROOT / "models/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf"
HF = ROOT / "models/Qwen2.5-1.5B-Instruct"
TEXT = (ROOT / "data/eval.txt").read_text()


def available():
    return GGUF.exists() and HF.exists()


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
    from engine.model import Transformer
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


if __name__ == "__main__":
    if not available():
        print(f"SKIP: needs {GGUF.name} and {HF.name}")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
