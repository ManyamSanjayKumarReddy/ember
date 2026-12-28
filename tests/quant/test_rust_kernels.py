"""The Rust kernels (Stage 7) must agree with the reference math.

- int8 decode kernel == the C++ kernel (same math; only summation order differs)
- W8A8 prefill kernel == a float simulation of "round activations to int8 per group,
  multiply by the int8 weights"
- through the model: W8A8 prefill gives (almost) the same next-token distribution
- decode steps through whole Rust layers == the PyTorch path (Step 41)

Skipped when ember_rs isn't built (pip install ./rust) or the CPU has no AVX-VNNI.
The kernels' own unit tests: cd rust && cargo test --release
Run:  python tests/quant/test_rust_kernels.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.kernels import ops, rust, w8a8_available  # noqa: E402
from ember.quant.linear import SMALL_M, Int8Linear, quantize_rows, w8a8_group  # noqa: E402

SMOL = ROOT / "models/SmolLM2-135M-Instruct"


def skip_reason():
    return w8a8_available()


def fake_w8a8(x, q, scale, group):
    """W8A8 in float64: activations rounded per group (float32 rounding, as the kernel)."""
    xg = x.reshape(x.shape[0], -1, group)
    s = xg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127
    xq = (torch.round(xg / s).clamp(-127, 127) * s).reshape(x.shape)
    return (xq.double() @ q.double().T) * scale.double()


def test_decode_kernel_matches_cpp():
    torch.manual_seed(0)
    q, scale = quantize_rows(torch.randn(1000, 1536))
    for m in (1, 3, 16):
        x = torch.randn(m, 1536)
        ref = ops().int8_linear(x, q, scale, SMALL_M)
        out = torch.from_numpy(rust().int8_linear(x.numpy(), q.numpy(), scale.numpy()))
        rel = ((out - ref).abs().max() / ref.abs().max()).item()
        assert rel < 1e-5, (m, rel)


def test_w8a8_matches_simulation():
    torch.manual_seed(0)
    for n, k in ((2048, 1536), (577, 576), (130, 8960)):   # odd n: partial output blocks
        g = w8a8_group(k)
        q, scale = quantize_rows(torch.randn(n, k))
        x = torch.randn(37, k) * torch.linspace(0.1, 10, k)   # uneven per-channel sizes
        wsum = rust().w8a8_weight_sums(q.numpy(), g)
        out = torch.from_numpy(rust().w8a8_linear(x.numpy(), q.numpy(), scale.numpy(), wsum, g))
        ref = fake_w8a8(x, q, scale, g)
        rel = ((out.double() - ref).abs().max() / ref.abs().max()).item()
        assert rel < 1e-5, (n, k, g, rel)


def test_int8linear_w8a8_path():
    torch.manual_seed(0)
    lin = Int8Linear(torch.randn(300, 576))
    lin.prefill = "w8a8"
    x = torch.randn(40, 576)
    ref = fake_w8a8(x, lin.q, lin.scale, 64).float()           # 576 = 4.5 x 128 -> group 64
    assert torch.allclose(lin(x), ref, rtol=1e-4, atol=1e-4)
    # few rows (decode) still use the exact W8A16 path
    x1 = torch.randn(1, 576)
    assert torch.allclose(lin(x1), ops().int8_linear(x1, lin.q, lin.scale, SMALL_M))


def _kl_agree(a, b):
    kl = F.kl_div(F.log_softmax(a, -1), F.log_softmax(b, -1), log_target=True,
                  reduction="batchmean").item()
    return kl, (a.argmax(-1) == b.argmax(-1)).float().mean().item()


def test_model_w8a8_prefill():
    """W8A8 through the whole model, both ways: PyTorch glue + Rust matmuls (Step 34) and
    whole layers in Rust (Step 35). W8A8 rounding is discontinuous (BUILD_LOG Step 35), so
    the paths can't match exactly: compare each against exact W8A16 instead."""
    from ember.model.transformer import Transformer
    from ember.model.tokenizer import Tokenizer
    text = ROOT / "data/eval.txt"
    if not SMOL.exists() or not text.exists():
        print("  (SmolLM or data/eval.txt missing: skipping the model check)")
        return
    m = Transformer.load(SMOL, quant="int8", max_seq=512, prefill="w8a8")
    assert m.prefill == "w8a8" and m.rust_layers
    # real text: on random tokens the predictions are flat and the top token flips easily
    ids = torch.tensor(Tokenizer(SMOL).encode(text.read_text()[:4000], add_special_tokens=False)[:300])

    def run():   # two chunks: the second one attends to keys already in the cache
        c = m.new_cache()
        a = m.forward(ids[:180], c, 0, all_logits=True)
        b = m.forward(ids[180:], c, 180, all_logits=True)
        assert c.length == len(ids)
        return torch.cat([a, b])

    layers = run()
    m.rust_layers = False
    ops_ = run()
    m.set_prefill("w8a16")
    exact = run()
    for name, out in (("Rust layers", layers), ("PyTorch glue", ops_)):
        kl, agree = _kl_agree(out, exact)
        print(f"  SmolLM-135M W8A8 ({name}) vs W8A16: KL {kl:.4f}, same top token {agree:.1%}")
        assert kl < 0.05 and agree > 0.9, (name, kl, agree)


def decode_logits(m, ids, prompt_len):
    """Teacher-forced decode: the prompt in one chunk, then one token at a time.
    Returns the logits of every decode step [len(ids) - prompt_len, V]."""
    c = m.new_cache()
    m.forward(ids[:prompt_len], c, 0)
    return torch.cat([m.forward(ids[i:i + 1], c, i) for i in range(prompt_len, len(ids))])


def test_rust_decode_matches_pytorch():
    """Decode steps in whole Rust layers (Step 41) do the same math as the PyTorch path
    (W8A16 matmuls are continuous, unlike W8A8): only the summation order differs."""
    from ember.model.transformer import Transformer
    from ember.model.tokenizer import Tokenizer
    text = ROOT / "data/eval.txt"
    if not SMOL.exists() or not text.exists():
        return
    m = Transformer.load(SMOL, quant="int8", max_seq=256, prefill="w8a16")
    assert m.rust_layers and not m.rust_chunks   # w8a16 prompt chunks stay in PyTorch
    ids = torch.tensor(Tokenizer(SMOL).encode(text.read_text()[:2000], add_special_tokens=False)[:120])
    rs = decode_logits(m, ids, 100)
    m.rust_layers = False
    pt = decode_logits(m, ids, 100)
    rel = ((rs - pt).abs().max() / pt.abs().max()).item()
    print(f"  SmolLM-135M int8 decode, Rust layers vs PyTorch: max relative diff {rel:.1e}")
    assert rel < 1e-4 and torch.equal(rs.argmax(-1), pt.argmax(-1)), rel


def batch_vs_alone(m, ids, prompt_lens, steps):
    """Users with different prompt lengths, prefilled alone; then `steps` teacher-forced decode
    steps, once with all users in one forward_batch per step and once one user at a time.
    Returns (batched, alone) logits [steps * users, V]."""
    def caches():
        cs = [m.new_cache() for _ in prompt_lens]
        for c, n in zip(cs, prompt_lens):
            m.forward(ids[:n], c, 0)
        return cs
    together, alone = caches(), caches()
    out_b, out_a = [], []
    for j in range(steps):
        out_b.append(m.forward_batch([(ids[n + j:n + j + 1], c, n + j) for c, n in zip(together, prompt_lens)]))
        out_a += [m.forward(ids[n + j:n + j + 1], c, n + j) for c, n in zip(alone, prompt_lens)]
    return torch.cat(out_b), torch.cat(out_a)


def test_rust_batch_decode_matches_alone():
    """Step 51: several users decoding in one Rust call == each user alone, and == the PyTorch
    batched path (exact W8A16 matmuls: only the summation order differs)."""
    from ember.model.transformer import Transformer
    from ember.model.tokenizer import Tokenizer
    text = ROOT / "data/eval.txt"
    if not SMOL.exists() or not text.exists():
        return
    m = Transformer.load(SMOL, quant="int8", max_seq=256, prefill="w8a16")
    assert m.rust_layers
    ids = torch.tensor(Tokenizer(SMOL).encode(text.read_text()[:3000], add_special_tokens=False)[:200])
    lens = [37, 90, 64, 120, 5]          # 5 users, all at different positions
    rb, ra = batch_vs_alone(m, ids, lens, 6)
    m.rust_layers = False
    pb, _ = batch_vs_alone(m, ids, lens, 6)
    m.rust_layers = True
    for name, a, b in (("Rust batched vs Rust alone", rb, ra), ("Rust batched vs PyTorch batched", rb, pb)):
        rel = ((a - b).abs().max() / b.abs().max()).item()
        print(f"  SmolLM-135M int8, 5 users x 6 steps, {name}: max relative diff {rel:.1e}")
        assert rel < 1e-4 and torch.equal(a.argmax(-1), b.argmax(-1)), (name, rel)

    # One cache passed twice would be written twice at once: refused, not a crash.
    c = m.new_cache()
    m.forward(ids[:10], c, 0)
    try:
        m.forward_batch([(ids[10:11], c, 10), (ids[10:11], c, 10)])
    except Exception as e:
        print(f"  same cache twice rejected: {type(e).__name__}: {e}")
    else:
        raise AssertionError("expected an error for one cache used twice")


def test_forward_layer_rejects_bad_shapes():
    from ember.model.transformer import Transformer
    if not SMOL.exists():
        return
    m = Transformer.load(SMOL, quant="int8", max_seq=64, prefill="w8a8")
    k = torch.zeros(64, m.cfg.n_kv_heads, m.cfg.head_dim)  # a plain one-layer cache
    v = torch.zeros_like(k)
    x = torch.zeros(20, m.cfg.hidden_size + 1).numpy()      # wrong width
    try:
        rust().forward_layer(x, *m._rust_layer_args()[0], k.numpy(), v.numpy(), 0,
                             m.rope_cos[:20].numpy(), m.rope_sin[:20].numpy(), 1e-6)
    except ValueError as e:      # a Python error, not a crash
        print(f"  bad shapes rejected: {e}")
    else:
        raise AssertionError("expected a ValueError")


def test_fallback_without_int8():
    from ember.model.transformer import Transformer
    if not SMOL.exists():
        return
    m = Transformer.load(SMOL, quant="none", max_seq=128, prefill="w8a8")   # warns
    assert m.prefill == "w8a16"


if __name__ == "__main__":
    reason = skip_reason()
    if reason:
        print(f"SKIP: {reason}")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
