"""Step 124: Qwen3.5 through the GPU's path (attention kernel, states in a pool, recorded steps, 4-bit weights) against the plain one.

    python tests/model/test_qwen3_5_gpu.py        on a GPU, or on a CPU through Triton's interpreter
"""
import os
import sys
from pathlib import Path

os.environ["EMBER_TEST_KERNELS"] = "1"
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "kv"), str(Path(__file__).resolve().parents[2])]
import pytest  # noqa: E402
import torch  # noqa: E402
from test_saved_states import GPU, tiny  # noqa: E402

from ember.model import delta  # noqa: E402
from ember.model.transformer import Transformer  # noqa: E402

DEV = "cuda" if GPU else "cpu"
HALF = torch.bfloat16 if GPU else torch.float16         # (the interpreter gets bf16 wrong)
TOKENS = torch.randint(0, 200000, (400,), generator=torch.Generator().manual_seed(3))


def load(kernels=True, slots=4, **kw):
    m = Transformer.load(tiny(), device=DEV, **{"dtype": torch.float32, "max_seq": 512, "kv_cache_mb": 16, "quant": "none", **kw})
    m.state_slots = slots if kernels else 0
    m.attention_kernel = m.cuda_graphs = "on" if kernels else "off"
    return m


def near(a, b, what, limit=2e-3):
    a, b = a.float().cpu(), b.float().cpu()
    diff, size = (a - b).abs().max().item(), b.std().item()
    print(f"{what}: largest difference {diff:.1e}, spread {size:.2f}")
    assert diff < limit * max(size, 1), what


def talk(m):
    """Two prompts together, one in two pieces, then steps of one, two and three sequences."""
    out, a, b, c = [], m.new_cache(), m.new_cache(), m.new_cache()
    out.append(m.forward_batch([(TOKENS[:200], a, 0), (TOKENS[100:170], b, 0)]))
    out.append(m.forward_batch([(TOKENS[200:203], a, 200), (TOKENS[170:171], b, 70)]))
    out.append(m.forward_batch([(TOKENS[5:70], c, 0)]))
    for i in range(6):
        out.append(m.forward_batch([(TOKENS[203 + i:204 + i], a, 203 + i)]))
        out.append(m.forward_batch([(TOKENS[171 + i:172 + i], b, 71 + i), (TOKENS[209 + i:210 + i], c, 65 + i)]))
    out.append(m.forward_batch([(TOKENS[i:i + 1], x, x.length) for i, x in enumerate((c, a, b))]))
    return torch.cat([o.float().cpu() for o in out])


def test_chunks_in_one_batch():
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g)             # noqa: E731
    for T in (65, 128, 300):
        q, k, v = delta._unit(r(4, T, 16)), delta._unit(r(4, T, 16)), r(4, T, 8)
        args = q, k, v, r(4, T).sigmoid(), -r(4, T).exp() * 0.1, r(4, 16, 8)
        for a, b in zip(delta._all_chunks(*args), delta.delta_rule(*args)):
            near(a, b, f"{T} tokens", 1e-4)


def test_kernels_and_recorded_steps():
    m = load()
    got = talk(m)
    near(got, talk(load(kernels=False)), "kernels")
    assert m._decode_graphs().runs.keys() == {1, 2, 4}, "steps of one token each are recorded ones"
    pool = m.kv_pool().states
    assert sorted(pool.free) == [0, 1, 2, 3], "every state came back"
    caches = [m.new_cache() for _ in range(4)]
    with pytest.raises(RuntimeError, match="in use"):
        m.new_cache()
    del caches


def test_4bit(tmp_path):
    from ember.quant import q4file
    from ember.quant.quantize4 import quantize_by_layer
    ids = TOKENS.tolist()
    m = load(dtype=HALF)
    m.to_4bit(lm_head=True, calib_ids=ids)
    a = q4file.save(m, tiny(), tmp_path / "a.safetensors")
    b = q4file.write(quantize_by_layer(tiny(), DEV, HALF, ids), tiny(), tmp_path / "b.safetensors")
    (one, _), (two, _) = (q4file.load(p, tiny(), DEV, HALF) for p in (a, b))
    assert one.keys() == two.keys() and len(one) == 4 * 4 + 1 and "layers.0.w_in" in one and "layers.3.wqkv" in one
    for k in one:
        x, y = one[k].dequantize().cpu(), two[k].dequantize().cpu()             # (tiny differences in the inputs round a few groups otherwise)
        assert (x - y).pow(2).mean().sqrt() < 0.05 * y.std(), k
    if not GPU:
        return                                  # 4-bit products through the interpreter take many minutes
    plain = talk(load(kernels=False, dtype=HALF))
    q4 = talk(load(quant="q4", q4_file=a, dtype=HALF))
    again = torch.cosine_similarity(q4, talk(m), dim=-1)              # (another layout, another kernel: rounded differently)
    print(f"from the file and as made: cosine at least {again.min():.4f}")
    assert again.min() > 0.99
    cos = torch.cosine_similarity(q4, plain, dim=-1)
    print(f"4 bits against 16: cosine {cos.min():.3f} to {cos.max():.3f}")
    assert cos.mean() > 0.7           # (random weights hold no pattern that survives rounding; real models: gpu/check124.py)


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "-s", __file__]))
