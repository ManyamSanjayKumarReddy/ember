"""Step 104: gpt-oss. Without a GPU the kernels run in Triton's interpreter, in float32.

    python tests/model/test_gpt_oss.py                    # kernels, chat format, a small random model
    OSS4=/path python tests/model/test_gpt_oss.py         # and the real model's first layers against Hugging Face (needs ~20 GB RAM)
"""
import gc
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

GPU = torch.cuda.is_available()
if not GPU:
    os.environ.setdefault("TRITON_INTERPRET", "1")      # must be set before a kernel is defined
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.model import mxfp4  # noqa: E402
from ember.model.transformer import Transformer  # noqa: E402
from ember.model.tokenizer import HarmonyDecoder, Tokenizer  # noqa: E402

DEV = "cuda" if GPU else "cpu"
OSS4 = os.environ.get("OSS4")                           # the first layers of gpt-oss-20b as a model of their own
FILES = Path(os.environ.get("OSS", OSS4 or ROOT / "models/gpt-oss-20b"))    # tokenizer and chat template
_made: list = []


def _experts(n=8, d=64, inter=96, top_k=4, seed=0, e=(119, 125)) -> mxfp4.MxExperts:
    g = torch.Generator().manual_seed(seed)

    def codes(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)

    def scales(*shape):
        return torch.randint(*e, shape, dtype=torch.uint8, generator=g)
    return mxfp4.MxExperts(torch.randn(n, d, generator=g), torch.randn(n, generator=g),
                           codes(n, 2 * inter, d // 2), scales(n, 2 * inter, d // 32), torch.randn(n, 2 * inter, generator=g) * 0.1,
                           codes(n, d, inter // 2), scales(n, d, inter // 32), torch.randn(n, d, generator=g) * 0.1, top_k, 7.0)


def _exact(m: mxfp4.MxExperts, x: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """In float64, token by token, straight from the definition. dtype: x, h and the biases are first rounded to it, as they are in a
    model of that type; with weights far above 1 that alone moves the result by 7% (Step 105), and is no mistake of a kernel."""
    def f(t: torch.Tensor) -> torch.Tensor:
        return t.to(dtype).double()
    out = torch.zeros(x.shape, dtype=torch.float64)
    p, which = m.route(x)
    for t in range(x.shape[0]):
        for w, i in zip(p[t].double(), which[t].tolist()):
            gu = mxfp4.unpack(m.gu_q[i], m.gu_e[i], torch.float64) @ f(x[t]) + f(m.gu_bias[i])
            h = f(mxfp4.glu(gu, m.limit))
            out[t] += w * (mxfp4.unpack(m.down_q[i], m.down_e[i], torch.float64) @ h + f(m.down_bias[i]))
    return out


def test_values():
    q = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2], dtype=torch.uint8)
    e = torch.tensor([[128]], dtype=torch.uint8)
    want = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6] * 2)[None] * 2
    assert torch.equal(mxfp4.unpack(q, e), want)
    from ember.kernels import mxfp4 as cpp
    if cpp() is None:
        return print("  the C++ part is skipped: it cannot be compiled here")
    m = _experts()
    assert torch.equal(cpp().unpack(q, e), want)
    assert torch.equal(cpp().unpack(m.gu_q[1], m.gu_e[1]), mxfp4.unpack(m.gu_q[1], m.gu_e[1]))


def test_experts_on_the_cpu():
    m = _experts()
    for T in (1, 5, 70):
        x = torch.randn(T, 64, generator=torch.Generator().manual_seed(T))
        want = _exact(m, x)
        err = ((m.one_by_one(x, *m.route(x)) - want).abs().max() / want.abs().max()).item()
        print(f"  {T} tokens: {err:.1e}")
        assert err < 1e-5


def test_plan():
    """Every pair is in exactly one tile, with its own expert, for any routing: also all tokens to the same experts. The
    kernels and PyTorch give the same plan."""
    from ember.gpu import mxfp4 as gpu_mxfp4
    from ember.gpu import q4_marlin
    from ember.gpu.mxfp4 import plan
    g = torch.Generator().manual_seed(1)
    for T, E, bm in ((1, 8, 16), (3, 8, 16), (40, 8, 16), (200, 32, 64), (64, 32, 16), (128, 32, 32), (1500, 32, 64)):
        some = torch.rand(T, E, generator=g).topk(4, dim=-1).indices
        for which in (some, some[:1].expand(T, 4)):
            got = [t.cpu() for t in plan(which.to(DEV), E, bm)]
            small, gpu_mxfp4.SMALL_PLAN = gpu_mxfp4.SMALL_PLAN, 0
            tiles, order, token = (t.cpu() for t in plan(which.to(DEV), E, bm))
            gpu_mxfp4.SMALL_PLAN = small
            real = tiles[:, 2] > 0
            assert torch.equal(got[0][:, 2], tiles[:, 2]) and torch.equal(got[0][real], tiles[real])
            assert torch.equal(got[1], order) and torch.equal(got[2], token)
            if GPU and q4_marlin.available() is None:           # Step 106: the CUDA sort
                again = [t.cpu() for t in plan(which.to(DEV), E, bm, cuda=True)]
                assert torch.equal(again[0][:, 2], tiles[:, 2]) and torch.equal(again[0][real], tiles[real])
                assert torch.equal(again[1], order) and torch.equal(again[2], token)
            seen = []
            for e, a, n in tiles.tolist():
                assert 0 <= n <= bm
                rows = order[a:a + n].long()
                assert (which.flatten()[rows] == e).all() and torch.equal(token[a:a + n].long(), rows // 4)
                seen += rows.tolist()
            assert sorted(seen) == list(range(4 * T))


def test_expert_kernels():
    _expert_kernels(_experts())
    _expert_kernels(_experts(e=(115, 137)))         # gpt-oss-20b's own range: weights above 1 too (Step 105)
    try:
        _experts(e=(193, 194)).for_gpu("slices")
        raise AssertionError("scales the kernels cannot hold were taken")
    except ValueError:
        pass


def _expert_kernels(m):
    from ember.gpu.mxfp4 import interleave, run
    xs = [torch.randn(T, 64, generator=torch.Generator().manual_seed(T)) for T in (1, 3, 33, 100)]
    for dtype, bar in ((torch.float32, 1e-5),) + (((torch.bfloat16, 2e-2),) if GPU else ()):
        want = [_exact(m, x, dtype) for x in xs]
        on = mxfp4.MxExperts(**{a: getattr(m, a).to(DEV) if getattr(m, a).dtype == torch.uint8 else getattr(m, a).to(DEV, dtype)
                                for a in m.ARRAYS}, top_k=4, limit=7.0)
        for order in ("file's order", "slices"):
            for x, y in zip(xs, want):
                p, which = (t.to(DEV) for t in m.route(x))
                err = ((run(on, x.to(DEV, dtype), p, which).cpu() - y).abs().max() / y.abs().max()).item()
                print(f"  {x.shape[0]} tokens, {str(dtype)[6:]}, {order}: {err:.1e}")
                assert err < bar
            if on.order == "file":
                on.for_gpu("slices")
        back = interleave(on.gu_q, on.gu_e, back=True)
        assert torch.equal(back[0].cpu(), m.gu_q) and torch.equal(back[1].cpu(), m.gu_e)


def test_lanes():
    """The CUDA kernels' order of the weights, taken apart again by the PTX manual's map (q4_marlin.unshuffle_q)."""
    from ember.gpu.mxfp4 import to_lanes
    from ember.gpu.q4_marlin import unshuffle_q
    m = _experts(inter=128)
    q, e = m.gu_q.clone(), m.gu_e.clone()
    to_lanes(q, e)
    E, N, NG = e.shape
    for i in range(E):
        back = unshuffle_q(q[i].reshape(-1).view(torch.int32).view(N // 32, NG, 32, 4))
        assert torch.equal(back, torch.stack([m.gu_q[i] & 15, m.gu_q[i] >> 4], -1).flatten(1).long())
        for col in (0, 5, 8, 31, 32, 77):
            assert torch.equal(e[i].view(N // 32, NG, 8, 4)[col // 32, :, col % 8, col % 32 // 8], m.gu_e[i, col])


def test_cuda_kernels():
    """Step 106: every configuration, for few and many rows, full and nearly empty tiles, one expert for all."""
    from ember.gpu import mxfp4 as gpu
    from ember.gpu import q4_marlin
    if not GPU or q4_marlin.available() is not None:
        return print("  skipped: no GPU, or the CUDA file cannot be built")
    for d, inter in ((64, 96), (320, 288)):                     # 2, 3, 10 and 9 groups; 6 and 2 slices, 18 and 10
        m = _experts(d=d, inter=inter, e=(115, 137))
        on = mxfp4.MxExperts(**{a: getattr(m, a).to(DEV) if getattr(m, a).dtype == torch.uint8 else getattr(m, a).to(DEV, torch.bfloat16)
                                for a in m.ARRAYS}, top_k=4, limit=7.0).for_gpu("lanes")
        keep = gpu.CUDA_TILES, gpu.cuda_rows_per_tile
        try:
            for T in (1, 3, 9, 70, 300):
                x = torch.randn(T, d, generator=torch.Generator().manual_seed(T))
                want = _exact(m, x, torch.bfloat16)
                p, which = (t.to(DEV) for t in m.route(x))
                ways = [(1, 0)] if T < 10 else []
                ways += [(bm, c) for c, (bm, _) in enumerate(gpu.CUDA_MM)]
                errs = []
                for bm, c in ways:
                    gpu.cuda_rows_per_tile = lambda *a: bm
                    gpu.CUDA_TILES = {bm: c}
                    y = gpu.run(on, x.to(DEV, torch.bfloat16), p, which)
                    errs.append(((y.cpu() - want).abs().max() / want.abs().max()).item())
                    assert errs[-1] < 2e-2, (d, T, bm, c, errs[-1])
                    assert torch.equal(y, gpu.run(on, x.to(DEV, torch.bfloat16), p, which)), "another result the second time"
                print(f"  d {d}, {T} tokens, {len(ways)} configurations: {min(errs):.1e} to {max(errs):.1e}")
        finally:
            gpu.CUDA_TILES, gpu.cuda_rows_per_tile = keep


def test_attention_with_sinks_and_window():
    """The two attention kernels against float64."""
    from ember.gpu import attention as ga
    from test_gpu_attention import make_case, prefill_case
    H, KVH, D, W = 16, 2, 64, 24
    sinks = torch.linspace(-3, 6, H).to(DEV)
    for window in (0, W):
        for s in (None, sinks):
            q, k, v, layer, tables, lens = make_case([1, 15, 16, 24, 25, 100], H, KVH, D, torch.float32)
            want = ga.reference(q, k, v, layer, tables, lens, D ** -0.5, torch.float64, s, window)
            for S in (1, 4):
                got = ga.paged_decode_attention(q, k, v, layer, tables, lens, D ** -0.5, splits=S, sinks=s, window=window)
                assert (got - want).abs().max() < 2e-5, (window, S)
            M, ga.PREFILL_M = ga.PREFILL_M, 64              # before the tiles are made
            q, k, v, layer, tables, lens, tiles = prefill_case([(0, 40), (37, 21), (90, 1)], H, KVH, D, torch.float32)
            want = ga.reference(q, k, v, layer, tables, lens, D ** -0.5, torch.float64, s, window)
            got = ga.paged_prefill_attention(q, k, v, layer, tables, lens, tiles, D ** -0.5, sinks=s, window=window)
            ga.PREFILL_M = M
            err = (got - want).abs().max().item()
            print(f"  window {window}, sinks {s is not None}: prompt kernel {err:.1e}")
            assert err < 2e-5


def tiny() -> Path:
    """A gpt-oss with random weights: 2 layers (window, no window), 8 experts, MXFP4 as in the real files."""
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(3)
    d, H, KVH, D, V, E = 64, 8, 2, 32, 512, 8
    cfg = dict(architectures=["GptOssForCausalLM"], model_type="gpt_oss", attention_bias=True, eos_token_id=1, head_dim=D,
               hidden_size=d, intermediate_size=96, layer_types=["sliding_attention", "full_attention"], sliding_window=20,
               max_position_embeddings=131072, num_attention_heads=H, num_key_value_heads=KVH, num_hidden_layers=2,
               num_experts_per_tok=4, num_local_experts=E, rms_norm_eps=1e-5, rope_theta=150000, swiglu_limit=7.0,
               tie_word_embeddings=False, vocab_size=V, quantization_config={"quant_method": "mxfp4"},
               rope_scaling=dict(beta_fast=32.0, beta_slow=1.0, factor=32.0, original_max_position_embeddings=4096,
                                 rope_type="yarn", truncate=False))

    def r(*shape, s=0.2):
        return torch.randn(shape, generator=g) * s
    w = {"model.embed_tokens.weight": r(V, d), "lm_head.weight": r(V, d), "model.norm.weight": 1 + r(d)}
    for i in range(2):
        p, m = f"model.layers.{i}.", _experts(E, d, 96, 4, seed=i)
        w |= {p + "input_layernorm.weight": 1 + r(d), p + "post_attention_layernorm.weight": 1 + r(d),
              p + "self_attn.sinks": r(H, s=2.0), p + "mlp.router.weight": m.router, p + "mlp.router.bias": m.router_bias}
        for n, a, b in (("q", H * D, d), ("k", KVH * D, d), ("v", KVH * D, d), ("o", d, H * D)):
            w |= {p + f"self_attn.{n}_proj.weight": r(a, b), p + f"self_attn.{n}_proj.bias": r(a)}
        for n, q, e, b in (("gate_up", m.gu_q, m.gu_e, m.gu_bias), ("down", m.down_q, m.down_e, m.down_bias)):
            x = p + f"mlp.experts.{n}_proj_"
            w |= {x + "blocks": q.reshape(*e.shape, 16).contiguous(), x + "scales": e, x + "bias": b}
    dr = tempfile.TemporaryDirectory()
    _made.append(dr)                                    # deleted when the test ends
    (Path(dr.name) / "config.json").write_text(json.dumps(cfg))
    save_file(w, Path(dr.name) / "model.safetensors", metadata={"format": "pt"})
    if (FILES / "tokenizer.json").exists():
        shutil.copy(FILES / "tokenizer.json", dr.name)
    return Path(dr.name)


def _all(model, ids):
    return model.forward(torch.tensor(ids), model.new_cache(), 0, all_logits=True)


def _hugging_face(path, ids):
    from transformers import GptOssForCausalLM, Mxfp4Config
    ref = GptOssForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="eager",
                                            quantization_config=Mxfp4Config(dequantize=True)).eval().float()
    with torch.inference_mode():
        return ref(torch.tensor(ids)[None]).logits[0].float()


def test_random_model_matches_hugging_face():
    try:
        from transformers import GptOssForCausalLM  # noqa: F401
    except ImportError:
        return print("  skipped: this transformers has no gpt-oss")
    path = tiny()
    ids = torch.randint(0, 512, (90,), generator=torch.Generator().manual_seed(0)).tolist()
    ref = _hugging_face(path, ids)
    m = Transformer.load(path, max_seq=256, kv_cache_mb=16)
    ours = _all(m, ids)
    diff, agree = (ours - ref).abs().max().item(), (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"  largest logit difference {diff:.1e} (logits up to {ref.abs().max():.0f}), same top token {agree:.0%}")
    assert diff < 1e-3 and agree == 1.0


def test_pieces_batches_and_kernels():
    """Pieces and batches like one pass; then the GPU's whole path (graph buffers, fused kernels, routing on the device)."""
    path = tiny()
    ids = torch.randint(0, 512, (150,), generator=torch.Generator().manual_seed(0)).tolist()
    whole = _all(Transformer.load(path, max_seq=256, kv_cache_mb=16), ids)
    for kernels in (False, True):
        m = Transformer.load(path, max_seq=256, kv_cache_mb=16, device=DEV if kernels else "cpu")
        if kernels:
            m.attention_kernel = m.cuda_graphs = m.fused_ops = "on"
            for L in m.layers:
                L.moe.kernels = "on"
                if L.moe.order == "file":
                    L.moe.for_gpu()
        c = m.new_cache()
        for a, b in ((0, 30), (30, 31), (31, 148), (148, 149), (149, 150)):
            err = (m.forward(torch.tensor(ids[a:b]), c, a)[0].cpu() - whole[b - 1]).abs().max().item()
            assert err < 2e-3, (kernels, a, b, err)
        parts = [ids[:40], ids[:7], ids[:1]]
        both = m.forward_batch([(torch.tensor(p), m.new_cache(), 0) for p in parts]).cpu()
        err = max((x - whole[len(p) - 1]).abs().max().item() for x, p in zip(both, parts))
        print(f"  {'GPU path' if kernels else 'CPU path'}: {err:.1e}")
        assert err < 2e-3
        assert not kernels or m._graphs.runs            # it did go through the graphs' buffers


def test_sleep():
    from ember.hosting.sleep import Sleeper
    ids = list(range(1, 60))
    m = Transformer.load(tiny(), max_seq=256, kv_cache_mb=16, device=DEV)
    want = _all(m, ids).cpu()
    m = Transformer.load(tiny(), max_seq=256, kv_cache_mb=16, device=DEV)
    m.sleeper = Sleeper(m)
    assert torch.equal(_all(m, ids).cpu(), want)
    m.sleeper.sleep()
    m.sleeper.wake()
    assert torch.equal(_all(m, ids).cpu(), want)


def test_harmony():
    """o200k and the chat format: only the final channel is the answer."""
    if not (FILES / "tokenizer.json").exists():
        return print("  skipped: no gpt-oss tokenizer")
    tk = Tokenizer(FILES)
    assert tk.encode("Hello world! Grüße, 東京 1234567", add_special_tokens=False) == \
        tk._tk.encode("Hello world! Grüße, 東京 1234567", add_special_tokens=False).ids
    text = tk.apply_chat_template([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])
    assert text.startswith("<|start|>system<|message|>You are ChatGPT") and text.endswith("<|start|>assistant")
    assert "<|start|>developer<|message|># Instructions\n\nBe brief.\n\n<|end|>" in text
    prompt = tk.encode_chat([{"role": "user", "content": "Hi"}])
    d = tk.decoder_for(prompt)
    assert isinstance(d, HarmonyDecoder)
    reply = "<|channel|>analysis<|message|>Think: 東京 😀.<|end|><|start|>assistant<|channel|>final<|message|>It is 東京 😀!<|return|>"
    said = "".join(d.push(i) for i in tk.encode(reply, add_special_tokens=False))
    assert (said, d.thinking) == ("It is 東京 😀!", "Think: 東京 😀."), (said, d.thinking)
    assert not isinstance(tk.decoder_for(tk.encode("Once upon a time")), HarmonyDecoder)


def test_real_layers_match_hugging_face():
    if not OSS4:
        return print("  skipped: OSS4 is not set")
    ids = Tokenizer(OSS4).encode((ROOT / "docs/concepts.md").read_text())[:400]
    ref = _hugging_face(OSS4, ids)
    gc.collect()
    ours = _all(Transformer.load(OSS4, max_seq=512, kv_cache_mb=256), ids)
    diff, agree = (ours - ref).abs().max().item(), (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"  largest logit difference {diff:.1e} (logits up to {ref.abs().max():.0f}), same top token {agree:.1%}")
    assert diff < 1e-2 and agree == 1.0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            print("--", name, flush=True)
            f()
            print("ok", name, flush=True)
