"""EAGLE-3 (Step 109): the drafter must make exactly the guesses of a second version of the head, written straight from the
formulas (whole text at once, no cache, no kernels), and must not change the text.

    python tests/speculative/test_eagle.py                                   # SmolLM with a random head
    MODEL=... HEAD=... DEVICE=cuda DTYPE=bfloat16 python tests/speculative/test_eagle.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember import Engine, SamplingParams  # noqa: E402

MODEL = os.environ.get("MODEL", str(ROOT / "models/SmolLM2-135M-Instruct"))
HEAD, DEVICE = os.environ.get("HEAD"), os.environ.get("DEVICE", "cpu")
DTYPE = os.environ.get("DTYPE", "float32")
ASK = ["List the days of the week.", "Write a Python function that adds two numbers, and explain it.", "Why is the sky blue?",
       "Count from 1 to 30, separated by commas."]


def random_head(d: int, V: int, words: int = 3000, H: int = 8, KVH: int = 2, D: int = 32, seed: int = 0, parallel: bool = False) -> str:
    g = torch.Generator().manual_seed(seed)
    path = Path(tempfile.mkdtemp())

    def m(*shape):
        return torch.randn(*shape, generator=g) / shape[-1] ** 0.5
    ids = torch.randperm(V, generator=g)[:words].sort().values
    p = "layers.0."
    w = {"embed_tokens.weight": m(V, d), "input_norm.weight": 1 + 0.1 * torch.randn(3 * d, generator=g), "fc.weight": m(d, 3 * d),
         p + "hidden_norm.weight": 1 + 0.1 * torch.randn(d, generator=g), p + "input_layernorm.weight": 1 + 0.1 * torch.randn(d, generator=g),
         p + "post_attention_layernorm.weight": 1 + 0.1 * torch.randn(d, generator=g), "norm.weight": 1 + 0.1 * torch.randn(d, generator=g),
         p + "self_attn.q_proj.weight": m(H * D, 2 * d), p + "self_attn.k_proj.weight": m(KVH * D, 2 * d),
         p + "self_attn.v_proj.weight": m(KVH * D, 2 * d), p + "self_attn.o_proj.weight": m(d, H * D),
         p + "mlp.gate_proj.weight": m(2 * d, d), p + "mlp.up_proj.weight": m(2 * d, d), p + "mlp.down_proj.weight": m(d, 2 * d),
         "lm_head.weight": m(words, d), "d2t": ids - torch.arange(words), "t2d": torch.zeros(V, dtype=torch.bool)}
    if parallel:                # P-EAGLE's file: more layers, other names, all words, no norm before fc, a placeholder
        for i in (1, 2):
            w |= {k.replace("layers.0.", f"layers.{i}."): m(*v.shape) if v.dim() == 2 else v.clone() for k, v in w.items()
                  if k.startswith(p) and "hidden_norm" not in k}
            for x, h in (("q", H), ("k", KVH), ("v", KVH)):
                w[f"layers.{i}.self_attn.{x}_proj.weight"] = m(h * D, d)
        w = {k.replace("layers.0.", "midlayer."): v for k, v in w.items() if k not in ("input_norm.weight", "d2t", "t2d")}
        w |= {"mask_hidden": torch.randn(1, 1, 3 * d, generator=g), "lm_head.weight": m(V, d)}
        save_file({k: v.contiguous() for k, v in w.items()}, path / "model.safetensors")
        (path / "config.json").write_text(json.dumps({
            "ptd_token_id": 5, "draft_vocab_size": V, "hidden_size": d, "vocab_size": V, "num_hidden_layers": 3, "num_attention_heads": H,
            "num_key_value_heads": KVH, "head_dim": D, "intermediate_size": 2 * d, "rms_norm_eps": 1e-5, "rope_theta": 500000.0,
            "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 8192,
                             "rope_type": "llama3"}}))
        return str(path)
    save_file({k: v.contiguous() for k, v in w.items()}, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps({
        "speculators_model_type": "eagle3", "draft_vocab_size": words, "norm_before_fc": True, "norm_before_residual": True,
        "eagle_aux_hidden_state_layer_ids": None, "transformer_layer_config": {
            "hidden_size": d, "vocab_size": V, "num_hidden_layers": 1, "num_attention_heads": H, "num_key_value_heads": KVH, "head_dim": D,
            "intermediate_size": 2 * d, "rms_norm_eps": 1e-5, "rope_theta": 10000.0}}))
    return str(path)


class Reference:
    """The head as vLLM 0.35's llama_eagle3.py describes it, in the dtype of the model."""

    def __init__(self, path: str, target, dtype):
        self.w = {k.replace("midlayer.", "layers.0."): v.to(DEVICE, dtype) if v.is_floating_point() else v.to(DEVICE)
                  for k, v in load_file(Path(path) / "model.safetensors").items()}
        self.raw = json.loads((Path(path) / "config.json").read_text())
        self.t, self.blank = self.raw.get("transformer_layer_config", self.raw), self.raw.get("ptd_token_id")
        self.target, n = target, target.cfg.n_layers
        self.at = self.raw.get("eagle_aux_hidden_state_layer_ids") or (2, n // 2, n - 3)

    def norm(self, x, name):
        x = x.float()
        eps = self.t["rms_norm_eps"]
        return (x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()).to(self.w[name].dtype) * self.w[name]

    def layer(self, tokens, h):
        """tokens [T] (each the one after its state), h [T, d] -> scores [T, words], states [T, d]."""
        w, p = self.w, "layers.0."
        e = self.norm(w["embed_tokens.weight"][tokens], p + "input_layernorm.weight")
        hn = self.norm(h, p + "hidden_norm.weight")
        x = self.block(p, torch.cat([e, hn], -1), hn if self.raw.get("norm_before_residual") else h)
        for i in range(1, self.t["num_hidden_layers"]):
            x = self.block(f"layers.{i}.", self.norm(x, f"layers.{i}.input_layernorm.weight"), x)
        return self.norm(x, "norm.weight") @ w["lm_head.weight"].T, x

    def block(self, p, x, h):
        """x: what attention reads, h: the residual"""
        w, t, tokens = self.w, self.t, x
        H, KVH, D, T = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"], len(tokens)
        f = torch.arange(T, device=x.device)[:, None].float() / t["rope_theta"] ** (torch.arange(0, D, 2, device=x.device).float() / D)
        if t.get("rope_scaling"):               # Llama 3.1's: slow waves 8 times slower, a smooth change in between
            r = t["rope_scaling"]
            freq = f[1] if T > 1 else torch.zeros(D // 2)
            wave, old = 2 * torch.pi / freq, r["original_max_position_embeddings"]
            lo, hi = old / r["low_freq_factor"], old / r["high_freq_factor"]
            mix = ((old / wave - r["low_freq_factor"]) / (r["high_freq_factor"] - r["low_freq_factor"])).clamp(0, 1)
            scaled = torch.where(wave > lo, freq / r["factor"], torch.where(wave < hi, freq, (1 - mix) * freq / r["factor"] + mix * freq))
            f = torch.arange(T, device=x.device)[:, None].float() * scaled

        def split(name, heads):
            return (x @ w[p + f"self_attn.{name}_proj.weight"].T).view(T, heads, D).transpose(0, 1).float()

        def turn(v):
            a, b = v[..., :D // 2], v[..., D // 2:]
            return torch.cat([a * f.cos() - b * f.sin(), b * f.cos() + a * f.sin()], -1)
        q, k, v = turn(split("q", H)), turn(split("k", KVH)), split("v", KVH)
        k, v = (z.repeat_interleave(H // KVH, 0) for z in (k, v))
        a = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        x = h + a.transpose(0, 1).reshape(T, -1).to(h.dtype) @ w[p + "self_attn.o_proj.weight"].T
        y = self.norm(x, p + "post_attention_layernorm.weight")
        y = F.silu(y @ w[p + "mlp.gate_proj.weight"].T) * (y @ w[p + "mlp.up_proj.weight"].T)
        return x + y @ w[p + "mlp.down_proj.weight"].T

    @torch.inference_mode()
    def guesses(self, history: list[int], k: int) -> tuple[list[int], list[float]]:
        """k guesses after `history`, and the distance between the best two scores at each."""
        m = self.target
        parts, plain = [], type(m)._plain_layers
        tap, m.tap = m.tap, None
        # the target's states, layer by layer, from nothing
        layers = m.layers
        cache = m.new_cache(len(history))
        cache.prepare_write(0, len(history) - 1)
        x = m.embed[torch.tensor(history[:-1], device=DEVICE)].to(m.dtype)
        T = len(history) - 1
        cos, sin = m.rope_cos[:T], m.rope_sin[:T]
        from ember.model.layers import rms_norm
        for i, L in enumerate(layers):
            if i in self.at:
                parts.append(x)
            if len(parts) == len(self.at):
                break
            x = x + m._attention(rms_norm(x, L.attn_norm, m.cfg.rms_norm_eps), L, i, [(None, cache, 0)], [T], cos, sin)
            x = x + m._mlp(rms_norm(x, L.mlp_norm, m.cfg.rms_norm_eps), L)
        m.tap = tap
        cache.free()
        h = torch.cat(parts, -1)
        if self.blank is not None:                  # k - 1 placeholders, all guesses from one pass
            h = torch.cat([h, self.w["mask_hidden"].view(1, -1).expand(k - 1, -1)])
        if self.raw.get("norm_before_fc"):
            h = self.norm(h, "input_norm.weight")
        h = h @ self.w["fc.weight"].T
        toks, out, gaps = torch.tensor(history[1:], device=DEVICE), [], []
        if self.blank is not None:
            toks = torch.cat([toks, torch.full((k - 1,), self.blank, device=DEVICE)])
            best = self.layer(toks, h)[0][-k:].float().topk(2)
            return best.indices[:, 0].tolist(), (best.values[:, 0] - best.values[:, 1]).tolist()
        for _ in range(k):
            scores, states = self.layer(toks, h)
            scores, last = scores[-1:], states[-1:]
            best = scores[0].float().topk(2)
            word = int(best.indices[0])
            out.append(word + int(self.w["d2t"][word]))
            gaps.append(float(best.values[0] - best.values[1]))
            toks, h = torch.cat([toks, torch.tensor([out[-1]], device=DEVICE)]), torch.cat([h, last])
        return out, gaps


def compare(eng, ref, params, tokens: int = 40, tie: float = 0.0) -> tuple[int, int]:
    """Runs ASK together; every guess against the reference. The engine then gets guesses that are partly right (from the
    plain text), so that rounds of every length and rollbacks happen."""
    def run():
        seqs = [eng.new_sequence(eng.tokenizer.encode_chat([{"role": "user", "content": q}]), params) for q in ASK]
        for s in seqs:
            eng.submit(s)
        while not all(s.done for s in seqs):
            eng.step()
        return [s.history for s in seqs]
    drafter, eng.drafter = eng.drafter, None
    want = run()
    eng.drafter, eng.adaptive, eng.spec_k = drafter, False, 3
    real, seen, off = drafter.propose, [0], []

    def propose(seqs, ks):
        out = real(seqs, ks)
        for s, k, g in zip(seqs, ks, out):
            if k and params.repetition_penalty == 1.0:
                r, gaps = ref.guesses(s.history, k)
                seen[0] += 1
                j = next((j for j in range(k) if r[j] != g[j]), None)
                if j is not None and gaps[j] > tie:
                    off.append((len(s.history), g, r, gaps))
            if not HEAD:
                full = next(w for w in want if w[:len(s.prompt)] == s.prompt)
                n = len(s.history)
                right = (n * 7) % 4
                g[:] = [full[n + j] if j < right and n + j < len(full) else t for j, t in enumerate(g)]
        return out
    drafter.propose = propose
    got = run()
    drafter.propose = real
    same = sum(a == b for a, b in zip(want, got))
    print(f"  penalty {params.repetition_penalty}: {seen[0]} rounds against the reference, {len(off)} differ; {same} of {len(ASK)} texts the same")
    for o in off[:5]:
        print("   ", o)
    return len(off), same


def test_eagle3():
    one(False if not HEAD else None)


def test_p_eagle():
    if HEAD:
        pytest.skip("the head named by HEAD is tested in test_eagle3")
    one(True)


def main():
    for parallel in ([False, True] if not HEAD else [None]):
        print("P-EAGLE" if parallel else "EAGLE-3" if parallel is False else HEAD)
        one(parallel)


def one(parallel):
    from ember.model.transformer import Transformer
    probe = json.loads((Path(MODEL) / "config.json").read_text())
    head = HEAD or random_head(probe["hidden_size"], probe["vocab_size"], parallel=parallel)
    eng = Engine(MODEL, quant="none", dtype=DTYPE, device=DEVICE, max_seq=2048, prefix_cache_mb=64, kv_cache_mb=512, draft=head)
    ref = Reference(head, eng.model, eng.model.dtype)
    greedy = dict(temperature=0, max_tokens=40, ignore_eos=True)
    # "kernels" takes many minutes without a GPU
    modes = ["as served"] if DEVICE == "cuda" else os.environ.get("MODES", "plain").split(",")
    for mode in modes:
        if mode == "kernels":                       # the same code as on a GPU, in Triton's interpreter
            for m in (eng.model, eng.drafter.model):
                m.attention_kernel = m.cuda_graphs = m.fused_ops = "on"
            greedy["max_tokens"] = 4
            ASK[:] = ASK[:2]
        print(mode)
        for pen in (1.0, 1.1):
            off, same = compare(eng, ref, SamplingParams(repetition_penalty=pen, **greedy), tie=0.5 if DTYPE != "float32" else 1e-3)
            if DEVICE == "cpu":
                assert not off and same == len(ASK)
    pool = eng.drafter.model.kv_pool()
    assert len(pool.free) + bool(getattr(eng.drafter.model, "_graphs", None)) == pool.n_blocks, "the head's cache kept blocks"
    print("ok")


if __name__ == "__main__":
    main()
