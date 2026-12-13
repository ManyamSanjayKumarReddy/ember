"""The transformer: turns token IDs into next-token scores (logits).

Read this file top to bottom; each function is one concept.

Shape names used in comments:
    T   = number of new tokens in this forward call (whole prompt, or 1 when decoding)
    S   = total tokens the model can see (past tokens in the cache + the T new ones)
    H   = query heads, KVH = key/value heads, G = H // KVH (queries per KV head)
    D   = head_dim, d = hidden_size, V = vocab_size
"""

from __future__ import annotations

import json
import sys
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .config import ModelConfig
from .quant import SMALL_M, Int8Embedding, Int8Linear, fuse, linear


# ----------------------------------------------------------------------------
# 1. RMSNorm: divide a vector by its root-mean-square, then scale per channel.
# ----------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Computed in float32 even if the model runs in a lower precision,
    # because squaring small/large numbers loses accuracy in 16-bit.
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf.to(x.dtype) * weight


# ----------------------------------------------------------------------------
# 2. RoPE: rotary position embeddings.
#
# Each head vector of size D is treated as D/2 pairs (x[i], x[i + D/2]).
# Pair i is rotated by angle  position * freq[i].  Low i => fast rotation,
# high i => slow rotation. Because both q and k are rotated, their dot
# product ends up depending on the *distance* between the two positions.
# ----------------------------------------------------------------------------
def build_rope_tables(cfg: ModelConfig, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    D = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    inv_freq = _apply_rope_scaling(inv_freq, cfg.rope_scaling)
    positions = torch.arange(max_seq, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)            # [max_seq, D/2]
    return angles.cos().float(), angles.sin().float()


def _apply_rope_scaling(inv_freq: torch.Tensor, scaling: dict | None) -> torch.Tensor:
    """Llama-3.x stretches the slow frequencies so it can handle longer contexts."""
    if not scaling:
        return inv_freq
    kind = scaling.get("rope_type", scaling.get("type"))
    if kind == "linear":
        return inv_freq / scaling["factor"]
    if kind == "llama3":
        factor = scaling["factor"]
        low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
        old_ctx = scaling["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv_freq
        scaled = torch.where(wavelen > old_ctx / low, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = (wavelen >= old_ctx / high) & (wavelen <= old_ctx / low)
        return torch.where(medium, smoothed, scaled)
    if kind in (None, "default"):
        return inv_freq
    raise ValueError(f"rope_scaling type {kind!r} not supported yet")


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, heads, D]; cos/sin: [T, D/2] for the positions of these T tokens."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos[:, None, :], sin[:, None, :]          # broadcast over heads
    # 2D rotation of each (x1, x2) pair:
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


# ----------------------------------------------------------------------------
# 3. KV cache: remember keys/values of every token we've already processed.
#
# Without it, generating token #500 would recompute attention inputs for
# tokens 1..499 again. With it, each new token costs one "row" of work.
# ----------------------------------------------------------------------------
class KVCache:
    def __init__(self, cfg: ModelConfig, max_seq: int, dtype: torch.dtype):
        shape = (cfg.n_layers, max_seq, cfg.n_kv_heads, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype)
        self.v = torch.zeros(shape, dtype=dtype)
        self.max_seq = max_seq
        self.length = 0  # how many positions are filled

    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes

    def ensure_capacity(self, n: int, limit: int) -> None:
        """Make room for at least n positions (never more than `limit`).

        Grows by reallocating and copying the filled part. Growing to at least
        double the old size means repeated small growths stay cheap overall.
        """
        if n <= self.max_seq:
            return
        new = min(max(n, 2 * self.max_seq), limit)
        if new < n:
            raise ValueError(f"Context full: need {n} positions, limit is {limit}")
        shape = (self.k.shape[0], new, *self.k.shape[2:])
        for name in ("k", "v"):
            old = getattr(self, name)
            grown = torch.zeros(shape, dtype=old.dtype)
            grown[:, :self.length] = old[:, :self.length]
            setattr(self, name, grown)
        self.max_seq = new

    def copy_prefix(self, n: int, capacity: int) -> "KVCache":
        """A new cache holding a copy of this cache's first n positions."""
        out = KVCache.__new__(KVCache)
        shape = (self.k.shape[0], capacity, *self.k.shape[2:])
        out.k = torch.zeros(shape, dtype=self.k.dtype)
        out.v = torch.zeros(shape, dtype=self.v.dtype)
        out.k[:, :n] = self.k[:, :n]
        out.v[:, :n] = self.v[:, :n]
        out.max_seq, out.length = capacity, n
        return out


# ----------------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------------
@dataclass
class LayerWeights:
    # Q, K and V projections stacked into one matrix (and gate + up likewise), so
    # each needs a single matmul call instead of several (BUILD_LOG Step 15).
    attn_norm: torch.Tensor
    wqkv: torch.Tensor            # [(H + 2*KVH) * D, d]
    bqkv: torch.Tensor | None
    wo: torch.Tensor
    q_norm: torch.Tensor | None
    k_norm: torch.Tensor | None
    mlp_norm: torch.Tensor
    w_gate_up: torch.Tensor       # [2 * intermediate, d]: gate rows, then up rows
    w_down: torch.Tensor


class Transformer:
    def __init__(self, cfg: ModelConfig, weights: dict[str, torch.Tensor],
                 max_seq: int, dtype: torch.dtype):
        self.cfg = cfg
        self.dtype = dtype
        self.max_seq = max_seq

        def w(name: str) -> torch.Tensor:
            return weights.pop(name)

        def opt(name: str) -> torch.Tensor | None:
            return weights.pop(name, None)

        self.embed = w("model.embed_tokens.weight")                 # [V, d]
        self.layers: list[LayerWeights] = []
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            a = p + "self_attn."
            biases = [opt(a + n + "_proj.bias") for n in "qkv"]
            self.layers.append(LayerWeights(
                attn_norm=w(p + "input_layernorm.weight"),
                wqkv=fuse([w(a + "q_proj.weight"), w(a + "k_proj.weight"), w(a + "v_proj.weight")]),
                bqkv=torch.cat(biases) if biases[0] is not None else None,
                wo=w(a + "o_proj.weight"),
                q_norm=opt(a + "q_norm.weight"),
                k_norm=opt(a + "k_norm.weight"),
                mlp_norm=w(p + "post_attention_layernorm.weight"),
                w_gate_up=fuse([w(p + "mlp.gate_proj.weight"), w(p + "mlp.up_proj.weight")]),
                w_down=w(p + "mlp.down_proj.weight"),
            ))
        self.final_norm = w("model.norm.weight")
        # Many small models reuse the embedding matrix as the output layer
        # ("tied" embeddings); then the file has no separate lm_head.
        self.lm_head = opt("lm_head.weight")
        if self.lm_head is None:
            self.lm_head = self.embed
        leftover = [k for k in weights if "rotary_emb" not in k]
        if leftover:
            raise ValueError(f"Unused weights (unsupported variant?): {leftover[:5]}")

        self.rope_cos, self.rope_sin = build_rope_tables(cfg, max_seq)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, model_dir: str | Path, dtype: torch.dtype = torch.float32,
             max_seq: int = 4096, quant: str = "auto", prefill: str = "auto",
             repack: bool = True) -> "Transformer":
        """quant: "none" (float), "int8" (ours), "gguf" (a .gguf file's packed formats), or "auto":
        gguf for .gguf files, none otherwise. repack: GGUF Q4_K matrices are rearranged at load time
        for the faster kernel (Step 49); False keeps the file's layout (for comparisons)."""
        model_dir = Path(model_dir)
        weights: dict[str, torch.Tensor] = {}

        def add(name: str, t: torch.Tensor) -> None:
            if quant == "int8" and name.endswith(("proj.weight", "lm_head.weight")):
                # Quantize right away: the float copy of this one tensor is
                # freed before the next is read, so peak RAM stays small.
                weights[name] = Int8Linear(t)
            elif quant == "int8" and name == "model.embed_tokens.weight":
                weights[name] = Int8Embedding(t)
                if cfg.tie_word_embeddings:   # output layer shares this matrix
                    weights.setdefault("lm_head.weight", Int8Linear(t))
            else:
                weights[name] = t.to(dtype).contiguous()

        if model_dir.suffix == ".gguf":
            from .ggml_quants import dequantize
            from .gguf import GGUFFile
            from .gguf_model import config_from_gguf, hf_name, tensor_rows
            from .quant import GGUFEmbedding, GGUFLinear, repack as repack_rows, rust_supports
            g = GGUFFile(model_dir)
            cfg = config_from_gguf(g)
            if quant == "auto":
                quant = "gguf"
            converted = set()
            for name, info in g.tensors.items():
                hf, raw = hf_name(name), tensor_rows(g, cfg, name)
                if quant == "gguf" and len(info.shape) == 2:
                    # Stage 8, Step 40: keep the file's packed format (zero-copy views of the file).
                    if hf == "model.embed_tokens.weight":
                        weights[hf] = GGUFEmbedding(raw, info.type_id)
                        if cfg.tie_word_embeddings and rust_supports(info.type_id):
                            weights.setdefault("lm_head.weight", GGUFLinear([(raw, info.type_id)]))
                        continue
                    if rust_supports(info.type_id):
                        tid = info.type_id
                        if repack:
                            raw, tid = repack_rows(raw, tid)
                            if tid != info.type_id:
                                info.release()   # one copy in RAM: the file's pages go back to the OS
                        weights[hf] = GGUFLinear([(raw, tid)])
                        continue
                    converted.add(info.type.name)       # no Rust kernel for it: our int8 instead
                    weights[hf] = Int8Linear(torch.from_numpy(dequantize(raw, info.type_id)))
                    continue
                # Step 39: unpack to float32, then as for Hugging Face weights (float or our int8).
                add(hf, torch.from_numpy(dequantize(raw, info.type_id)))
            if quant == "gguf" and cfg.tie_word_embeddings and "lm_head.weight" not in weights:
                weights["lm_head.weight"] = Int8Linear(weights["model.embed_tokens.weight"][
                    torch.arange(cfg.vocab_size)])
            if converted:
                print(f"note: {', '.join(sorted(converted))} weights converted to int8 "
                      "(no packed kernel for them yet)", file=sys.stderr)
        else:
            if quant == "auto":
                quant = "none"
            cfg = ModelConfig.from_dir(model_dir)
            # Big models split weights across several files ("shards") listed in an index.
            index = model_dir / "model.safetensors.index.json"
            if index.exists():
                files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            else:
                files = ["model.safetensors"]
            for fname in files:
                # safe_open memory-maps the file: tensors are read lazily, one at a time,
                # so we never hold both the bf16 and float32 copy of the whole model.
                with safe_open(model_dir / fname, framework="pt") as f:
                    for name in f.keys():
                        add(name, f.get_tensor(name))
        max_seq = min(max_seq, cfg.max_position_embeddings)
        model = cls(cfg, weights, max_seq, dtype)
        model.quant = quant
        model.prefill = model.set_prefill(prefill)
        return model

    def set_prefill(self, mode: str) -> str:
        """Choose how int8 layers process prompt chunks (quant.PREFILL_MODES).
        "auto" (default): W8A8 when it can run here (int8 weights, engine_rs built,
        AVX-VNNI), else W8A16. An explicit "w8a8" that can't run falls back to W8A16
        with a warning. Returns the mode actually used. lm_head always stays W8A16."""
        from .kernels import w8a8_available
        from .quant import PREFILL_MODES, Int8Linear, w8a8_group
        if mode not in PREFILL_MODES + ("auto",):
            raise ValueError(f"prefill must be one of {PREFILL_MODES + ('auto',)}")
        if mode in ("w8a8", "auto"):
            reason = (w8a8_available() if self.quant == "int8"
                      else "it needs int8 weights (--quant int8)")
            if reason and mode == "w8a8":
                print(f"warning: --prefill w8a8 unavailable: {reason}; using w8a16", file=sys.stderr)
            mode = "w8a16" if reason else "w8a8"
        for L in self.layers:
            for w in (L.wqkv, L.wo, L.w_gate_up, L.w_down):
                if isinstance(w, Int8Linear):
                    w.prefill = mode if w8a8_group(w.shape[1]) else "w8a16"
        # Whole layers in Rust (Steps 35, 41) for Llama/Qwen2-style float32 layers whose
        # four matmuls Rust can do: int8 (W8A16 for decode, W8A8 for prompt chunks) or
        # packed GGUF formats. rust_chunks: prompt chunks too (int8 ones only with w8a8).
        from .kernels import rust
        from .quant import GGUFLinear, rust_supports

        def rust_can(w) -> bool:
            if isinstance(w, GGUFLinear):
                return all(rust_supports(tid) for _, tid in w.parts)
            return isinstance(w, Int8Linear) and w8a8_group(w.shape[1]) is not None

        mats = [w for L in self.layers for w in (L.wqkv, L.wo, L.w_gate_up, L.w_down)]
        self.rust_layers = (rust() is not None and self.dtype == torch.float32
                            and all(L.q_norm is None for L in self.layers)
                            and all(rust_can(w) for w in mats))
        self.rust_chunks = self.rust_layers and (
            mode == "w8a8" or not any(isinstance(w, Int8Linear) for w in mats))
        self.prefill = mode
        return mode

    def _rust_layer_args(self) -> list[tuple]:
        """Per layer, the weights in the form engine_rs.forward_layer takes (numpy arrays
        sharing memory with the model's): built once."""
        from .quant import GGUFLinear

        def arg(w):   # int8: a (q, scale, wsum, group) tuple; GGUF: a list of parts
            return list(w.parts) if isinstance(w, GGUFLinear) else w.w8a8_args()

        if getattr(self, "_rust_args", None) is None:
            self._rust_args = [
                (L.attn_norm.numpy(), arg(L.wqkv),
                 None if L.bqkv is None else L.bqkv.numpy(), arg(L.wo),
                 L.mlp_norm.numpy(), arg(L.w_gate_up), arg(L.w_down))
                for L in self.layers]
        return self._rust_args

    def _rust_stack(self):
        """The layers' weights handed to Rust once (engine_rs.Layers), built on first use."""
        if getattr(self, "_rust_layers_obj", None) is None:
            from .kernels import rust
            self._rust_layers_obj = rust().Layers(self._rust_layer_args())
        return self._rust_layers_obj

    def new_cache(self, max_seq: int | None = None) -> KVCache:
        return KVCache(self.cfg, max_seq or self.max_seq, self.dtype)

    def weight_bytes(self) -> int:
        seen, total = set(), 0
        tensors = [self.embed, self.final_norm, self.lm_head]
        for L in self.layers:
            tensors += [t for t in vars(L).values() if t is not None]
        for t in tensors:
            if id(t) not in seen:
                seen.add(id(t))
                total += t.nbytes
        return total

    # ------------------------------------------------------------- attention
    def _attention(self, x: torch.Tensor, L: LayerWeights, layer_idx: int,
                   seqs: list, lens: list[int], cos: torch.Tensor,
                   sin: torch.Tensor) -> torch.Tensor:
        """x holds the new tokens of *all* sequences, stacked: [sum(lens), d]."""
        cfg = self.cfg
        N = x.shape[0]
        H, KVH, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim

        # Project every token of every sequence at once (one fused matmul):
        # this is where batching pays off, since the weights are read once.
        q, k, v = linear(x, L.wqkv, L.bqkv).split([H * D, KVH * D, KVH * D], dim=-1)
        q = q.reshape(N, H, D)
        k = k.reshape(N, KVH, D)
        v = v.reshape(N, KVH, D)

        if L.q_norm is not None:  # Qwen3
            q = rms_norm(q, L.q_norm, cfg.rms_norm_eps)
            k = rms_norm(k, L.k_norm, cfg.rms_norm_eps)

        # Encode each token's own position into its q and k.
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # Attention itself is per sequence: each has its own cache and length.
        outs, off = [], 0
        for (_, cache, start), T in zip(seqs, lens):
            outs.append(self._attend(q[off:off + T], k[off:off + T], v[off:off + T],
                                     layer_idx, cache, start))
            off += T
        out = outs[0] if len(outs) == 1 else torch.cat(outs)
        return linear(out, L.wo)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                layer_idx: int, cache: KVCache, start: int) -> torch.Tensor:
        """Attention for one sequence's T new tokens at positions start..start+T-1."""
        cfg = self.cfg
        T = q.shape[0]
        H, KVH, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        G = H // KVH

        # Save this step's keys/values, then read back everything seen so far.
        S = start + T
        cache.k[layer_idx, start:S] = k
        cache.v[layer_idx, start:S] = v
        keys = cache.k[layer_idx, :S]                       # [S, KVH, D]
        values = cache.v[layer_idx, :S]

        # Grouped-Query Attention: query heads h = kv*G + g share KV head kv.
        # Reshape queries into [KVH, G, T, D] so one KV head serves its G queries
        # by broadcasting (no copying of K/V).
        q = q.reshape(T, KVH, G, D).permute(1, 2, 0, 3)     # [KVH, G, T, D]
        keys = keys.permute(1, 0, 2).unsqueeze(1)           # [KVH, 1, S, D]
        values = values.permute(1, 0, 2).unsqueeze(1)       # [KVH, 1, S, D]

        # How much should each query attend to each key?
        scores = (q @ keys.transpose(-1, -2)) / math.sqrt(D)  # [KVH, G, T, S]

        # Causal mask: the token at absolute position (start+i) must not
        # see keys at positions > start+i. When decoding (T == 1) the single
        # new token may see everything, so no mask is needed.
        if T > 1:
            q_pos = torch.arange(start, S).unsqueeze(1)     # [T, 1]
            k_pos = torch.arange(S).unsqueeze(0)            # [1, S]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = probs @ values                                # [KVH, G, T, D]
        return out.permute(2, 0, 1, 3).reshape(T, H * D)   # back to [T, H*D]

    # ------------------------------------------------------------------- MLP
    @staticmethod
    def _mlp(x: torch.Tensor, L: LayerWeights) -> torch.Tensor:
        # SwiGLU: a "gate" decides, per hidden unit, how much of "up" passes.
        gate, up = linear(x, L.w_gate_up).chunk(2, dim=-1)
        return linear(F.silu(gate) * up, L.w_down)

    # --------------------------------------------------------------- forward
    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, cache: KVCache, start: int,
                all_logits: bool = False) -> torch.Tensor:
        """Run T new tokens (at positions start..start+T-1) of one sequence.

        Returns float32 logits: [T, V] if all_logits else [1, V] (just the last
        token, which is all generation needs; this skips a big matmul).
        """
        return self.forward_batch([(tokens, cache, start)], all_logits=all_logits)

    @torch.inference_mode()
    def forward_batch(self, seqs: list[tuple[torch.Tensor, KVCache, int]],
                      all_logits: bool = False) -> torch.Tensor:
        """Run new tokens of several sequences together (continuous batching).

        seqs: (tokens [T_i], that sequence's KV cache, position of its first new token).
        Sequences may be at different stages: one prefilling a 200-token chunk
        while others decode a single token each.

        Returns float32 logits for the last new token of each sequence: [len(seqs), V].
        With all_logits (single sequence only): logits for every token, [T, V].
        """
        lens = [len(t) for t, _, _ in seqs]
        for (_, cache, start), T in zip(seqs, lens):
            if start + T > cache.max_seq:
                raise ValueError(f"Context full: {start + T} > {cache.max_seq} tokens")

        tokens = torch.cat([t for t, _, _ in seqs]) if len(seqs) > 1 else seqs[0][0]
        if len(seqs) == 1:
            s0 = seqs[0][2]
            cos, sin = self.rope_cos[s0:s0 + lens[0]], self.rope_sin[s0:s0 + lens[0]]
        else:
            positions = torch.cat([torch.arange(s, s + T) for (_, _, s), T in zip(seqs, lens)])
            cos, sin = self.rope_cos[positions], self.rope_sin[positions]

        x = self.embed[tokens].to(self.dtype)               # [sum(lens), d]
        eps = self.cfg.rms_norm_eps
        if len(seqs) == 1 and getattr(self, "rust_layers", False) and (
                lens[0] <= SMALL_M or self.rust_chunks):
            # One sequence (a decode step, a speculative check or a prompt chunk):
            # each whole layer in Rust (Steps 35, 41).
            from .kernels import rust
            x = x.contiguous()
            xn, cn, sn = x.numpy(), cos.contiguous().numpy(), sin.contiguous().numpy()
            cache, start = seqs[0][1], seqs[0][2]
            # all layers in one call (Step 44c)
            self._rust_stack().forward(xn, cache.k.numpy(), cache.v.numpy(), start, cn, sn, eps)
        else:
            for i, L in enumerate(self.layers):
                x = x + self._attention(rms_norm(x, L.attn_norm, eps), L, i, seqs, lens, cos, sin)
                x = x + self._mlp(rms_norm(x, L.mlp_norm, eps), L)
        for (_, cache, start), T in zip(seqs, lens):
            cache.length = start + T

        if all_logits:
            assert len(seqs) == 1, "all_logits is only supported for a single sequence"
        else:
            # Row index of each sequence's last token in the stacked matrix.
            last = torch.tensor(lens).cumsum(0) - 1
            x = x[last]
        x = rms_norm(x, self.final_norm, eps)
        return linear(x, self.lm_head).float()
