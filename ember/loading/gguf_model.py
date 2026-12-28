"""Turning a GGUF file into what our engine needs: config, weights, tokenizer.

GGUF names tensors its own way (blk.3.ffn_down.weight); we translate to the
Hugging Face names ember/model/transformer.py already uses (model.layers.3.mlp.down_proj.weight),
so the transformer code doesn't care where the weights came from.
"""

from __future__ import annotations

import re

import numpy as np

from ..model.config import ModelConfig
from .gguf import GGUFFile

SUPPORTED_ARCHS = ("qwen2", "qwen3", "llama")

# GGUF tensor name (inside blk.N.) -> Hugging Face name (inside model.layers.N.)
_LAYER_NAMES = {
    "attn_norm": "input_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_GLOBAL_NAMES = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}

# Special tokens that end a turn, by text (like llama.cpp, which also recognizes them by name:
# GGUF files often list only one end-of-sequence id, but instruct models use several).
_END_TOKENS = {"<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end|>",
               "<end_of_turn>", "<|end_of_text|>"}
TOKEN_CONTROL = 3


def hf_name(name: str) -> str:
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.(weight|bias)", name)
    if m:
        if m.group(2) not in _LAYER_NAMES:
            raise ValueError(f"unknown tensor {name}")
        return f"model.layers.{m.group(1)}.{_LAYER_NAMES[m.group(2)]}.{m.group(3)}"
    base, _, kind = name.rpartition(".")
    if base not in _GLOBAL_NAMES:
        raise ValueError(f"unknown tensor {name}")
    return f"{_GLOBAL_NAMES[base]}.{kind}"


def config_from_gguf(g: GGUFFile) -> ModelConfig:
    arch = g.arch()
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"GGUF architecture {arch!r} is not supported yet (supported: {SUPPORTED_ARCHS})")
    if "rope_freqs.weight" in g.tensors:
        raise ValueError("this file uses precomputed RoPE frequencies (Llama 3.1-style scaling): not supported yet")
    n_heads = int(g.get("attention.head_count"))
    hidden = int(g.get("embedding_length"))
    scaling = None
    if g.get("rope.scaling.type") == "linear":
        scaling = {"rope_type": "linear", "factor": float(g.get("rope.scaling.factor"))}
    elif g.get("rope.scaling.type") not in (None, "none"):
        raise ValueError(f"RoPE scaling {g.get('rope.scaling.type')!r} not supported yet")

    tokens = g.metadata["tokenizer.ggml.tokens"]
    types = g.metadata.get("tokenizer.ggml.token_type", [])
    eos = {g.metadata[k] for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                   "tokenizer.ggml.eom_token_id") if k in g.metadata}
    eos |= {i for i, t in enumerate(tokens) if t in _END_TOKENS and i < len(types)
            and types[i] == TOKEN_CONTROL}
    return ModelConfig(
        vocab_size=g.tensors["token_embd.weight"].shape[0],   # can be > len(tokens) (padded)
        hidden_size=hidden,
        intermediate_size=int(g.get("feed_forward_length")),
        n_layers=int(g.get("block_count")),
        n_heads=n_heads,
        n_kv_heads=int(g.get("attention.head_count_kv", n_heads)),
        head_dim=int(g.get("attention.key_length", hidden // n_heads)),
        rms_norm_eps=float(g.get("attention.layer_norm_rms_epsilon", 1e-6)),
        rope_theta=float(g.get("rope.freq_base", 10000.0)),
        rope_scaling=scaling,
        max_position_embeddings=int(g.get("context_length", 4096)),
        tie_word_embeddings="output.weight" not in g.tensors,
        qkv_bias="blk.0.attn_q.bias" in g.tensors,
        qk_norm="blk.0.attn_q_norm.weight" in g.tensors,
        eos_token_ids=sorted(int(i) for i in eos),
        model_type=arch,
    )


def unpermute_rows(w: np.ndarray, n_heads: int) -> np.ndarray:
    """Undo llama.cpp's reordering of Q/K rows for Llama-architecture files.

    Per head, HF pairs value i with value i + D/2 for RoPE; llama.cpp pairs
    neighbours (2i, 2i+1), so its converter interleaves the two halves of each
    head's rows. Works on float rows and on packed quantized rows alike.
    """
    rows = w.shape[0]
    return w.reshape(n_heads, rows // n_heads // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def tensor_rows(g: GGUFFile, cfg: ModelConfig, name: str) -> np.ndarray:
    """A tensor's raw bytes [rows, bytes per row], with Llama's Q/K reordering undone."""
    raw = g.tensors[name].raw()
    if cfg.model_type == "llama" and re.search(r"\.attn_[qk]\.weight$", name):
        heads = cfg.n_heads if ".attn_q." in name else cfg.n_kv_heads
        raw = unpermute_rows(raw, heads)
    return raw
