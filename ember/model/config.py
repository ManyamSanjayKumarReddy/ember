"""Step 1 of running a model: read its *shape*.

A model directory from Hugging Face has a `config.json` that describes the
architecture: how wide the vectors are, how many layers, how many attention
heads, etc. The weights file only contains numbers; this config tells us how
to interpret them.

We support the "Llama family" of decoder-only transformers. Llama, Mistral,
Qwen2/2.5, Qwen3 and SmolLM all share the same skeleton and differ only in
small switches (bias on QKV, norm on Q/K, RoPE scaling), which are captured
as fields below.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_ARCHITECTURES = {
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",       # Step 103: mixture of experts (ember/model/moe.py)
    "GraniteMoeForCausalLM",
    "GptOssForCausalLM",         # Step 104: gpt-oss-20b (ember/model/mxfp4.py)
}


@dataclass
class ModelConfig:
    vocab_size: int          # number of distinct tokens
    hidden_size: int         # width of the residual stream ("d_model")
    intermediate_size: int   # width of the MLP's hidden layer
    n_layers: int            # number of transformer blocks
    n_heads: int             # query heads
    n_kv_heads: int          # key/value heads (< n_heads means Grouped-Query Attention)
    head_dim: int            # width of a single head
    rms_norm_eps: float
    rope_theta: float        # base frequency for rotary position embeddings
    rope_scaling: dict | None
    max_position_embeddings: int
    tie_word_embeddings: bool  # True => output layer reuses the embedding matrix
    qkv_bias: bool             # Qwen2 adds a bias to the q/k/v projections
    qk_norm: bool              # Qwen3 normalises q and k per head
    eos_token_ids: list[int] = field(default_factory=list)
    model_type: str = "llama"
    # Mixture of experts (Step 103); 0 experts: every layer has one MLP
    n_experts: int = 0
    experts_per_token: int = 0
    renormalise_experts: bool = True    # weights of the chosen experts add up to 1
    # gpt-oss (Step 104)
    windows: list[int] = field(default_factory=list)    # per layer: how many positions a token sees (0: all); empty: all 0
    swiglu_limit: float = 0.0           # the MLP's gate and up are clamped to this

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelConfig":
        model_dir = Path(model_dir)
        raw = json.loads((model_dir / "config.json").read_text())

        arch = (raw.get("architectures") or ["?"])[0]
        if arch not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Architecture {arch!r} is not supported yet. "
                f"Supported: {sorted(SUPPORTED_ARCHITECTURES)}"
            )

        n_heads = raw["num_attention_heads"]
        model_type = raw.get("model_type", "llama")

        # transformers 5 writes theta and the scaling together, under another name (Step 119c)
        rope = dict(raw.get("rope_parameters") or raw.get("rope_scaling") or {})
        theta = rope.pop("rope_theta", None) or raw.get("rope_theta", 10000.0)
        if rope.get("rope_type", rope.get("type", "default")) == "default":
            rope = {}
        # Mistral 7B v0.1 lets a token see only the last 4,096: the same as everything, up to there
        longest = raw.get("max_position_embeddings", 4096)
        if model_type == "mistral" and raw.get("sliding_window"):
            longest = min(longest, raw["sliding_window"])

        # The model can stop on more than one token, and different files list
        # different ones. Collect all of them.
        eos: set[int] = set()
        for source in (raw, _read_json(model_dir / "generation_config.json")):
            ids = source.get("eos_token_id")
            if isinstance(ids, int):
                eos.add(ids)
            elif isinstance(ids, list):
                eos.update(ids)

        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            n_layers=raw["num_hidden_layers"],
            n_heads=n_heads,
            n_kv_heads=raw.get("num_key_value_heads", n_heads),
            head_dim=raw.get("head_dim") or raw["hidden_size"] // n_heads,
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=theta,
            rope_scaling=rope or None,
            max_position_embeddings=longest,
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            qkv_bias=raw.get("attention_bias", model_type == "qwen2"),
            qk_norm=model_type in ("qwen3", "qwen3_moe"),
            eos_token_ids=sorted(eos),
            model_type=model_type,
            n_experts=raw.get("num_experts", raw.get("num_local_experts", 0)) or 0,
            experts_per_token=raw.get("num_experts_per_tok") or 0,
            renormalise_experts=raw.get("norm_topk_prob", True),
            windows=[raw["sliding_window"] if kind == "sliding_attention" else 0 for kind in raw["layer_types"]]
            if model_type == "gpt_oss" else [],
            swiglu_limit=raw.get("swiglu_limit", 7.0) if model_type == "gpt_oss" else 0.0,
        )

    def param_count(self) -> int:
        """Rough parameter count, handy for memory estimates."""
        d, f, L = self.hidden_size, self.intermediate_size, self.n_layers
        q = d * self.n_heads * self.head_dim
        kv = 2 * d * self.n_kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * d
        per_layer = q + kv + o + 3 * d * f
        embed = self.vocab_size * d
        head = 0 if self.tie_word_embeddings else embed
        return L * per_layer + embed + head


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}
