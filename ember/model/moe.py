"""Mixture of experts: a layer with many small MLPs, of which each token uses a few (BUILD_LOG Step 103).

    scores = x @ router.T                       one score per expert
    chosen = the top_k best                     per token
    out    = sum over chosen of p_e * expert_e(x)

p_e is the softmax of the scores, over the chosen experts only (`renormalise`) or over all. Each expert is the usual SwiGLU:
down(silu(gate(x)) * up(x)). In a batch the tokens are grouped by expert, so an expert's weights are read once per step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn.functional as F

from ..quant.linear import linear
from . import mxfp4
from .config import ModelConfig


@dataclass
class Expert:
    w_gate_up: torch.Tensor         # [2 * intermediate, d]: gate rows, then up rows (any weight type of ember.quant)
    w_down: torch.Tensor            # [d, intermediate]


@dataclass
class Moe:
    router: torch.Tensor            # [experts, d]
    experts: list[Expert]
    top_k: int
    renormalise: bool
    static = False                  # the sizes in a step depend on the experts chosen: no CUDA graph

    ARRAYS = ("router",)            # the experts hold the rest

    @property
    def nbytes(self) -> int:
        return self.router.nbytes + sum(e.w_gate_up.nbytes + e.w_down.nbytes for e in self.experts)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(weights, experts) of each token: [T, top_k] both."""
        scores = linear(x, self.router).float()
        if self.renormalise:                        # the softmax over the chosen ones is the same as dividing by their sum
            best, which = scores.topk(self.top_k, dim=-1)
            return best.softmax(-1).to(x.dtype), which
        best, which = scores.softmax(-1).topk(self.top_k, dim=-1)
        return best.to(x.dtype), which

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: [T, d], the tokens of all sequences."""
        p, which = self.route(x)
        order = which.flatten().argsort(stable=True)        # places in the [T, top_k] table, one expert after another
        token = order // self.top_k
        p = p.flatten()[order, None]
        counts = torch.bincount(which.flatten(), minlength=len(self.experts)).tolist()
        out, at = torch.zeros_like(x), 0
        for e, n in zip(self.experts, counts):
            if n:
                rows = token[at:at + n]
                gate, up = linear(x[rows], e.w_gate_up).chunk(2, dim=-1)
                out.index_add_(0, rows, linear(F.silu(gate) * up, e.w_down) * p[at:at + n])
                at += n
        return out


def take(weights: dict, p: str, cfg: ModelConfig, fused) -> Moe | None:
    """The experts of the layer whose names start with p, taken out of `weights`; None: an ordinary layer."""
    experts = mxfp4.take(weights, p, cfg)
    if experts is not None:                         # gpt-oss (Step 104)
        return experts
    router = weights.pop(p + "mlp.gate.weight", None)
    if router is None:
        return None
    experts = []
    for i in range(cfg.n_experts):
        e = f"{p}mlp.experts.{i}."
        experts.append(Expert(fused(e + "w_gate_up", [e + "gate_proj.weight", e + "up_proj.weight"]),
                              weights.pop(e + "down_proj.weight")))
    return Moe(router, experts, cfg.experts_per_token, cfg.renormalise_experts)


def rename_granite(cfg: ModelConfig, raw: dict, name: str, t: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    """A tensor of a Granite MoE file under the names and with the constants the engine expects.

    Granite computes x = embed * E, x += r * attention(x), x += r * mlp(x), logits = x @ embed.T / S and attention scores
    a * q.k instead of q.k / sqrt(head_dim). All of that can be multiplied into the weights."""
    E, r, S = raw.get("embedding_multiplier", 1.0), raw.get("residual_multiplier", 1.0), raw.get("logits_scaling", 1.0)
    a = raw.get("attention_multiplier", cfg.head_dim ** -0.5) * cfg.head_dim ** 0.5
    t = t.float()                                   # the products are rounded once, by the caller
    if name == "model.embed_tokens.weight":
        yield name, t * E
    elif name == "model.norm.weight":               # with tied embeddings the output layer has the factor E as well
        yield name, t / (S * E if cfg.tie_word_embeddings else S)
    elif name.endswith("self_attn.q_proj.weight"):
        yield name, t * a
    elif name.endswith("self_attn.o_proj.weight"):
        yield name, t * r
    elif ".block_sparse_moe." in name:
        p, part = name.split("block_sparse_moe.")
        if part == "router.layer.weight":
            yield p + "mlp.gate.weight", t
        else:                                       # all experts in one tensor [experts, out, in]
            new, f = {"input_linear.weight": ("w_gate_up", 1.0), "output_linear.weight": ("down_proj.weight", r)}[part]
            for i in range(t.shape[0]):
                yield f"{p}mlp.experts.{i}.{new}", t[i] * f
    else:
        yield name, t
