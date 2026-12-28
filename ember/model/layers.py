"""The small parts of a transformer: RMSNorm and rotary positions (RoPE)."""

from __future__ import annotations

import math

import torch

from .config import ModelConfig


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
    D = int(cfg.head_dim * cfg.rope_part)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    inv_freq = _apply_rope_scaling(inv_freq, cfg.rope_scaling, cfg.rope_theta)
    positions = torch.arange(max_seq, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)            # [max_seq, D/2]
    # YaRN also makes q and k a little longer, so that attention stays sharp over a long text
    long = 0.1 * math.log(cfg.rope_scaling["factor"]) + 1.0 if _rope_kind(cfg.rope_scaling) == "yarn" else 1.0
    return (angles.cos() * long).float(), (angles.sin() * long).float()


def _rope_kind(scaling: dict | None) -> str | None:
    return scaling.get("rope_type", scaling.get("type")) if scaling else None


def _apply_rope_scaling(inv_freq: torch.Tensor, scaling: dict | None, theta: float = 10000.0) -> torch.Tensor:
    """Llama-3.x and gpt-oss (YaRN) stretch the slow frequencies so they can handle longer contexts."""
    if not scaling:
        return inv_freq
    kind = _rope_kind(scaling)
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
    if kind == "yarn":
        # Pair i turns old_ctx / (2 pi theta^(2i/D)) times within the old context. Pairs that turn more than beta_fast times
        # keep their speed, those below beta_slow are slowed down by `factor`, linearly mixed between.
        n, old_ctx = len(inv_freq), scaling["original_max_position_embeddings"]

        def pair(turns: float) -> float:
            return n * math.log(old_ctx / (turns * 2 * math.pi)) / math.log(theta)

        low, high = pair(scaling.get("beta_fast") or 32), pair(scaling.get("beta_slow") or 1)
        if scaling.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, 2 * n - 1)
        slow = ((torch.arange(n, dtype=torch.float64) - low) / max(high - low, 1e-3)).clamp(0, 1)
        return inv_freq / scaling["factor"] * slow + inv_freq * (1 - slow)
    if kind in (None, "default"):
        return inv_freq
    raise ValueError(f"rope_scaling type {kind!r} not supported yet")


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, heads, D]; cos/sin: [T, D/2] for the positions of these T tokens."""
    turned = 2 * cos.shape[-1]
    if turned < x.shape[-1]:                             # Qwen3.5 rotates the first quarter of each head
        return torch.cat([apply_rope(x[..., :turned], cos, sin), x[..., turned:]], dim=-1)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos[:, None, :], sin[:, None, :]          # broadcast over heads
    # 2D rotation of each (x1, x2) pair:
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
