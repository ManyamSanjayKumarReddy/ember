"""Gated linear attention ("gated delta net"), the layer that Qwen3.5 to 3.8 use in three of four places (Step 123).

Ordinary attention keeps every token's key and value and compares each new query with all of them. This layer keeps one matrix S
per head, a table that answers "which value belongs to this key?". For each token, with its key k, value v and query q:

    S     = decay * S                       forget a little (decay between 0 and 1, chosen by the token)
    delta = beta * (v - k S)                what the table answers wrongly for k, times how much to correct (0 to 1)
    S     = S + k^T delta                   correct it
    out   = q S                             read

Before that, q, k and v pass a small convolution: each channel is mixed with its last three values.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..kv.state import RunState, StatePool
from ..quant.linear import fuse, linear
from .config import ModelConfig
from .layers import rms_norm

CHUNK = 64      # tokens of a prompt solved together


@dataclass
class DeltaWeights:
    w_in: object                # [channels + v_heads * v_dim, d]: q, k, v, then the output's gate z
    w_ab: torch.Tensor          # [2 * v_heads, d]: beta, decay; small and sensitive, never quantized
    wo: object                  # [d, v_heads * v_dim]
    conv: torch.Tensor          # [channels, kernel]
    rate: torch.Tensor          # [v_heads]: -exp(A_log), float32
    dt_bias: torch.Tensor       # [v_heads], float32
    norm: torch.Tensor          # [v_dim]

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in vars(self).values())

    def _project(self, x: torch.Tensor, cfg: ModelConfig, mm) -> tuple[torch.Tensor, ...]:
        qkv, z = mm(x, self.w_in).split([cfg.linear_channels, cfg.linear_v_heads * cfg.linear_v_dim], dim=-1)
        b, a = F.linear(x, self.w_ab).float().chunk(2, dim=-1)
        return qkv, z, b.sigmoid(), self.rate * F.softplus(a + self.dt_bias)            # the decay as a logarithm: <= 0

    def _out(self, out: torch.Tensor, z: torch.Tensor, x: torch.Tensor, cfg: ModelConfig, mm) -> torch.Tensor:
        N, VH, VD = out.shape
        out = rms_norm(out, self.norm.float(), cfg.rms_norm_eps) * F.silu(z.float()).view(N, VH, VD)
        return mm(out.reshape(N, VH * VD).to(x.dtype), self.wo)

    def __call__(self, x: torch.Tensor, cfg: ModelConfig, states: list[RunState], at: int, lens: list[int], mm=linear) -> torch.Tensor:
        """x: the new tokens of all sequences, stacked [N, d]. at: which of the states' layers this is."""
        qkv, z, beta, decay = self._project(x, cfg, mm)
        outs, off = [], 0
        for st, T in zip(states, lens):
            rows = slice(off, off + T)
            outs.append(self._one(qkv[rows], beta[rows], decay[rows], cfg, st, at))
            off += T
        out = outs[0] if len(outs) == 1 else torch.cat(outs)                # [N, VH, VD], float32
        return self._out(out, z, x, cfg, mm)

    def step(self, x: torch.Tensor, cfg: ModelConfig, pool: StatePool, at: int, slots: torch.Tensor, mm=linear) -> torch.Tensor:
        """One new token for each of x's rows, whose states lie in these slots of the pool. No reads back to the host and no shapes that
        depend on the text, so it can be recorded as a CUDA graph."""
        n, KH, VH, KD, VD = x.shape[0], cfg.linear_k_heads, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim
        qkv, z, beta, decay = self._project(x, cfg, mm)
        past = torch.cat([pool.conv[slots, at], qkv.unsqueeze(1)], dim=1)               # [n, kernel, channels]
        pool.conv[slots, at] = past[:, 1:]
        mixed = F.silu((past * self.conv.T).sum(1)).float()
        q, k, v = mixed.split([KH * KD, KH * KD, VH * VD], dim=-1)
        q, k = (_unit(t.view(n, KH, KD)).repeat_interleave(VH // KH, dim=1).view(n * VH, 1, KD) for t in (q, k))
        S = pool.S[slots, at].view(n * VH, KD, VD) * decay.exp().view(-1, 1, 1)
        wrong = beta.view(-1, 1, 1) * (v.reshape(n * VH, 1, VD) - k @ S)
        S = S + k.transpose(1, 2) * wrong
        pool.S[slots, at] = S.view(n, VH, KD, VD)
        return self._out((q * KD ** -0.5 @ S).view(n, VH, VD), z, x, cfg, mm)

    def _one(self, qkv: torch.Tensor, beta: torch.Tensor, decay: torch.Tensor, cfg: ModelConfig, st: RunState, at: int) -> torch.Tensor:
        T, KH, VH, KD, VD = qkv.shape[0], cfg.linear_k_heads, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim
        past = torch.cat([st.conv[at], qkv])
        st.conv[at] = past[-st.conv.shape[1]:]
        mixed = F.silu(sum(self.conv[:, i] * past[i:i + T] for i in range(self.conv.shape[1])))
        q, k, v = mixed.float().split([KH * KD, KH * KD, VH * VD], dim=-1)
        q, k = (_unit(t.view(T, KH, KD)).transpose(0, 1).repeat_interleave(VH // KH, dim=0) for t in (q, k))    # [VH, T, KD]
        v = v.view(T, VH, VD).transpose(0, 1)
        out, st.S[at] = delta_rule(q * KD ** -0.5, k, v, beta.T, decay.T, st.S[at])
        return out.transpose(0, 1)


def _unit(t: torch.Tensor) -> torch.Tensor:
    return t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6)


def delta_rule(q, k, v, beta, decay, S) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k: [heads, T, KD]; v: [heads, T, VD]; beta, decay (logarithm): [heads, T]; S: [heads, KD, VD]. Returns (out [heads, T, VD], new S).

    A prompt is not walked token by token. Within a chunk every correction depends on the ones before it in a linear way:
        delta_t + beta_t * sum over j < t of (decay from j to t) (k_t . k_j) delta_j  =  beta_t * (v_t - (decay up to t) k_t S)
    which is one triangular system per head."""
    if q.shape[1] > CHUNK and q.is_cuda:
        return _all_chunks(q, k, v, beta, decay, S)
    outs = []
    for i in range(0, q.shape[1], CHUNK):
        qc, kc, vc, bc = q[:, i:i + CHUNK], k[:, i:i + CHUNK], v[:, i:i + CHUNK], beta[:, i:i + CHUNK, None]
        total = decay[:, i:i + CHUNK].cumsum(-1)                                    # from the chunk's start to each token
        kept = total.exp().unsqueeze(-1)
        right = bc * (vc - kept * (kc @ S))
        if qc.shape[1] == 1:
            delta, inside = right, qc @ kc.transpose(1, 2)
        else:
            between = (total.unsqueeze(2) - total.unsqueeze(1)).tril().exp().tril()  # [heads, t, j]
            delta = torch.linalg.solve_triangular(bc * between * (kc @ kc.transpose(1, 2)), right, upper=False, unitriangular=True)
            inside = between * (qc @ kc.transpose(1, 2))
        outs.append(kept * (qc @ S) + inside @ delta)
        S = kept[:, -1:] * S + (kc * (total[:, -1:] - total).exp().unsqueeze(-1)).transpose(1, 2) @ delta
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1), S


def _all_chunks(q, k, v, beta, decay, S) -> tuple[torch.Tensor, torch.Tensor]:
    """The same with every chunk's system solved in one batch, for a GPU, where many small steps cost more than their arithmetic. A system is
    solved for two right sides, the values and the decayed keys: delta = A - B S, whatever S the chunk before leaves."""
    heads, T, KD = q.shape
    C = -(-T // CHUNK)
    more = C * CHUNK - T                            # rows of zeros at the end change nothing: their beta is 0, their decay 1
    q, k, v = (F.pad(t, (0, 0, 0, more)).view(heads, C, CHUNK, -1) for t in (q, k, v))
    beta, decay = (F.pad(t, (0, more)).view(heads, C, CHUNK) for t in (beta, decay))
    total = decay.cumsum(-1)
    kept, beta = total.exp().unsqueeze(-1), beta.unsqueeze(-1)
    between = (total.unsqueeze(3) - total.unsqueeze(2)).tril().exp().tril()
    right = torch.cat([beta * v, beta * kept * k], dim=-1)
    A, B = torch.linalg.solve_triangular(beta * between * (k @ k.transpose(2, 3)), right, upper=False, unitriangular=True).split([v.shape[-1], KD], dim=-1)
    inside = between * (q @ k.transpose(2, 3))
    del between, right
    q, last = q * kept, kept[:, :, -1:]
    k = (k * (total[..., -1:] - total).exp().unsqueeze(-1)).transpose(2, 3)
    out = torch.empty_like(v)
    for c in range(C):
        delta = A[:, c] - B[:, c] @ S
        out[:, c] = q[:, c] @ S + inside[:, c] @ delta
        S = last[:, c] * S + k[:, c] @ delta
    return out.view(heads, C * CHUNK, -1)[:, :T], S


def take(weights: dict, p: str) -> DeltaWeights:
    """This layer's weights, under the names `rename` gave them."""
    a = p + "linear_attn."
    return DeltaWeights(w_in=weights.pop(a + "w_in") if a + "w_in" in weights else
                        fuse([weights.pop(a + n + "_proj.weight") for n in ("qkv", "z")]),
                        w_ab=torch.cat([weights.pop(a + "beta.weight"), weights.pop(a + "decay.weight")]), wo=weights.pop(a + "out_proj.weight"),
                        conv=weights.pop(a + "conv1d.weight"), rate=weights.pop(a + "A_log"), dt_bias=weights.pop(a + "dt_bias"),
                        norm=weights.pop(a + "norm.weight"))


def rename(cfg: ModelConfig, name: str, t: torch.Tensor):
    """A tensor of a Qwen3.5 file as (name, tensor) pairs in Ember's form; none for the parts that read pictures or draft tokens."""
    if name.startswith(("model.visual.", "mtp.")):
        return
    name = name.replace("model.language_model.", "model.", 1)
    part = name.split(".", 3)[-1]
    if part in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight") \
            or name == "model.norm.weight":
        t = t.float() + 1                           # the file has the distance from 1
    elif part == "self_attn.q_proj.weight":         # per head: its query rows, then the rows of its output's gate
        q, g = t.view(cfg.n_heads, 2, cfg.head_dim, -1).unbind(1)
        yield name.replace("q_proj", "g_proj"), g.reshape(cfg.n_heads * cfg.head_dim, -1)
        t = q.reshape(cfg.n_heads * cfg.head_dim, -1)
    elif part in ("linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"):
        name = name.replace("in_proj_b", "beta").replace("in_proj_a", "decay")
    elif part.startswith("linear_attn.in_proj_"):
        name = name.replace("in_proj_", "").replace(".weight", "_proj.weight")
    elif part == "linear_attn.conv1d.weight":
        t = t.squeeze(1)
    elif part == "linear_attn.A_log":
        t = -t.float().exp()
    yield name, t
