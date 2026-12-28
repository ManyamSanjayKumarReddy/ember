"""Choosing the 4-bit weights (BUILD_LOG Step 62). The format and kernel are ember/gpu/q4.py's; this file only
decides q (0..15), the fp16 scale s and the fp16 minimum m of every group of G weights along a row.

- rtn:      s = (max - min) / 15, m = min, q rounded (Step 61)
- search:   per group, try narrower ranges, and alternate "round q" / "least-squares s, m for these q"; keep the
            lowest (optionally weighted) squared error
- gptq:     columns one at a time; each column's rounding error is pushed onto the columns not yet done, using
            H = sum of x^T x over calibration inputs (Frantar et al., 2022). Group s, m chosen at a group's first
            column from the corrected weights, by rtn or by the weighted search.

All work in float32 on the weights' device. Returns (q uint8 [N, K], s fp16 [N, K/G], m fp16 [N, K/G]).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _fp16_params(s: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s16 = s.half()
    s16 = torch.where((s16 == 0) | ~torch.isfinite(s16), torch.ones_like(s16), s16)
    return s16, m.half()


def _round(g: torch.Tensor, s16: torch.Tensor, m16: torch.Tensor) -> torch.Tensor:
    return torch.round((g - m16.float()[..., None]) / s16.float()[..., None]).clamp_(0, 15)


def params_rtn(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """g: [..., G] groups. Scale and minimum from the range."""
    lo, hi = g.amin(-1), g.amax(-1)
    return _fp16_params((hi - lo) / 15, lo)


def params_search(g: torch.Tensor, imp: torch.Tensor | None = None, shrinks=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75),
                  iters: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """g: [..., G]; imp: importance of each position, broadcastable to g (None: all 1). Minimises
    sum imp * (g - (q s + m))^2 over a few starting ranges, each refined by alternating rounding and a weighted
    least-squares fit of s and m."""
    imp = torch.ones_like(g) if imp is None else imp.expand_as(g)
    lo, hi = g.amin(-1), g.amax(-1)
    best_s, best_m = params_rtn(g)
    best_err = (imp * (g - (_round(g, best_s, best_m) * best_s.float()[..., None]
                            + best_m.float()[..., None])) ** 2).sum(-1)
    C, E = imp.sum(-1), (imp * g).sum(-1)
    for f in shrinks:
        rng = (hi - lo) * f
        s, m = rng / 15, lo + (hi - lo - rng) / 2
        for _ in range(iters):
            s16, m16 = _fp16_params(s, m)
            q = _round(g, s16, m16)
            A, B, D = (imp * q * q).sum(-1), (imp * q).sum(-1), (imp * q * g).sum(-1)
            det = A * C - B * B
            ok = det > 1e-12 * (A * C).clamp_min(1e-30)
            s_new = (C * D - B * E) / torch.where(ok, det, torch.ones_like(det))
            m_new = (A * E - B * D) / torch.where(ok, det, torch.ones_like(det))
            ok &= s_new > 0
            s, m = torch.where(ok, s_new, s), torch.where(ok, m_new, m)
        s16, m16 = _fp16_params(s, m)
        err = (imp * (g - (_round(g, s16, m16) * s16.float()[..., None] + m16.float()[..., None])) ** 2).sum(-1)
        better = err < best_err
        best_s, best_m = torch.where(better, s16, best_s), torch.where(better, m16, best_m)
        best_err = torch.where(better, err, best_err)
    return best_s, best_m


PART = 2**27        # weights quantized at once


@torch.inference_mode()
def quantize(w: torch.Tensor, group: int, method: str = "rtn", imp: torch.Tensor | None = None,
             H: torch.Tensor | None = None, damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w [N, K] -> (q uint8 [N, K], s fp16 [N, K/G], m fp16 [N, K/G]).
    method: rtn | search | search_w (imp: [K] mean x^2) | gptq | gptq_search (H: [K, K] mean x^T x).
    damp: GPTQ adds damp x mean(diag H) to H's diagonal (more: trusts the calibration inputs' correlations less)."""
    N, K = w.shape
    if method.startswith("gptq"):
        if H is None:
            raise ValueError("gptq needs H")
        return _gptq(w.float(), H, group, search=method == "gptq_search", damp=damp)
    rows = max(1, PART // K)
    if N > rows:            # rows don't depend on each other: a large output layer in parts, the search needs many times its size (Step 124)
        parts = [quantize(w[i:i + rows], group, method, imp) for i in range(0, N, rows)]
        return tuple(torch.cat(p) for p in zip(*parts))
    g = w.float().reshape(N, K // group, group)
    if method == "rtn":
        s, m = params_rtn(g)
    elif method == "search":
        s, m = params_search(g)
    elif method == "search_w":
        if imp is None:
            raise ValueError("search_w needs imp")
        s, m = params_search(g, imp.float().reshape(1, K // group, group))
    else:
        raise ValueError(f"unknown method {method!r}")
    return _round(g, s, m).to(torch.uint8).reshape(N, K), s, m


@torch.inference_mode()
def _gptq(W: torch.Tensor, H: torch.Tensor, group: int, search: bool, block: int = 128,
          damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, K = W.shape
    W = W.clone()
    H = H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    imp_all = torch.diag(H).clone()
    H += damp * torch.mean(torch.diag(H)) * torch.eye(K, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros(N, K, dtype=torch.uint8, device=W.device)
    S = torch.zeros(N, K // group, dtype=torch.float16, device=W.device)
    M = torch.zeros_like(S)
    if block % group:
        raise ValueError("the block must be a multiple of the group")
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                g = W1[:, i:i + group].unsqueeze(1)                               # [N, 1, G]
                if search:
                    s16, m16 = params_search(g, imp_all[col:col + group].reshape(1, 1, group))
                else:
                    s16, m16 = params_rtn(g)
                S[:, col // group], M[:, col // group] = s16[:, 0], m16[:, 0]
                sf, mf = s16[:, 0].float(), m16[:, 0].float()
            w = W1[:, i]
            q = torch.round((w - mf) / sf).clamp_(0, 15)
            Q[:, col] = q.to(torch.uint8)
            err = (w - (q * sf + mf)) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, S, M


class HessianRecorder:
    """Stands in for a weight matrix during calibration: does the matmul and adds up its inputs' x^T x (full=True,
    for GPTQ) or only their squares, the diagonal (full=False: all search_w needs, K numbers instead of K^2)."""

    takes_bias = True

    def __init__(self, w: torch.Tensor, full: bool = True, output: bool = True):
        """output=False: return an empty [..., 0] result instead of doing the matmul (lm_head during calibration:
        all positions' logits are never needed, only lm_head's inputs)."""
        self.w, self.full, self.output = w, full, output
        K = w.shape[1]
        self.H = torch.zeros((K, K) if full else (K,), dtype=torch.float32, device=w.device)
        self.n = 0

    def __call__(self, x: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        xf = x.reshape(-1, x.shape[-1]).float()
        if self.full:
            self.H.addmm_(xf.t(), xf)
        else:
            self.H.add_((xf * xf).sum(0))
        self.n += xf.shape[0]
        if not self.output:
            return x.new_zeros(*x.shape[:-1], 0)
        return F.linear(x, self.w, b)

    def mean(self) -> torch.Tensor:
        """In place: the full H of all Qwen2.5-1.5B's matrices is ~10 GB, a copy would not fit next to the model.
        Without full: the diagonal as a [K, K] diagonal-only matrix is not built; returns the [K] vector."""
        return self.H.div_(max(self.n, 1))


@torch.inference_mode()
def calibrate(model, ids: list[int], window: int = 512, full: bool = True, lm_head: bool = False) -> dict:
    """Mean x^T x (full) or mean x^2 per input (not full) of every layer matrix's inputs, over `ids` in windows.
    Returns {(layer, name): H [K, K] or [K]}; with lm_head also {"lm_head": [K]} (Step 65: its inputs at every
    position, so the forward pass runs lm_head on all positions, without computing the logits)."""
    recs = {}
    for i, L in enumerate(model.layers):
        for n, owner, attr in L.matrices():
            recs[i, n] = HessianRecorder(getattr(owner, attr), full)
            setattr(owner, attr, recs[i, n])
    head = model.lm_head
    if lm_head:
        recs["lm_head"] = model.lm_head = HessianRecorder(head, full=False, output=False)
    try:
        for s in range(0, len(ids), window):
            chunk = torch.tensor(ids[s:s + window])
            if len(chunk) > 1:
                model.forward(chunk, model.new_cache(len(chunk)), 0, all_logits=lm_head)
    finally:
        for i, L in enumerate(model.layers):
            for n, owner, attr in L.matrices():
                setattr(owner, attr, recs[i, n].w)
        model.lm_head = head
    return {k: r.mean() for k, r in recs.items()}


def calibration_ids(tokenizer, n: int = 16384) -> list[int]:
    """Step 62's calibration text, never the eval text: docs/concepts.md, since Step 113 a frozen copy in the package."""
    from pathlib import Path
    text = Path(__file__).with_name("calibration.txt").read_text()
    return tokenizer.encode(text, add_special_tokens=False)[:n]


@torch.inference_mode()
def quantize_by_layer(model_dir, device: str, dtype: torch.dtype, ids: list[int], group: int = 32, window: int = 512):
    """Step 113, for a model too large for the device in 16 bits: search_w as `Transformer.to_4bit` does it, but with one
    layer on the device at a time. The calibration text's hidden states wait there between the layers.
    Yields (name, Q4Weight) in q4file's names, lm_head last."""
    import json
    from dataclasses import replace
    from pathlib import Path

    from safetensors import safe_open

    from ..model.config import ModelConfig
    from ..gpu.q4 import Q4Weight
    from ..model import delta
    from ..model.transformer import Transformer
    folder = Path(model_dir)
    cfg = ModelConfig.from_dir(folder)
    if cfg.n_experts:
        raise ValueError("4-bit weights for mixture-of-experts models are not there yet")
    index = folder / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    opened = {f: safe_open(folder / f, framework="pt") for f in files}
    where = {name: f for f, o in opened.items() for name in o.keys()}
    front = "model.language_model." if cfg.hybrid and any(n.startswith("model.language_model.") for n in where) else "model."

    def get(name: str) -> dict[str, torch.Tensor]:
        """A tensor of the files, in Ember's form."""
        t = opened[where[name]].get_tensor(name)
        parts = delta.rename(cfg, name, t) if cfg.hybrid else [(name, t)]
        return {n: t.to(device=device, dtype=torch.float32 if n.endswith((".A_log", ".dt_bias")) else dtype).contiguous() for n, t in parts}

    parts = [torch.tensor(ids[s:s + window]) for s in range(0, len(ids), window)]
    parts = [p for p in parts if len(p) > 1]
    embed = opened[where[front + "embed_tokens.weight"]].get_tensor(front + "embed_tokens.weight")
    states = [embed[p].to(device=device, dtype=dtype) for p in parts]
    norm = get(front + "norm.weight")["model.norm.weight"]
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        one = replace(cfg, n_layers=1, windows=[], linear_layers=cfg.linear_layers[i:i + 1])
        w = {"model.layers.0." + new[len("model." + p):]: t for name in where if name.startswith(front + p) and "rotary_emb" not in name
             for new, t in get(name).items()}
        w |= {"model.embed_tokens.weight": norm[None, :], "model.norm.weight": norm}         # not used here
        layer = Transformer(one, w, window, dtype)
        layer.kv_cache_mb = 64
        L = layer.layers[0]
        recs = {}
        for n, owner, attr in L.matrices():
            recs[n] = HessianRecorder(getattr(owner, attr), full=False)
            setattr(owner, attr, recs[n])
        for k, x in enumerate(states):
            cache = layer.new_cache(len(x))
            cache.prepare_write(0, len(x))
            states[k] = layer._plain_layers(x, [(parts[k], cache, 0)], [len(x)], layer.rope_cos[:len(x)], layer.rope_sin[:len(x)])
            cache.free()
        for n, r in recs.items():
            yield f"layers.{i}.{n}", Q4Weight(r.w, group, "search_w", r.mean())
        del layer, L, recs, r, w, owner
    head = HessianRecorder(torch.empty(0, cfg.hidden_size, device=device), full=False, output=False)
    from ..model.layers import rms_norm
    for x in states:
        head(rms_norm(x, norm, cfg.rms_norm_eps))
    name = "lm_head.weight" if "lm_head.weight" in where else front + "embed_tokens.weight"
    yield "lm_head", Q4Weight(next(iter(get(name).values())), group, "search_w", head.mean())
