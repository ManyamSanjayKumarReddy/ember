"""EAGLE-3: guesses from the target model's own hidden states (BUILD_LOG Step 109).

The tap runs inside the target's step: for every row it squeezes the hidden states before three of the layers into one
vector and stores it in the row's KV block (BlockPool.h). The head, one transformer layer, turns the vector of position i
and the token at i + 1 into scores for the token at i + 2. In the head's KV cache that pair is position i.

P-EAGLE (Step 109b): a head of several layers, trained to fill in unknown pairs too. After the last true pair come k - 1 times
the same placeholder (a token and a vector learned for it); the k scores of that one step are the k guesses.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from ..engine.batch_sampler import _dev, sample
from ..engine.sampler import SamplingParams
from ..kv.blocks import BLOCK_SIZE
from ..model.config import ModelConfig
from ..model.graphs import GRAPH_SIZES, MAX_LOGIT_ROWS
from ..model.layers import rms_norm
from ..model.transformer import Transformer, _pad_rows
from ..quant.linear import linear
from .drafters import ModelDrafter, _DraftState

HEAD_ROWS = 2048        # rows in one step of the head


def is_head(path: str | Path) -> bool:
    f = Path(path) / "config.json"
    return f.exists() and json.loads(f.read_text()).keys() & {"speculators_model_type", "ptd_token_id"} != set()


class Tap:
    """Part of the target's step: the states before `layers`, side by side, normalised and squeezed, into the KV blocks."""

    def __init__(self, layers: tuple[int, ...], norm: torch.Tensor | None, fc: torch.Tensor, eps: float):
        self.layers, self.norm, self.fc, self.eps = tuple(sorted(layers)), norm, fc, eps
        self.width = fc.shape[0]

    def squeeze(self, parts: list[torch.Tensor]) -> torch.Tensor:
        x = torch.cat(parts, dim=-1)
        return linear(x if self.norm is None else rms_norm(x, self.norm, self.eps), self.fc)

    def write(self, parts: list[torch.Tensor], pool, block: torch.Tensor, slot: torch.Tensor) -> None:
        pool.h[block, slot] = self.squeeze(parts)


class EagleHead(Transformer):
    """The first layer reads token and state, the others (P-EAGLE) are ordinary ones. Before a step the caller puts each row's state into h_in; after it, h_out holds the head's own state for
    each sequence's last row (the input for the guess after this one). Scores are for the head's words, `ids` their tokens."""

    extra_weights = ("hidden_norm",)

    def __init__(self, cfg: ModelConfig, weights: dict, max_seq: int, dtype: torch.dtype, ids: torch.Tensor,
                 norm_before_residual: bool):
        self.hidden_norm = weights.pop("hidden_norm")
        super().__init__(cfg, weights, max_seq, dtype)
        self.ids, self.norm_before_residual = ids, norm_before_residual
        self.blank: tuple[int, torch.Tensor] | None = None     # P-EAGLE: the placeholder's token and (squeezed) state
        # fixed memory: graphs read and write it
        self.h_in = torch.zeros(HEAD_ROWS, cfg.hidden_size, dtype=dtype, device=self.device)
        self.h_out = torch.zeros(MAX_LOGIT_ROWS, cfg.hidden_size, dtype=dtype, device=self.device)

    borrowed = False            # the word table is the target's

    def weight_bytes(self) -> int:
        return super().weight_bytes() + self.hidden_norm.nbytes - (self.embed.nbytes if self.borrowed else 0)

    def _inputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(what attention reads, the residual)"""
        eps, h = self.cfg.rms_norm_eps, self.h_in[:x.shape[0]]
        hn = rms_norm(h, self.hidden_norm, eps)
        return torch.cat([rms_norm(x, self.layers[0].attn_norm, eps), hn], dim=-1), hn if self.norm_before_residual else h

    def _rows_forward(self, x, cos, sin, meta, out_rows):
        n, eps = x.shape[0], self.cfg.rms_norm_eps
        inp, res = self._inputs(x)
        if self._use_fused():
            from ..gpu.fused import add_rms_norm, rope_kv_write, silu_mul
            pool, H, KVH, mm = self.kv_pool(), self.cfg.n_heads, self.cfg.n_kv_heads, self._pick_mm(n)
            x, y = res, inp
            for i, L in enumerate(self.layers):
                q = rope_kv_write(mm(y, L.wqkv, L.bqkv), cos, sin, pool.k, pool.v, i, meta.write_block, meta.write_slot, H, KVH)
                x, y = add_rms_norm(x, mm(self._kernel_attention(q, i, meta).reshape(n, -1), L.wo, L.bo), L.mlp_norm, eps)
                nxt = self.layers[i + 1].attn_norm if i + 1 < len(self.layers) else self.final_norm
                x, y = add_rms_norm(x, mm(silu_mul(mm(y, L.w_gate_up)), L.w_down), nxt, eps)
        else:
            x = self._each_layer(inp, res, None, [1] * n, cos, sin, meta)
            y = rms_norm(x, self.final_norm, eps)
        want = n if out_rows is None else out_rows.numel()
        if out_rows is not None:
            out_rows = _pad_rows(out_rows)
            x, y = x[out_rows], y[out_rows]
        self.h_out[:want].copy_(x[:want])
        y = self._pick_mm(y.shape[0])(y, self.lm_head) if self._use_fused() else linear(y, self.lm_head)
        return y[:want]

    def _each_layer(self, inp, x, seqs, lens, cos, sin, meta=None):
        eps = self.cfg.rms_norm_eps
        for i, L in enumerate(self.layers):
            x = x + self._attention(inp if i == 0 else rms_norm(x, L.attn_norm, eps), L, i, seqs, lens, cos, sin, meta)
            x = x + self._mlp(rms_norm(x, L.mlp_norm, eps), L)
        return x

    def _plain_layers(self, x, seqs, lens, cos, sin):
        x = self._each_layer(*self._inputs(x), seqs, lens, cos, sin)
        self.h_out[:len(lens)].copy_(x[torch.tensor(lens, device=x.device).cumsum(0) - 1])
        return x


def _to_4bit(parts: list[torch.Tensor], dev: torch.device, dtype: torch.dtype):
    """Matrices with the same input, one below the other, as one 4-bit matrix on `dev`; some rows at a time, since the search needs
    several times their size. (No calibration text: each group of 32 gets the scale with the smallest error.)"""
    from ..gpu.q4 import Q4Weight
    from ..quant.q4file import one_layout
    done = [Q4Weight(p.to(dev, dtype), 32, "search") for w in parts for p in w.split(16384)]
    w = Q4Weight.from_packed(*(torch.cat([getattr(d, n) for d in done]) for n in ("q", "scale", "min")), 32, "search", dtype)
    return w.to_single() if one_layout(w) else w


def load(path: str | Path, target: Transformer, bits4: str | None = None) -> EagleHead:
    """The head for `target`, which gets its tap: before the target's first step. bits4: which matrices go to 4 bits, "all",
    "lm_head" or "none"; default on a GPU all for P-EAGLE, else lm_head."""
    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    t, d = raw.get("transformer_layer_config", raw), target.cfg.hidden_size
    if t["hidden_size"] != d or t["vocab_size"] != target.cfg.vocab_size:
        raise ValueError(f"{path.name} was not made for {target.cfg.model_type} with width {d}")
    if getattr(target, "_kv_pool", None) is not None:
        raise RuntimeError("the head must be loaded before the target's KV pool is made")
    dev, dtype, w = target.device, target.dtype, {}
    with safe_open(path / "model.safetensors", framework="pt") as f:
        for name in f.keys():
            x = f.get_tensor(name)
            if name == "embed_tokens.weight":       # usually a copy of the target's: don't hold it twice
                e = target.embed
                if e.shape == x.shape and torch.equal(x[::97].to(dtype), e[::97].to("cpu", dtype)) \
                        and torch.equal(x.to(dtype), e.to("cpu", dtype)):
                    x = e
            w[name.replace("midlayer.", "layers.0.")] = x
    ids = torch.arange(raw["draft_vocab_size"], device=dev)
    if "d2t" in w:
        ids = ids + w.pop("d2t").to(dev)
    w.pop("t2d", None)
    unknown = w.pop("mask_hidden", None)
    n = target.cfg.n_layers
    layers = raw.get("eagle_aux_hidden_state_layer_ids") or (2, n // 2, n - 3)
    eps = t.get("rms_norm_eps", 1e-6)
    norm = w.pop("input_norm.weight").to(dev, dtype) if raw.get("norm_before_fc") else None
    target.tap = Tap(tuple(layers), norm, w.pop("fc.weight").to(dev, dtype), eps)
    target.rust_layers = False                      # the Rust stack runs all layers in one call, without the tap
    rope = t.get("rope_parameters") or {}
    cfg = ModelConfig(
        vocab_size=len(ids), hidden_size=d, intermediate_size=t["intermediate_size"], n_layers=t["num_hidden_layers"], n_heads=t["num_attention_heads"],
        n_kv_heads=t["num_key_value_heads"], head_dim=t.get("head_dim") or d // t["num_attention_heads"], rms_norm_eps=eps,
        rope_theta=t.get("rope_theta") or rope.get("rope_theta", 10000.0), rope_scaling=t.get("rope_scaling"),
        max_position_embeddings=target.max_seq, tie_word_embeddings=False, qkv_bias=False, qk_norm=False)
    names = {"embed_tokens.weight": "model.embed_tokens.weight", "norm.weight": "model.norm.weight",
             "lm_head.weight": "lm_head.weight", "layers.0.hidden_norm.weight": "hidden_norm"}
    w.setdefault("embed_tokens.weight", target.embed)
    w = {names.get(k, "model." + k): v for k, v in w.items()}
    bits4 = bits4 or os.environ.get("EMBER_HEAD_4BIT") or ("none" if dev.type != "cuda" else "all" if unknown is not None else "lm_head")
    if bits4 != "none":
        w["lm_head.weight"] = _to_4bit([w["lm_head.weight"]], dev, dtype)
    if bits4 == "all":
        for i in range(cfg.n_layers):
            a, m = f"model.layers.{i}.self_attn.", f"model.layers.{i}.mlp."
            for name, parts in {f"model.layers.{i}.wqkv": [a + f"{x}_proj.weight" for x in "qkv"], a + "o_proj.weight": [a + "o_proj.weight"],
                                f"model.layers.{i}.w_gate_up": [m + "gate_proj.weight", m + "up_proj.weight"],
                                m + "down_proj.weight": [m + "down_proj.weight"]}.items():
                w[name] = _to_4bit([w.pop(x) for x in parts], dev, dtype)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    w = {k: v.to(dev, dtype).contiguous() if isinstance(v, torch.Tensor) else v for k, v in w.items()}
    head = EagleHead(cfg, w, target.max_seq, dtype, ids, raw.get("norm_before_residual", False))
    head.borrowed = head.embed is target.embed
    if unknown is not None and "ptd_token_id" in raw:
        head.blank = raw["ptd_token_id"], target.tap.squeeze([unknown.to(dev, dtype).view(1, -1)])
    head.attention_kernel, head.cuda_graphs, head.fused_ops = target.attention_kernel, target.cuda_graphs, target.fused_ops
    return head


class EagleDrafter(ModelDrafter):
    """seq.draft: the head's KV cache, holding `computed` positions made from the target's states."""

    def __init__(self, head: EagleHead, target: Transformer, seen):
        self.model, self.target, self.seen = head, target, seen
        self.caught_up = True
        self.at_once = head.blank is not None

    def _open(self, seq) -> bool:
        pool = self.model.kv_pool()
        need = len(seq.prompt) + seq.max_new
        if pool.n_free < pool.blocks_for(need) + sum(
                s.draft.cache.blocks_needed(len(s.prompt) + s.max_new) for s in self.open if s is not seq):
            return False
        seq.draft = _DraftState(self.model.new_cache(need), 0)
        return True

    def _states(self, parts: list[tuple[object, int, int]]) -> None:
        """h_in = the target's states of positions a..b-1 of each sequence, out of its KV blocks."""
        at = [s.cache.blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for s, a, b in parts for p in range(a, b)]
        h = self.target.kv_pool().h
        self.model.h_in[:len(at)].copy_(h.view(-1, h.shape[-1])[_dev(at, h.device)])

    def _read(self, parts: list[tuple[object, int, int]]) -> torch.Tensor:
        self._states(parts)
        logits = self.model.forward_batch([(s.history[a + 1:b + 1], s.draft.cache, a) for s, a, b in parts], on_device=True)
        for s, _, b in parts:
            s.draft.computed = b
        return logits

    @torch.inference_mode()
    def propose(self, seqs: list, ks: list[int]) -> list[list[int]]:
        head = self.model
        self.open = [s for s in seqs if s.draft is not None]
        act = []
        for i, (s, k) in enumerate(zip(seqs, ks)):
            if k > 0 and len(s.history) > 1 and (s.draft is not None or self._open(s)):
                if s not in self.open:
                    self.open.append(s)
                act.append(i)
        out: list[list[int]] = [[] for _ in seqs]
        if not act:
            return out
        # The target has read all but the last token; that one is the partner of the last state.
        end = {i: len(seqs[i].history) - 1 for i in act}
        self.caught_up = all(end[i] - seqs[i].draft.computed <= 8 for i in act)
        behind = [i for i in act if end[i] - seqs[i].draft.computed > 8]
        while behind:
            room, parts = HEAD_ROWS, []
            for i in behind:
                a = seqs[i].draft.computed
                b = min(a + room, end[i] - 1)
                if b > a:
                    parts.append((seqs[i], a, b))
                    room -= b - a
            self._read(parts)
            behind = [i for i in behind if seqs[i].draft.computed < end[i] - 1]
        last = [(seqs[i], seqs[i].draft.computed, end[i]) for i in act]
        if self.at_once:
            for i, g in zip(act, self._fill_in(last, [ks[i] for i in act])):
                out[i] = g
            return out
        logits = self._read(last)

        pens = [seqs[i].params.repetition_penalty for i in act]
        mask = None
        if any(p != 1.0 for p in pens):
            mask = self.seen.mask[_dev([seqs[i].slot for i in act], logits.device)][:, head.ids]    # a copy, in the head's words
        greedy = [SamplingParams(temperature=0, repetition_penalty=p) for p in pens]
        steps, everyone = [], act
        for depth in range(1, max(ks) + 1):
            words = sample(logits, greedy, mask, to_host=False)
            toks = head.ids[words]
            steps.append((act, toks))
            on = [j for j, i in enumerate(act) if ks[i] > depth]
            if not on:
                break
            if mask is not None:
                mask.index_put_((torch.arange(len(act), device=mask.device), words), self.seen.true)
            state = head.h_out[:len(act)]
            if len(on) < len(act):
                pick = _dev(on, toks.device)
                act, greedy, toks, state = [act[j] for j in on], [greedy[j] for j in on], toks[pick], state[pick]
                mask = mask[pick] if mask is not None else None
            head.h_in[:len(act)].copy_(state)
            logits = head.forward_batch([([0], seqs[i].draft.cache, end[i] + depth - 1) for i in act], on_device=True, tokens_dev=toks)
        for i in everyone:              # what came from the head's own states is read again, from the target's
            seqs[i].draft.cache.length = seqs[i].draft.computed
        flat = torch.cat([t for _, t in steps]).tolist()
        at = 0
        for who, _ in steps:
            for i in who:
                out[i].append(flat[at])
                at += 1
        return out

    def _fill_in(self, parts: list[tuple[object, int, int]], ks: list[int]) -> list[list[int]]:
        """P-EAGLE: the true pairs, then k - 1 placeholders per sequence, in one step; its last k rows are the guesses."""
        head, kv = self.model, self.target.kv_pool()
        token, state = head.blank
        at, blank, rows, batch, r = [], [], [], [], 0
        for (s, a, b), k in zip(parts, ks):
            at += [s.cache.blocks[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in range(a, b)] + [0] * (k - 1)
            blank += [False] * (b - a) + [True] * (k - 1)
            batch.append((s.history[a + 1:b + 1] + [token] * (k - 1), s.draft.cache, a))
            r += b - a + k - 1
            rows += range(r - k, r)
        h = kv.h.view(-1, kv.h.shape[-1])[_dev(at, kv.h.device)]
        head.h_in[:r] = torch.where(_dev(blank, h.device)[:, None], state, h)
        logits = head.forward_batch(batch, on_device=True, out_rows=rows)
        for s, _, b in parts:
            s.draft.computed = s.draft.cache.length = b
        pens = [s.params.repetition_penalty for (s, _, _), k in zip(parts, ks) for _ in range(k)]
        mask = None
        if any(p != 1.0 for p in pens):             # (a guess does not know the ones before it, so they are not counted)
            mask = self.seen.mask[_dev([s.slot for (s, _, _), k in zip(parts, ks) for _ in range(k)], logits.device)][:, head.ids]
        words = sample(logits, [SamplingParams(temperature=0, repetition_penalty=p) for p in pens], mask, to_host=False)
        flat, out = head.ids[words].tolist(), []
        for k in ks:
            out.append(flat[:k])
            flat = flat[k:]
        return out

    def keep(self, seq, n: int) -> None:
        d = seq.draft
        if d is not None and d.computed > n:
            d.computed = d.cache.length = n

    def retire(self, seq) -> None:
        if seq.draft is not None:
            seq.draft.cache.free()
            seq.draft = None

    def trim(self) -> None:
        pass

    def forget(self) -> None:
        pass                        # nothing outlives its sequence

    def warmup(self) -> None:
        m = self.model
        if m.device.type != "cuda":
            return
        for shape in [[n] for n in GRAPH_SIZES] + [[125] * 6, [1001], [HEAD_ROWS]]:
            if max(shape) < m.max_seq:
                m.forward_batch([(list(range(10, 10 + n)), m.new_cache(), 0) for n in shape], on_device=True)
