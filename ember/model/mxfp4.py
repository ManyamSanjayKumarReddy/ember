"""gpt-oss's experts: MXFP4 weights, kept as they are in the file (BUILD_LOG Step 104).

A weight is a 4-bit float: sign, 2 bits exponent, 1 bit fraction, so 0, 0.5, 1, 1.5, 2, 3, 4, 6 or a negative of these.
32 neighbours of a row share one byte e and are multiplied by 2^(e - 127). The experts of a layer lie in one array each
for gate/up and for down: q uint8 [experts, N, K / 2] (the first weight of a pair in the low half), e uint8
[experts, N, K / 32]. Row 2i of gate/up is gate i, row 2i + 1 is up i.

An expert:  g, u = min(gate(x), 7), clamp(up(x), -7, 7);   down(g * sigmoid(1.702 g) * (u + 1))

On a GPU everything about the routing stays on the device and all sizes depend only on the number of rows, so a CUDA graph
can hold it (`plan`, then the kernels of ember/gpu/mxfp4.py). On the CPU the experts run one after another.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BETA = 1.702                    # gpt-oss's "quick GELU": g * sigmoid(BETA * g)


def unpack(q: torch.Tensor, e: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """q uint8 [..., K / 2], e uint8 [..., K / 32] -> [..., K] in plain PyTorch."""
    table = torch.tensor(VALUES + tuple(-v for v in VALUES), dtype=dtype, device=q.device)
    codes = torch.stack([q & 15, q >> 4], dim=-1).flatten(-2)
    scale = torch.ldexp(torch.ones_like(e, dtype=dtype), e.int() - 127)
    return table[codes.long()] * scale.repeat_interleave(32, dim=-1)


def glu(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    g, u = gate_up[..., ::2].clamp(max=limit), gate_up[..., 1::2].clamp(-limit, limit)
    return g * torch.sigmoid(BETA * g) * (u + 1)


@dataclass
class MxExperts:
    """All experts of one layer; what ember.model.moe.Moe is for float and int8 weights."""
    router: torch.Tensor            # [experts, d]
    router_bias: torch.Tensor
    gu_q: torch.Tensor              # [experts, 2 * intermediate, d / 2]
    gu_e: torch.Tensor
    gu_bias: torch.Tensor           # [experts, 2 * intermediate]
    down_q: torch.Tensor            # [experts, d, intermediate / 2]
    down_e: torch.Tensor
    down_bias: torch.Tensor
    top_k: int
    limit: float
    order: str = "file"             # of q and e; "slices": Triton's kernels, "lanes": the CUDA kernel (ember/gpu/mxfp4.py)
    static = True                   # no size in a step depends on which experts were chosen

    ARRAYS = ("router", "router_bias", "gu_q", "gu_e", "gu_bias", "down_q", "down_e", "down_bias")

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, a).nbytes for a in self.ARRAYS)

    def for_gpu(self, order: str | None = None) -> "MxExperts":
        """The weights into the order the GPU's kernels read, in place: the CUDA kernel's where it can run."""
        from ..gpu import mxfp4 as gpu
        order = order or gpu.best_order(self)
        if self.order != "file":
            raise ValueError(f"the weights are in the order {self.order!r} already")
        if max(int(self.gu_e.max()), int(self.down_e.max())) > 192:
            raise ValueError("MXFP4 scales above 2^65: the GPU kernels cannot hold them")
        if order == "slices":
            self.gu_q, self.gu_e = gpu.interleave(self.gu_q, self.gu_e)
            self.down_q, self.down_e = gpu.interleave(self.down_q, self.down_e)
        else:
            gpu.to_lanes(self.gu_q, self.gu_e)
            gpu.to_lanes(self.down_q, self.down_e)
        self.order = order
        return self

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(weights, experts) of each token: [T, top_k] both."""
        best, which = torch.nn.functional.linear(x, self.router, self.router_bias).float().topk(self.top_k, dim=-1)
        return best.softmax(-1), which

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: [T, d], the tokens of all sequences."""
        p, which = self.route(x)
        if x.device.type == "cuda" or self.kernels == "on":
            from ..gpu.mxfp4 import run
            return run(self, x, p, which)
        return self.one_by_one(x, p, which)

    kernels = "auto"                # "on": the GPU's kernels on the CPU too (Triton's interpreter, tests)

    def one_by_one(self, x: torch.Tensor, p: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
        if self.order != "file":
            raise ValueError("one_by_one reads the file's order")
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for i in which.unique().tolist():
            token, place = (which == i).nonzero(as_tuple=True)
            h = glu(_linear(x[token], self.gu_q[i], self.gu_e[i], self.gu_bias[i]), self.limit)
            out.index_add_(0, token, _linear(h, self.down_q[i], self.down_e[i], self.down_bias[i]) * p[token, place, None])
        return out.to(x.dtype)


def _linear(x: torch.Tensor, q: torch.Tensor, e: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if x.device.type == "cpu":
        from ..kernels import mxfp4
        if mxfp4() is not None:
            return mxfp4().linear(x.float(), q, e) + b
    return x.float() @ unpack(q, e).T + b


def take(weights: dict, p: str, cfg) -> MxExperts | None:
    """The experts of the layer whose names start with p, taken out of `weights`; None: not an MXFP4 layer."""
    if p + "mlp.experts.gate_up_proj_blocks" not in weights:
        return None

    def w(name: str) -> torch.Tensor:
        return weights.pop(p + "mlp." + name)

    m = MxExperts(w("router.weight"), w("router.bias"),
                  w("experts.gate_up_proj_blocks").flatten(-2), w("experts.gate_up_proj_scales"), w("experts.gate_up_proj_bias"),
                  w("experts.down_proj_blocks").flatten(-2), w("experts.down_proj_scales"), w("experts.down_proj_bias"),
                  cfg.experts_per_token, cfg.swiglu_limit)
    return m.for_gpu() if m.gu_q.device.type == "cuda" else m
