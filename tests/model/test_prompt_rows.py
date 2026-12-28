"""Steps 67-68: prompt chunks, mixed batches and all-logits runs as rows through the attention kernel and the fused step.

Each scenario runs four ways on its own caches:
- torch:   the Step 55 path (per-sequence PyTorch attention, unfused): the reference;
- rows:    every new token a row through the kernel and the fused ops, eagerly;
- unfused: rows through the kernel, PyTorch small ops;
- graph:   rows on the static, padded graph buffers (on a GPU recorded and replayed; on the laptop run eagerly).
Bar (BUILD_LOG Step 67, float32): same top token at every compared position, max |logit diff| <= 1e-3.

On a machine with a GPU: real kernels. On the laptop: Triton's interpreter (exact, slow).

Run:  python tests/model/test_prompt_rows.py
"""
import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")   # must be set before the kernels are defined
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.model.graphs import DecodeGraphs  # noqa: E402
from ember.model.transformer import Transformer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SMOLLM = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
MODES = {  # attention_kernel, fused_ops, cuda_graphs, fused_prompts
    "torch": ("off", "off", "off", "off"),
    "rows": ("on", "on", "off", "on"),
    "unfused": ("on", "off", "off", "on"),
    "graph": ("on", "on", "on", "on"),
}


def toks(a, n):
    return torch.arange(a, a + n) % 4000 + 20


def scenarios(m):
    """Each yields (label, logits) for one mode; the model's switches are already set."""
    def chunks():                       # a 40-token prompt (crosses two blocks), a 25-token chunk after it, 3 decodes
        c, out = m.new_cache(), []
        out.append(m.forward(toks(0, 40), c, 0))
        out.append(m.forward(toks(40, 25), c, 40))
        for i in range(3):
            out.append(m.forward(toks(65 + i, 1), c, 65 + i))
        return torch.cat(out)

    def shared_prefix():                # a second prompt sharing the first 36 positions (copy-on-write of block 2)
        a = m.new_cache()
        m.forward(toks(100, 40), a, 0)
        b = a.copy_prefix(36, m.max_seq)
        got = m.forward(toks(500, 19), b, 36)
        again = m.forward(toks(140, 1), a, 40)          # a's own block 2 must be untouched
        return torch.cat([got, again])

    def mixed():                        # one 23-token prompt chunk + 2 users decoding, in one step
        u = [m.new_cache() for _ in range(2)]
        m.forward(toks(200, 17), u[0], 0)
        m.forward(toks(300, 31), u[1], 0)
        new = m.new_cache()
        return m.forward_batch([(toks(400, 23), new, 0), (toks(217, 1), u[0], 17), (toks(331, 1), u[1], 31)])

    def all_logits():                   # every row's logits (perplexity runs)
        return m.forward(toks(600, 30), m.new_cache(), 0, all_logits=True)

    def padded():                       # 70 rows: the 128-row graph with 58 padding rows
        return m.forward(toks(700, 70), m.new_cache(), 0)

    def tiled():                        # Step 68: 130 rows use the tiled prompt kernel (eager; the 256-row graph)
        c = m.new_cache()
        a = m.forward(toks(800, 130), c, 0)
        return torch.cat([a, m.forward(toks(930, 1), c, 130)])

    def long_decode():                  # Step 68: one user after 300 positions: 16 splits of 19 blocks
        c = m.new_cache()
        m.forward(toks(1000, 300), c, 0)
        return torch.cat([m.forward(toks(1300 + i, 1), c, 300 + i) for i in range(2)])

    return {"chunks": chunks, "shared_prefix": shared_prefix, "mixed": mixed, "all_logits": all_logits,
            "padded": padded, "tiled": tiled, "long_decode": long_decode}


def test_rows_match_reference():
    if not SMOLLM.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    m = Transformer.load(SMOLLM, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    assert DecodeGraphs.size_for(70, 1) == 128 and DecodeGraphs.size_for(512, 64) == 512
    assert DecodeGraphs.size_for(513, 1) is None and DecodeGraphs.size_for(100, 129) is None
    names = list(scenarios(m))
    got = {}
    for mode, (kernel, fused, graphs, prompts) in MODES.items():
        m.attention_kernel, m.fused_ops, m.cuda_graphs, m.fused_prompts = kernel, fused, graphs, prompts
        m._graphs = None
        for name, fn in scenarios(m).items():
            got[mode, name] = fn()
    for name in names:
        ref = got["torch", name]
        line = []
        for mode in ("rows", "unfused", "graph"):
            d = (got[mode, name] - ref).abs().max().item()
            same = (got[mode, name].argmax(-1) == ref.argmax(-1)).all().item()
            line.append(f"{mode} {d:.1e}")
            assert same and d <= 1e-3, (name, mode, d, same)
        print(f"  {name:13s} ({ref.shape[0]} rows of logits): {', '.join(line)} (bar 1e-3), same tokens")
    m.attention_kernel = m.fused_ops = m.cuda_graphs = m.fused_prompts = "auto"


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
