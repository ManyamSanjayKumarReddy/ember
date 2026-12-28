"""Step 57: decode steps on static, padded buffers (replayed as CUDA graphs on a GPU).

The graph path must give the same logits as the Step 56 path (kernel, no graph) and the Step 55
path (per-user PyTorch), for batch sizes that are and are not recorded sizes (3 -> 4, 5 -> 8), while
users cross block boundaries, with copy-on-write of shared blocks, and without the padding rows
touching any real user's blocks.

On a machine with a GPU the graphs are really recorded and replayed; on the laptop the same static
buffers run eagerly with the kernel in Triton's interpreter (exact, slow).

Run:  python tests/model/test_cuda_graphs.py
"""
import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")   # must be set before the kernel is defined
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.model.graphs import DecodeGraphs  # noqa: E402
from ember.model.transformer import Transformer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PATH = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))   # SMOLLM: on Modal


def run(m, n_users, steps):
    """n_users decode `steps` tokens three ways from the same prompts; returns the worst logit diffs."""
    prompts = [list(range(10 + u, 10 + u + n)) for u, n in enumerate((5, 16, 23, 1, 31, 9, 14)[:n_users])]
    sets = {"graph": [], "kernel": [], "torch": []}
    nxt = []
    for p in prompts:
        c = m.new_cache()
        nxt.append(int(m.forward(torch.tensor(p), c, 0)[0].argmax()))
        sets["graph"].append(c)
        sets["kernel"].append(c.copy_prefix(len(p), m.max_seq))   # shares the blocks: copy-on-write
        sets["torch"].append(c.copy_prefix(len(p), m.max_seq))
    modes = {"graph": ("on", "on"), "kernel": ("on", "off"), "torch": ("off", "off")}
    pos, worst = [len(p) for p in prompts], {"kernel": 0.0, "torch": 0.0}
    for _ in range(steps):
        out = {}
        for name, (kernel, graphs) in modes.items():
            m.attention_kernel, m.cuda_graphs = kernel, graphs
            out[name] = m.forward_batch([(torch.tensor([t]), c, s) for t, c, s in zip(nxt, sets[name], pos)])
        for ref in ("kernel", "torch"):
            worst[ref] = max(worst[ref], (out["graph"] - out[ref]).abs().max().item())
            assert (out["graph"].argmax(-1) == out[ref].argmax(-1)).all(), ref
        nxt, pos = [int(x) for x in out["torch"].argmax(-1)], [s + 1 for s in pos]
    m.attention_kernel, m.cuda_graphs = "auto", "auto"
    for name in sets:
        for c, s in zip(sets[name], pos):
            assert c.length == s
    return worst


def test_graph_path_matches():
    if not PATH.exists():
        print("  skipped: no SmolLM2-135M-Instruct")
        return
    m = Transformer.load(PATH, dtype=torch.float32, quant="none", kv_cache_mb=64, device=DEV)
    steps = 20 if DEV == "cuda" else 10        # from 23 and 31: crosses the block boundary at 32
    for n in (1, 3, 5):
        worst = run(m, n, steps)
        print(f"  {n} users (recorded size {DecodeGraphs.size_for(n)}) x {steps} steps: max |logit diff| "
              f"vs kernel {worst['kernel']:.2e}, vs PyTorch {worst['torch']:.2e} (bar 1e-3), same tokens")
        assert max(worst.values()) < 1e-3
    g = m._decode_graphs()
    # decode steps of 1, 3, 5 users ran the 1-, 4- and 8-row graphs; since Step 67 the prompts (5-31 tokens) run as
    # row graphs too, so other sizes may be recorded as well
    assert {1, 4, 8} <= set(g.runs), sorted(g.runs)
    assert all(r[3] is not None for r in g.runs.values()) == (DEV == "cuda")
    # The spare block is held by the graphs for good and by nobody else.
    assert m.kv_pool().refs[g.spare] == 1


def test_sizes():
    assert [DecodeGraphs.size_for(b) for b in (1, 2, 3, 5, 16, 17, 64)] == [1, 2, 4, 8, 16, 32, 64]
    # Step 73: up to 128 sequences per graph (64 before: 65-128 users ran without graphs)
    assert [DecodeGraphs.size_for(b) for b in (65, 128)] == [128, 128]
    assert DecodeGraphs.size_for(129) is None
    assert DecodeGraphs.size_for(300, 2) == 512


def test_fill_decode():
    """Step 73: the decode-only fill writes exactly what the general one does."""
    import types
    import numpy as np
    import torch
    from ember.model import graphs as M
    W = M.BlockPool.blocks_for(2048)
    g = types.SimpleNamespace(W=W, spare=7, logit_rows=DecodeGraphs.logit_rows, G=6, pool=types.SimpleNamespace(states=None),
                              model=types.SimpleNamespace(cfg=types.SimpleNamespace(head_dim=64)))
    g._fill_decode = DecodeGraphs._fill_decode
    for B, n in ((1, 1), (3, 4), (40, 64), (128, 128)):
        seqs = [([11 + i], types.SimpleNamespace(blocks=list(range(1000 + 200 * i, 1128 + 200 * i))), 15 + 13 * i)
                for i in range(B)]
        size = n * (7 + W) + DecodeGraphs.logit_rows(n)
        fast, slow = np.zeros(size, np.int32), np.zeros(size, np.int32)
        DecodeGraphs._fill(g, fast, n, seqs)
        saved = M.n_rows_all_one
        M.n_rows_all_one = lambda seqs: False
        try:
            DecodeGraphs._fill(g, slow, n, [(torch.tensor(t), c, s) for t, c, s in seqs])
        finally:
            M.n_rows_all_one = saved
        assert (fast == slow).all(), (B, np.nonzero(fast != slow))
    print("  decode fill = general fill for 1, 3, 40 and 128 users")


if __name__ == "__main__":
    print(f"device: {DEV}{' (Triton interpreter, no recording)' if DEV == 'cpu' else ''}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
