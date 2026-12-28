"""Step 120f: requests get room in the KV pool bit by bit; when it runs out, the one that came last steps back, and no text changes.

Run:  python tests/engine/test_room.py
"""
import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.engine import engine as E  # noqa: E402
from ember.engine.engine import Engine  # noqa: E402
from ember.kv.blocks import BLOCK_SIZE  # noqa: E402
from ember.engine.sampler import SamplingParams  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PATH = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
PROMPTS = [list(range(20 + i * 50, 20 + i * 50 + n)) for i, n in enumerate((5, 40, 90, 33, 64, 17))]


def _run(e, prompts, n):
    """All at once: the texts, the sequences, the most that ran together, and that the pool never ran out."""
    seqs = [e.new_sequence(p, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)) for p in prompts]
    for s in seqs:
        e.submit(s)
    most = 0
    while not all(s.done for s in seqs):
        e.step()
        most = max(most, len(e.running))
        assert e.model.kv_pool().n_free >= 0
    while e.has_work():
        e.step()
    return [s.history for s in seqs], seqs, most


def _check(monkeypatch, mb, n, **kw):
    monkeypatch.setattr(E, "AHEAD", 48)
    monkeypatch.setattr(E, "MARGIN", 20)
    e = Engine(PATH, device=DEV, quant="none", dtype="float32", max_batch=8, kv_cache_mb=mb, max_seq=1024, **kw)
    pool = e.model.kv_pool()
    want = [_run(e, [p], n)[0][0] for p in PROMPTS]
    e.prefix_cache.clear()
    assert sum(len(p) + n for p in PROMPTS) > pool.n_blocks * BLOCK_SIZE        # they do not fit together at their full length
    got, seqs, most = _run(e, PROMPTS, n)
    assert got == want
    back = [s.stats.stepped_back for s in seqs]
    print(f"  {pool.n_blocks} blocks, {most} at once, stepped back {back}")
    assert most == len(PROMPTS) and sum(back) > 0 and back[0] == 0              # all start; the first never steps back
    assert all(s.stats.completion_tokens == n for s in seqs)
    assert sum(pool.refs) <= 1                                                  # nothing leaked (the graphs' spare block)


def test_they_step_back(monkeypatch):
    _check(monkeypatch, 40, 200)


def test_with_guesses(monkeypatch):
    _check(monkeypatch, 40, 200, draft="ngram")


def test_open_replies_start_together():
    """What an agent's requests look like: no limit. Before Step 120f three of them filled any pool."""
    e = Engine(PATH, device=DEV, quant="none", dtype="float32", max_batch=8, kv_cache_mb=420, max_seq=8192)
    seqs = [e.new_sequence(p, SamplingParams(temperature=0, max_tokens=-1)) for p in PROMPTS]
    for s in seqs:
        e.submit(s)
    e.step()
    assert len(e.running) == len(PROMPTS), len(e.running)
