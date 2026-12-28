"""Speculative decoding inside the engine must be lossless (BUILD_LOG Stage 6, Step 107).

Greedy text with speculation must equal greedy text without it, for one user and for several at once. Where it differs,
the two tokens' scores must be nearly equal: a check runs other kernels than a one-row step, and rounding can turn such
a tie around, as it can between one user and a batch.

Run:  python tests/speculative/test_speculative.py          (SmolLM; fast)
      MODEL=models/Qwen2.5-1.5B-Instruct DRAFT=models/Qwen2.5-0.5B-Instruct python tests/speculative/test_speculative.py
      on a GPU: DEVICE=cuda QUANT=q4 (or none, with DTYPE=bfloat16)
"""
import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember import Engine, SamplingParams  # noqa: E402
from ember.speculative.drafters import NgramDrafter  # noqa: E402
from ember.speculative.accept import RoundCosts  # noqa: E402

MODEL = os.environ.get("MODEL", str(ROOT / "models/SmolLM2-135M-Instruct"))
DRAFT = os.environ.get("DRAFT", MODEL)      # a model is a perfect draft for itself
DEVICE, QUANT = os.environ.get("DEVICE", "cpu"), os.environ.get("QUANT", "int8")
DTYPE = os.environ.get("DTYPE", "bfloat16" if DEVICE == "cuda" else "float32")
QUESTIONS = ["List the days of the week.",
             "Repeat this sentence exactly: The quick brown fox jumps over the lazy dog.",
             "Write a Python function that adds two numbers.",
             "Count from 1 to 30, separated by commas."]
_engines: dict = {}


def engine(draft=None):
    if draft not in _engines:
        _engines[draft] = Engine(MODEL, quant=QUANT, dtype=DTYPE, device=DEVICE, prefix_cache_mb=64, kv_cache_mb=512,
                                 draft=draft)
    return _engines[draft]


def together(eng, params, questions=QUESTIONS):
    """All questions at once; the finished sequences."""
    seqs = [eng.new_sequence(eng.tokenizer.encode_chat([{"role": "user", "content": q}]), params) for q in questions]
    for s in seqs:
        eng.submit(s)
    while not all(s.done for s in seqs):
        eng.step()
    return seqs


def alone(eng, params, questions=QUESTIONS):
    return [together(eng, params, [q])[0] for q in questions]


_tie: list = []


def tie() -> float:
    """The largest gap that counts as a tie: measured, without any guessing. The same 40 positions are computed one row at
    a time and as one of 4, 8 and 16 users of plain steps; how far does the distance between the two best scores move?"""
    if _tie:
        return _tie[0]
    m = engine().model
    text = together(engine(), SamplingParams(temperature=0, max_tokens=60, ignore_eos=True), QUESTIONS[2:3])[0]
    n0, ids = len(text.prompt), text.history

    def gaps(users):
        cs = [m.new_cache() for _ in range(users)]
        for c in cs:
            m.forward(torch.tensor(ids[:n0]), c, 0)
        out = []
        for i in range(n0, n0 + 40):
            out.append(m.forward_batch([([ids[i]], c, i) for c in cs])[-1].float().cpu())
        return torch.stack(out)
    one = gaps(1)
    best = one.topk(2).indices
    d1 = one.gather(1, best)
    moved = 0.0
    for users in (4, 8, 16):
        d = gaps(users).gather(1, best)
        moved = max(moved, float(((d[:, 0] - d[:, 1]) - (d1[:, 0] - d1[:, 1])).abs().max()))
    _tie.append(max(2 * moved, 1e-3))              # twice what 40 positions showed: a test meets more of them
    print(f"  plain steps of 1, 4, 8, 16 users move the best two scores by up to {moved:.4f} against each other: "
          f"a gap below {_tie[0]:.4f} counts as a tie")
    return _tie[0]


def same_or_tie(eng, base, spec, penalty) -> int:
    """How many texts are identical; the others must part at a tie."""
    same = 0
    for a, b in zip(base, spec):
        if a.history == b.history and a.finish_reason == b.finish_reason:
            same += 1
            continue
        i = next((i for i, (x, y) in enumerate(zip(a.history, b.history)) if x != y), min(len(a.history), len(b.history)))
        logits = eng.model.forward(torch.tensor(a.history[:i]), eng.model.new_cache(), 0)[-1].float().cpu().clone()
        seen = torch.tensor(sorted(set(a.history[:i])))
        logits[seen] = torch.where(logits[seen] > 0, logits[seen] / penalty, logits[seen] * penalty)
        top = logits.topk(2).values
        gap = float(top[0] - top[1])
        print(f"     parts at token {i - len(a.prompt)}: best two scores {gap:.4f} apart")
        assert gap <= tie(), (gap, eng.tokenizer.decode(a.history[i - 5:]), eng.tokenizer.decode(b.history[i - 5:]))
    return same


def test_greedy_is_lossless():
    for penalty in (1.0, 1.1):
        params = SamplingParams(temperature=0, max_tokens=60, repetition_penalty=penalty)
        base = alone(engine(), params)
        for draft in ("ngram", DRAFT):
            eng = engine(draft)
            for k, adaptive in ((2, False), (5, False), (8, True)):
                eng.spec_k, eng.adaptive = k, adaptive
                for way in (alone, together):
                    spec = way(eng, params)
                    n = same_or_tie(engine(), base, spec, penalty)
                    st = [s.stats for s in spec]
                    drafted, rounds = sum(x.spec_drafted for x in st), sum(x.spec_rounds for x in st)
                    print(f"  penalty {penalty} {Path(draft).name} k={k}{' adaptive' if adaptive else ''}, {way.__name__}: "
                          f"{n}/{len(spec)} identical, {sum(x.spec_accepted for x in st)}/{drafted} guesses kept, "
                          f"{sum(x.completion_tokens for x in st)} tokens, {rounds} rounds")
                    assert adaptive or rounds > 0
                    if draft == MODEL and not adaptive:      # its own draft: nearly everything has to be right
                        assert sum(x.spec_accepted for x in st) > 0.9 * drafted


class HalfRight(NgramDrafter):
    """Guesses the true text, but every third guess is wrong: every place a guess can be rejected at gets its turn."""

    def __init__(self, texts):
        self.texts, self.n = texts, 0

    def propose(self, seqs, ks):
        out = []
        for s, k in zip(seqs, ks):
            true = next(t for t in self.texts if t[:len(s.prompt)] == s.prompt)
            g = true[len(s.history):len(s.history) + k]
            for j in range(len(g)):
                self.n += 1
                if self.n % 3 == 0:
                    g[j] = (g[j] + 1) % 40000
            out.append(g)
        return out


def test_wrong_guesses_and_graph_steps():
    """Rejections in the middle of a check, for four users, through the path a GPU takes: the check as one graph step
    (on a CPU the same buffers without recording, and the kernels in Triton's interpreter)."""
    params = SamplingParams(temperature=0, max_tokens=14 if DEVICE == "cpu" else 60, repetition_penalty=1.1)
    eng = Engine(MODEL, quant="none" if DEVICE == "cpu" else QUANT, dtype=DTYPE, device=DEVICE, kv_cache_mb=256, draft="ngram")
    eng.drafter, keep = None, eng.drafter
    base = alone(eng, params)
    eng.adaptive, eng.spec_k = False, 4
    for mode in ("auto", "on") if DEVICE == "cpu" else ("auto",):
        eng.prefix_cache.clear()
        eng.model.attention_kernel = eng.model.cuda_graphs = mode
        eng.drafter = HalfRight([s.history for s in base])
        spec = together(eng, params)
        st = [s.stats for s in spec]
        n = same_or_tie(eng, base, spec, 1.1)
        print(f"  graph steps {mode}: {n}/4 identical, {sum(x.spec_accepted for x in st)}/{sum(x.spec_drafted for x in st)} kept")
        assert 0 < sum(x.spec_accepted for x in st) < sum(x.spec_drafted for x in st)
        pool = eng.model.kv_pool()
        held = 1 if getattr(eng.model, "_graphs", None) else 0          # the graphs' spare block
        assert pool.n_free == pool.n_blocks - held, (pool.n_free, pool.n_blocks)
    eng.drafter = keep


def test_check_step_gives_every_row():
    """forward_batch(all_logits, on_device) for several sequences = each sequence's rows on its own."""
    m = engine().model
    runs = [list(range(20, 31)), list(range(50, 53)), [7]]
    want = torch.cat([m.forward(torch.tensor(r), m.new_cache(), 0, all_logits=True).cpu() for r in runs])
    got = m.forward_batch([(r, m.new_cache(), 0) for r in runs], all_logits=True, on_device=True).float().cpu()
    assert got.shape == want.shape == (15, m.cfg.vocab_size)
    print(f"  15 rows of 3 sequences: max |logit diff| {(got - want).abs().max():.1e}")
    assert (got - want).abs().max() < (2.0 if DEVICE == "cuda" else 1e-3)


def test_policy_stops_guessing_what_is_never_right():
    """A drafter that is always wrong costs a few rounds, then plain steps run ahead again (Step 80b)."""
    eng = engine("ngram")
    eng.spec_k, eng.adaptive = 8, True
    costs, eng.spec_costs = eng.spec_costs, RoundCosts(slope=0.18)
    eng.spec_costs.plain, eng.spec_costs.observe = {1: 0.02}, lambda *a: None       # fixed times: a busy machine must not decide

    class Wrong(HalfRight):
        def propose(self, seqs, ks):
            return [[(s.history[-1] + 1) % 40000] * k for s, k in zip(seqs, ks)]
    keep, eng.drafter = eng.drafter, Wrong([])
    before = eng.chained_steps
    s = together(eng, SamplingParams(temperature=0, max_tokens=100, ignore_eos=True), QUESTIONS[:1])[0]
    eng.drafter, eng.spec_costs = keep, costs
    print(f"  {s.stats.spec_rounds} rounds, {eng.chained_steps - before} of 99 steps launched ahead")
    assert s.stats.spec_rounds < 15 and eng.chained_steps - before > 70


def test_seeded_text_does_not_depend_on_guesses():
    params = SamplingParams(temperature=0.8, seed=11, max_tokens=40)
    a, b = (alone(e, params, QUESTIONS[:1])[0] for e in (engine(), engine("ngram")))
    assert a.history == b.history and b.stats.spec_drafted == 0
    hot = SamplingParams(temperature=0.8, max_tokens=40)                     # no seed: guesses are checked by sampling
    eng = engine("ngram")
    eng.adaptive, eng.spec_k = False, 4
    seqs = together(eng, hot)
    print(f"  seeded text the same; without a seed {sum(s.stats.spec_accepted for s in seqs)} guesses kept")
    assert all(s.done for s in seqs)


def test_max_tokens_and_stop_respected():
    eng = engine(DRAFT)
    eng.adaptive, eng.spec_k = False, 5
    for n in (1, 2, 7):
        text, last = eng.complete([{"role": "user", "content": "Count from 1 to 50."}],
                                  SamplingParams(temperature=0, max_tokens=n))
        assert last.stats.completion_tokens == n, (n, last.stats.completion_tokens)
    text, last = eng.complete([{"role": "user", "content": "Count from 1 to 20, comma separated."}],
                              SamplingParams(temperature=0, max_tokens=80, stop=["7"]))
    print(f"  max_tokens 1/2/7 respected; stop='7' -> {text!r} ({last.finish_reason})")
    assert "7" not in text and last.finish_reason == "stop"
    assert isinstance(engine("ngram").drafter, NgramDrafter) and not eng.running


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
