"""The accept/reject rule must leave the output distribution *exactly* the target's.

Draw many samples on small random distributions and compare frequencies with p.
Run:  python tests/test_speculative_math.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.speculative import (Acceptance, StepCosts, choose_k, expected_tokens,  # noqa: E402
                                ngram_propose, verify)

N = 100_000


def empirical(p, q, point_mass=False, seed=0):
    rng = torch.Generator().manual_seed(seed)
    counts = torch.zeros(len(p))
    accepted = 0
    for _ in range(N):
        d = int(torch.multinomial(q, 1, generator=rng))           # the draft's guess
        out, n_acc = verify([p, p], [None if point_mass else q], [d], rng)
        counts[out[0]] += 1                                       # first output token
        accepted += n_acc
    return counts / N, accepted / N


def test_output_distribution_equals_target():
    g = torch.Generator().manual_seed(1)
    for trial in range(3):
        p = torch.rand(8, generator=g) ** 3
        p /= p.sum()
        q = torch.rand(8, generator=g) ** 3
        q /= q.sum()
        freq, acc = empirical(p, q, seed=trial)
        err = (freq - p).abs().max().item()
        expected_acc = torch.minimum(p, q).sum().item()   # theory: sum of min(p, q)
        print(f"trial {trial}: max |freq - p| = {err:.4f}, acceptance {acc:.3f} "
              f"(theory {expected_acc:.3f})")
        assert err < 0.006, err                          # ~3x the sampling noise at N=100k
        assert abs(acc - expected_acc) < 0.01


def test_point_mass_drafter_is_lossless():
    """n-gram drafts have no distribution (q = point mass on the guess)."""
    g = torch.Generator().manual_seed(7)
    p = torch.rand(6, generator=g)
    p /= p.sum()
    q = torch.rand(6, generator=g)
    q /= q.sum()                     # only used to pick guesses
    freq, acc = empirical(p, q, point_mass=True)
    err = (freq - p).abs().max().item()
    print(f"point-mass drafter: max |freq - p| = {err:.4f}, acceptance {acc:.3f}")
    assert err < 0.006


def test_greedy_reduces_to_exact_match():
    rng = torch.Generator().manual_seed(0)
    one_hot = lambda i: torch.nn.functional.one_hot(torch.tensor(i), 10).float()  # noqa: E731
    p_rows = [one_hot(3), one_hot(5), one_hot(7), one_hot(1)]
    q_rows = [one_hot(3), one_hot(5), one_hot(2)]
    out, n = verify(p_rows, q_rows, [3, 5, 2], rng)
    print(f"greedy: drafts [3, 5, 2], target wants [3, 5, 7] -> kept {out}, accepted {n}")
    assert out == [3, 5, 7] and n == 2
    out, n = verify(p_rows, q_rows[:2] + [one_hot(7)], [3, 5, 7], rng)
    assert out == [3, 5, 7, 1] and n == 3                # all accepted + bonus token


def test_ngram_propose():
    t = [1, 2, 3, 4, 5, 9, 9, 1, 2, 3]
    assert ngram_propose(t, k=3) == [4, 5, 9]            # "1 2 3" seen before, followed by 4 5 9
    assert ngram_propose([1, 2, 3, 4], k=3) == []        # no repeat, no guess
    print("ngram_propose ok")


def test_expected_tokens():
    assert expected_tokens(0.0, 4) == 1.0                # every guess wrong: just the target's token
    assert expected_tokens(1.0, 4) == 5.0                # every guess right: k + 1
    assert abs(expected_tokens(0.5, 2) - 1.75) < 1e-12   # 1 + 0.5 + 0.25
    # Simulate: geometric acceptance with alpha = 0.8, k = 3
    g = torch.Generator().manual_seed(0)
    sims = []
    for _ in range(20000):
        n = 0
        while n < 3 and float(torch.rand(1, generator=g)) < 0.8:
            n += 1
        sims.append(n + 1)
    assert abs(sum(sims) / len(sims) - expected_tokens(0.8, 3)) < 0.03
    print("expected_tokens ok")


def test_acceptance_estimate_tracks_rate():
    a = Acceptance()
    g = torch.Generator().manual_seed(1)
    for _ in range(300):                       # true per-guess rate 0.3, k = 4
        n = 0
        while n < 4 and float(torch.rand(1, generator=g)) < 0.3:
            n += 1
        a.update(4, n)
    assert 0.15 < a.alpha < 0.45, a.alpha
    for _ in range(40):                        # text changes: now everything is accepted
        a.update(4, 4)
    assert a.alpha > 0.95, a.alpha
    print(f"acceptance estimate ok ({a.alpha:.3f})")


def test_choose_k_follows_costs():
    c = StepCosts()
    for n, t in [(1, 0.090), (2, 0.118), (3, 0.130), (5, 0.155), (7, 0.198)]:   # Step 29b, ms -> s
        c.observe_target(n, t)
    c.observe_draft(0.041)                                   # per guess, overheads included
    assert choose_k(0.95, 4, c, model_draft=True) >= 3       # code-like text: guess a lot
    assert choose_k(0.55, 4, c, model_draft=True) == 0       # chat-like: not worth it
    assert choose_k(0.15, 8, c, model_draft=False) == 0      # n-gram, few matches
    assert choose_k(0.90, 8, c, model_draft=False) >= 4      # n-gram, copying the prompt
    assert abs(c.target_time(4) - 0.1425) < 1e-9             # interpolated between 3 and 5
    print("choose_k ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
