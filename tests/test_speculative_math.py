"""The accept/reject rule must leave the output distribution *exactly* the target's.

Draw many samples on small random distributions and compare frequencies with p.
Run:  python tests/test_speculative_math.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.speculative import (Acceptance, NgramText, RoundCosts, accept, expected_tokens,  # noqa: E402
                                ngram_propose, plan_guesses, verify)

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


def test_sample_then_compare_is_lossless():
    """Step 107: draw from every row first, compare with the guesses afterwards. The first two output tokens together
    must be distributed as if drawn one by one, where the second depends on the first."""
    g = torch.Generator().manual_seed(3)
    p1 = torch.rand(5, generator=g) ** 2
    p1 /= p1.sum()
    p2 = torch.rand(5, 5, generator=g) ** 2              # p2[a]: the second token's distribution after a
    p2 /= p2.sum(1, keepdim=True)
    guess = [int(p1.argmax()), 2]
    n = 200_000
    first = torch.multinomial(p1, n, replacement=True, generator=g).tolist()
    second = torch.multinomial(p2[guess[0]], n, replacement=True, generator=g).tolist()     # rows see the guesses
    third = torch.multinomial(p2[guess[1]], n, replacement=True, generator=g).tolist()
    later = torch.stack([torch.multinomial(p2[a], n, replacement=True, generator=g) for a in range(5)]).tolist()
    counts, kept = torch.zeros(5, 5), 0
    for i in range(n):
        out, right = accept([first[i], second[i], third[i]], guess)
        kept += right > 0
        assert len(out) == right + 1
        b = out[1] if len(out) > 1 else later[out[0]][i]                  # rejected at once: a normal step follows
        counts[out[0], b] += 1
    err = (counts / n - p1[:, None] * p2).abs().max().item()
    print(f"sample, then compare: max |freq - p| = {err:.4f} over pairs, first guess kept {kept / n:.3f} "
          f"(theory {float(p1[guess[0]]):.3f})")
    assert err < 0.004 and abs(kept / n - float(p1[guess[0]])) < 0.005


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
    assert ngram_propose([7, 1, 2, 7, 1, 2, 7, 1], k=5) == [2, 7, 1, 2, 7]     # goes on repeating past the end
    assert ngram_propose([1], k=3) == ngram_propose([], k=3) == ngram_propose(t, k=0) == []

    def slow(tokens, k):                                 # the rule, written plainly
        for n in (4, 3, 2):
            for at in range(len(tokens) - n - 1, -1, -1):
                if len(tokens) > n and tokens[at:at + n] == tokens[-n:]:
                    follow = list(tokens[at + n:])
                    while len(follow) < k:
                        follow += tokens[at + n:]
                    return follow[:k]
        return []
    g = torch.Generator().manual_seed(5)
    for vocab in (3, 8, 40):
        text, grows = [], NgramText()
        for i in range(400):
            text.append(int(torch.randint(vocab, (1,), generator=g)))
            assert grows.propose(text, 6) == slow(text, 6), (vocab, text)
    big = torch.randint(5000, (4096,), generator=g).tolist()
    t = NgramText()
    t.propose(big, 8)
    t0 = time.perf_counter()
    for _ in range(200):
        t.propose(big, 8)
    print(f"ngram ok; a search over 4,096 tokens takes {(time.perf_counter() - t0) / 200 * 1e6:.0f} us")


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


def costs_of(plain, check, draft=None, slope=0.18):
    c = RoundCosts(slope=slope)
    c.plain, c.check, c.draft = dict(plain), dict(check), dict(draft or {})
    return c


def test_plan_follows_costs():
    laptop = costs_of({1: 0.090}, {2: 0.118, 3: 0.130, 5: 0.155, 7: 0.198}, {1: 0.041})      # Step 29b, s
    assert plan_guesses([0.95], [4], laptop)[0] >= 3                     # code-like text: guess a lot
    assert plan_guesses([0.55], [4], laptop) == [0]                      # chat-like: not worth it
    assert plan_guesses([0.10], [8], laptop, drafting=False) == [0]      # copying, few matches
    assert plan_guesses([0.90], [8], laptop, drafting=False)[0] >= 6
    assert plan_guesses([0.9], [4], RoundCosts()) == [0]                 # nothing measured yet: a plain step first

    size = lambda n: 1 << (n - 1).bit_length()                           # noqa: E731  (CUDA graphs)
    gpu = costs_of({1: 0.0190, 4: 0.0194}, {2: 0.0190, 4: 0.0194, 8: 0.0200, 16: 0.0210}, {1: 0.003, 4: 0.003})
    assert plan_guesses([0.9], [15], gpu, size, drafting=False) == [15]  # rows up to a graph's size are free
    ks = plan_guesses([0.95, 0.95, 0.3, 0.0], [15] * 4, gpu, size, drafting=False)
    print("plan: users who accept 95 / 95 / 30 / 0 % get", ks, "guesses")
    assert ks[0] >= 4 and ks[1] >= 4 and ks[2] <= 2 and ks[3] == 0 and 4 + sum(ks) in (8, 16, 32)
    assert plan_guesses([0.9] * 4, [0] * 4, gpu, size) == [0] * 4
    gpu.lone = {4: 0.0394}                                               # stopping the chain costs 20 ms
    busy = [0.45] * 4
    assert any(plan_guesses(busy, [2] * 4, gpu, size, drafting=False))
    assert not any(plan_guesses(busy, [2] * 4, gpu, size, drafting=False, running_ahead=True))
    t0 = time.perf_counter()
    for _ in range(100):
        plan_guesses([0.6 + 0.01 * i for i in range(32)], [7] * 32, costs_of({32: 7.0}, {64: 9.0}, {32: 3.9}, 0.02), size)
    print(f"plan for 32 users: {(time.perf_counter() - t0) * 10:.2f} ms")
    assert sum(plan_guesses([1.0] * 4, [50] * 4, costs_of({4: 1.0}, {}, slope=0.0), size, 128, False)) == 124


def test_costs_forget_the_first_and_cap_outliers():
    c = RoundCosts()
    c.observe("check", 4, 9.0)                           # compiled a kernel
    assert c.check == {}
    c.observe("check", 4, 1.0)
    c.observe("check", 4, 100.0)
    assert abs(c.check[4] - 1.4) < 1e-9
    c.plain[1] = 0.5
    assert abs(c.check_time(8, 1) - (1.4 + 4 * 0.18 * 0.5)) < 1e-9     # beyond what is known: the guessed slope at most
    c.check[8] = 2.0
    assert c.check_time(6, 1) == (1.4 + 2.0) / 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
