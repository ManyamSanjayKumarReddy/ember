"""Speculative decoding (BUILD_LOG Stage 6; for several users and on a GPU since Step 107).

A cheap *drafter* (ember/speculative/drafters.py) guesses k tokens; the target model checks all of them in one
forward pass; we keep the longest correct run plus one token of the target's own. This file holds the
pieces that need neither a model nor the engine:

  verify()        the general accept/reject rule that makes the output *lossless*. The engine uses its
                  special case since Step 107: the drafter names one token, so sampling the target's row
                  and comparing is the same rule (`accept`)
  NgramText       a drafter that needs no model: copy what followed the same words earlier in the text
                  ("prompt lookup decoding")
  Acceptance, RoundCosts, plan_guesses()
                  adaptive speculation (Steps 30, 107): guess only as many tokens as are expected to pay
                  off, given the recent acceptance rates and the measured times on this machine
"""

from __future__ import annotations

import numpy as np
import torch


def verify(p_rows: list[torch.Tensor], q_rows: list[torch.Tensor | None],
           drafts: list[int], rng: torch.Generator) -> tuple[list[int], int]:
    """Decide which draft tokens to keep.

    p_rows: k+1 target distributions. p_rows[i] is the target's distribution for
            the token *after* drafts[:i] (so p_rows[k] is for the bonus token).
    q_rows: k draft distributions (q_rows[i] produced drafts[i]); None means
            the drafter was certain (a point mass on drafts[i], e.g. n-gram).
    Returns (tokens to append, number of draft tokens accepted).

    The rule (Leviathan et al. 2023; Chen et al. 2023), for each guess d:
        accept with probability min(1, p(d) / q(d))
        on rejection, draw from the leftover  max(0, p - q), renormalised, and stop
    If every guess is accepted, also draw a bonus token from p_rows[k].
    This makes each output token distributed *exactly* as p, as if the target had
    sampled it alone. With greedy decoding, p and q are one-hot, so this reduces
    to "accept while the target's top choice equals the guess".
    """
    out: list[int] = []
    for i, d in enumerate(drafts):
        p, q = p_rows[i], q_rows[i]
        q_d = 1.0 if q is None else float(q[d])
        p_d = float(p[d])
        if q_d > 0 and float(torch.rand(1, generator=rng)) < min(1.0, p_d / q_d):
            out.append(d)
            continue
        # Rejected: sample from what p has *more* of than q.
        if q is None:
            residual = p.clone()
            residual[d] = 0.0
        else:
            residual = (p - q).clamp(min=0.0)
        if float(residual.sum()) <= 0.0:      # p == q exactly: any p-sample is fine
            residual = p
        out.append(int(torch.multinomial(residual / residual.sum(), 1, generator=rng)))
        return out, i
    out.append(int(torch.multinomial(p_rows[len(drafts)], 1, generator=rng)))
    return out, len(drafts)


def accept(sampled: list[int], drafts: list[int]) -> tuple[list[int], int]:
    """verify() for guesses without probabilities. sampled[i] was drawn from the target's distribution after
    drafts[:i], as in any plain step (k + 1 of them). Returns (tokens to append, number of guesses accepted).

    A guess d must be kept with probability p(d), and otherwise replaced by a draw from p without d. One draw t
    from p does both: t == d has probability p(d), and a t that is not d is a draw from p without d."""
    n = 0
    while n < len(drafts) and sampled[n] == drafts[n]:
        n += 1
    return sampled[:n + 1], n


class NgramText:
    """One sequence's text, searchable for the last place where its current ending appeared before.

    E.g. if the text ends with "... def foo(x" and "def foo(x" appeared before, followed by "): return x",
    guess "): return x". The longest match (2 to 4 tokens) wins, then the most recent. The text is a numpy
    array that grows with the sequence, so a search is two comparisons over it, not a Python loop."""

    def __init__(self):
        self.buf, self.n = np.empty(1024, dtype=np.int64), 0

    def propose(self, tokens: list[int], k: int, max_n: int = 4) -> list[int]:
        """Up to k guesses for what follows `tokens` (which only ever grows between calls); [] if nothing matches."""
        n = len(tokens)
        if n > len(self.buf):
            grown = np.empty(max(n, 2 * len(self.buf)), dtype=np.int64)
            grown[:self.n] = self.buf[:self.n]
            self.buf = grown
        self.buf[self.n:n] = tokens[self.n:]
        self.n = n
        if n < 3 or k <= 0:
            return []
        a = self.buf[:n]
        ends = np.flatnonzero((a[1:-1] == a[-1]) & (a[:-2] == a[-2])) + 1      # last index of each earlier match
        for back in range(2, max_n):                                          # keep the longer matches, if any
            if not len(ends) or n <= back + 1:
                break
            longer = ends[(ends >= back) & (a[ends - back] == a[-1 - back])]
            if not len(longer):
                break
            ends = longer
        if not len(ends):
            return []
        at = int(ends[-1]) + 1
        out = a[at:at + k].tolist()
        while len(out) < k:                       # the match reaches the text's end: a repetition, so go on repeating
            out.append(out[len(out) - (n - at)])
        return out


def ngram_propose(tokens: list[int], k: int) -> list[int]:
    return NgramText().propose(tokens, k)


# ------------------------------------------------------------- adaptive k
def expected_tokens(alpha: float, k: int) -> float:
    """Expected tokens produced by one round with k guesses, if each guess is
    accepted with probability alpha (given all earlier ones were):
    1 (the target's own token) + alpha + alpha^2 + ... + alpha^k."""
    if alpha >= 1.0:
        return k + 1.0
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


class Acceptance:
    """Running estimate of the per-guess acceptance rate of one sequence.

    A round that guesses k and keeps n is n successes out of n + 1 trials if a
    guess was rejected (the (n+1)-th), or n out of n if all were kept. Older
    rounds fade (decay) so the estimate follows the text as it changes, e.g.
    from copying code to writing prose. Starts optimistic so we try at all.
    """

    def __init__(self, prior: float = 0.75, prior_weight: float = 4.0, decay: float = 0.85):
        self.prior = (prior * prior_weight, prior_weight)
        self.hits, self.trials = self.prior
        self.decay = decay

    def forget(self) -> None:
        """Back to the start: the text may have changed while nobody guessed."""
        self.hits, self.trials = self.prior

    def near(self, others: "Acceptance", weight: float = 4.0) -> float:
        """This text's rate, as if `weight` more guesses had gone as they do in all texts (Step 110): one text's last few
        rounds are a small sample, and a new text has none."""
        return (self.hits + weight * others.alpha) / (self.trials + weight)

    def update(self, n_drafted: int, n_accepted: int) -> None:
        if n_drafted <= 0:
            return
        self.hits = self.hits * self.decay + n_accepted
        self.trials = self.trials * self.decay + n_accepted + (n_accepted < n_drafted)

    @property
    def alpha(self) -> float:
        return self.hits / self.trials


class RoundCosts:
    """Measured times, as running averages, so the policy fits whatever machine and models we run on:
    plain[n]  one plain step for n users (whole step, everything included)
    check[n]  one check of n rows, from the finished guesses to the kept tokens
    draft[n]  the drafter's time per guess and round, for n users that get guesses (one that makes all guesses at once: per round)
    lone[n]   a plain step that nothing ran ahead of or behind (Step 80b), from its launch to its tokens on the host
    A size's first measurement is dropped: it may include compiling a kernel."""

    def __init__(self, slope: float = 0.18, weight: float = 0.2):
        """slope: before anything is measured, each row more costs this share of a plain step (0.18: Step 29b, a CPU;
        0.02 on a GPU, Step 101)."""
        self.plain: dict[int, float] = {}
        self.check: dict[int, float] = {}
        self.draft: dict[int, float] = {}
        self.lone: dict[int, float] = {}
        self.slope, self.weight = slope, weight
        self.met: set = set()

    def observe(self, kind: str, n: int, seconds: float) -> None:
        if (kind, n) not in self.met:
            self.met.add((kind, n))
            return
        d = getattr(self, kind)
        old = d.get(n)
        # one very slow round (another process, a recording) must not switch guessing off for long
        d[n] = seconds if old is None else old + self.weight * (min(seconds, 3 * old) - old)

    def check_time(self, rows: int, users: int) -> float:
        """Measured, or between the nearest measured sizes, or beyond them as steeply as they grow (never steeper than
        the guess: a size that looks too expensive to try would never be measured)."""
        if rows in self.check:
            return self.check[rows]
        base = self.plain[users]
        known = sorted([(users, base)] + [(n, t) for n, t in self.check.items() if n > users])
        above = next((k for k in known if k[0] > rows), None)
        lo_n, lo = [k for k in known if k[0] <= rows][-1]
        if above is not None:
            return lo + (above[1] - lo) * (rows - lo_n) / (above[0] - lo_n)
        slope = self.slope * base
        if len(known) > 1:
            slope = min(slope, max(0.0, (known[-1][1] - base) / (known[-1][0] - users)))
        return lo + slope * (rows - lo_n)

    def switch_time(self, users: int) -> float:
        """What it costs to stop running ahead for a check and start again: a lone step is longer than one in a chain."""
        return max(0.0, self.lone.get(users, 0.0) - self.plain[users])

    def draft_time(self, users: int) -> float:
        if not self.draft:
            return 0.2 * self.plain[users]
        return self.draft[min(self.draft, key=lambda n: abs(n - users))]


def plan_guesses(alphas: list[float], limits: list[int], costs: RoundCosts, size=lambda n: n,
                 max_rows: int = 128, drafting: bool = True, margin: float = 1.03, running_ahead: bool = False,
                 at_once: bool = False) -> list[int]:
    return best_plan(alphas, limits, costs, size, max_rows, drafting, margin, running_ahead, at_once)[0]


def best_plan(alphas: list[float], limits: list[int], costs: RoundCosts, size=lambda n: n,
              max_rows: int = 128, drafting: bool = True, margin: float = 1.03, running_ahead: bool = False,
              at_once: bool = False) -> tuple[list[int], float]:
    """How many tokens to guess for each user (0..limits[i]) so that expected tokens per second are highest, and that number;
    all 0: take a plain step.

    User i's j-th guess is kept with probability alphas[i]^j: that is what it adds. A round takes the check of
    users + guesses rows (rounded up by `size`, as CUDA graphs are); with a drafter that costs time (`drafting`), one
    drafter step for each guess of the user with most (at_once: one step for all, Step 109b); and if plain steps are running ahead now, the switch. So: for every
    possible most, take guesses in the order of what they add, and remember the best point. Numpy, because it runs before
    every round: 32 users took 1.7 ms in plain Python, a quarter of a step (Step 108)."""
    B, K = len(alphas), max(limits, default=0)
    users = size(B)
    if users not in costs.plain or K <= 0 or max_rows <= B:
        return [0] * B, 0.0
    j = np.arange(1, K + 1)[:, None]                                    # row j - 1: everybody's j-th guess
    gains = np.where(j <= np.asarray(limits)[None, :], np.asarray(alphas, dtype=np.float64)[None, :] ** j, -1.0)
    extra = costs.switch_time(users) if running_ahead else 0.0
    best_rate, best = margin * B / costs.plain[users], None
    for depth in (range(1, K + 1) if drafting and not at_once else (K,)):
        flat = gains[:depth].ravel()
        order = np.argsort(-flat, kind="stable")                        # stable: a user's earlier guess comes first
        n = min(int((flat >= 0).sum()), max_rows - B)
        total = np.cumsum(flat[order[:n]])
        who = np.cumsum(order[:n] < B)                                  # users with at least one guess: the drafter's batch
        m = 0
        while m < n:
            rows = size(B + m + 1)
            m = min(rows - B, n)                                        # guesses up to a graph's size are free
            draft = costs.draft_time(size(int(who[m - 1]))) * (1 if at_once else depth) if drafting else 0.0
            rate = (B + total[m - 1]) / (costs.check_time(rows, users) + draft + extra)
            if rate > best_rate:
                best_rate, best = rate, order[:m]
    return ([0] * B if best is None else np.bincount(best % B, minlength=B).tolist()), best_rate
