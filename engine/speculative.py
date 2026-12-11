"""Speculative decoding (BUILD_LOG Stage 6).

A cheap *drafter* guesses k tokens; the target model checks all of them in one
forward pass; we keep the longest correct run plus one token of the target's
own. This file holds the two pieces that don't depend on the engine:

  verify()        the accept/reject rule that makes the output *lossless*
  ngram_propose() a drafter that needs no model: copy what followed the same
                  words earlier in the text ("prompt lookup decoding")
  Acceptance, StepCosts, choose_k()
                  adaptive speculation (Step 30): guess only as many tokens as
                  are expected to pay off, given the recent acceptance rate and
                  the measured cost of drafting and verifying on this machine
"""

from __future__ import annotations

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


def ngram_propose(tokens: list[int], k: int, max_n: int = 4, min_n: int = 2,
                  search_window: int = 4096) -> list[int]:
    """Guess the next k tokens by finding the last n tokens earlier in the text.

    E.g. if the text ends with "... def foo(x" and "def foo(x" appeared before,
    followed by "): return x", guess "): return x". Tries the longest n first
    (a longer match is a stronger hint). Returns [] if nothing matches.
    """
    lo = max(0, len(tokens) - search_window)
    for n in range(max_n, min_n - 1, -1):
        if len(tokens) < n + 1:
            continue
        tail = tokens[-n:]
        # Search backwards: the most recent occurrence is usually the best guess.
        for start in range(len(tokens) - n - 1, lo - 1, -1):
            if tokens[start:start + n] == tail:
                follow = tokens[start + n:start + n + k]
                if follow:
                    return follow
    return []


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
        self.hits = prior * prior_weight
        self.trials = prior_weight
        self.decay = decay

    def update(self, n_drafted: int, n_accepted: int) -> None:
        if n_drafted <= 0:
            return
        self.hits = self.hits * self.decay + n_accepted
        self.trials = self.trials * self.decay + n_accepted + (n_accepted < n_drafted)

    @property
    def alpha(self) -> float:
        return self.hits / self.trials


class StepCosts:
    """Measured time of a target forward pass per chunk size (1 = plain decode,
    k+1 = verifying k guesses) and of one draft guess (the drafter's whole time
    per guess, overheads included), as running averages, so the cost model fits
    whatever machine and model pair we run on."""

    def __init__(self, weight: float = 0.2):
        self.target: dict[int, float] = {}
        self.draft: float | None = None
        self.weight = weight

    def _avg(self, old: float | None, new: float) -> float:
        return new if old is None else old + self.weight * (new - old)

    def observe_target(self, n_tokens: int, seconds: float) -> None:
        self.target[n_tokens] = self._avg(self.target.get(n_tokens), seconds)

    def observe_draft(self, seconds: float) -> None:
        self.draft = self._avg(self.draft, seconds)

    def target_time(self, n_tokens: int) -> float | None:
        """Measured time for n tokens; unmeasured sizes are interpolated from the
        nearest measured ones (time grows roughly linearly with n here)."""
        if n_tokens in self.target:
            return self.target[n_tokens]
        known = sorted(self.target)
        if len(known) < 2:
            return None
        lo = max([n for n in known if n < n_tokens], default=known[0])
        hi = min([n for n in known if n > n_tokens], default=known[-1])
        if lo == hi:                       # outside the measured range: extrapolate
            lo, hi = (known[-2], known[-1]) if n_tokens > hi else (known[0], known[1])
        slope = (self.target[hi] - self.target[lo]) / (hi - lo)
        return max(self.target[lo] + slope * (n_tokens - lo), 1e-9)


# Before anything is measured: verifying n tokens ~ 1 + 0.18 (n - 1) decode steps
# (Step 29b, Qwen-1.5B int8 on the i5 laptop).
DEFAULT_VERIFY_SLOPE = 0.18
# and one draft-model guess ~ 0.45 decode steps (Step 30: 41 ms vs 90 ms).


def choose_k(alpha: float, k_max: int, costs: StepCosts, model_draft: bool) -> int:
    """The number of guesses (0..k_max) with the most expected tokens per unit of
    time. 0 means "don't speculate this round, just decode one token".

    cost(k) = k * draft_guess + target(k + 1), all relative to one plain decode
    step (target(1)). The n-gram drafter costs ~0. A model drafter's guess costs
    one draft forward pass plus overheads (k - 1 passes now, plus catching up on
    the last guess and the target's token next round).
    """
    t1 = costs.target_time(1)
    draft = (costs.draft / t1 if (model_draft and costs.draft and t1) else
             (0.45 if model_draft else 0.0))
    best_k, best_rate = 0, 1.0                    # k = 0: 1 token per decode step
    for k in range(1, k_max + 1):
        tv = costs.target_time(k + 1)
        verify_cost = tv / t1 if (tv and t1) else 1.0 + DEFAULT_VERIFY_SLOPE * k
        rate = expected_tokens(alpha, k) / (k * draft + verify_cost)
        if rate > best_rate:
            best_k, best_rate = k, rate
    return best_k
