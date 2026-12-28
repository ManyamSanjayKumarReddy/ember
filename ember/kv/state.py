"""The running state of a hybrid model (Qwen3.5 to 3.8, Step 123).

Three of four layers of these models keep no key and value per token. They keep one matrix per head that every token changes,
and the last three inputs of a small convolution. This costs the same after 100 tokens and after 100,000, but it cannot be cut
back: to go on from position n, one needs the state as it was at n. So a state is copied at places a later request may start from.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from ..model.config import ModelConfig

BLOCK_SIZE = 16     # as in ember/kv/blocks.py


class RunState:
    """S: [linear layers, value heads, key dim, value dim], float32. conv: [linear layers, kernel - 1, channels].
    length: how many tokens it has seen; -1 while a step is changing it (a step that failed leaves a state nobody may use)."""

    def __init__(self, S: torch.Tensor, conv: torch.Tensor, length: int = 0, slot: int | None = None):
        """slot: its place in a StatePool, whose memory S and conv are then."""
        self.S, self.conv, self.length, self.slot = S, conv, length, slot

    @staticmethod
    def shapes(cfg: ModelConfig) -> tuple[tuple[int, ...], tuple[int, ...]]:
        n = cfg.n_layers - cfg.n_kv_layers
        return ((n, cfg.linear_v_heads, cfg.linear_k_dim, cfg.linear_v_dim), (n, cfg.linear_conv - 1, cfg.linear_channels))

    @classmethod
    def empty(cls, cfg: ModelConfig, dtype: torch.dtype, device) -> "RunState":
        s, c = cls.shapes(cfg)
        return cls(torch.zeros(s, dtype=torch.float32, device=device), torch.zeros(c, dtype=dtype, device=device))

    @property
    def nbytes(self) -> int:
        return self.S.nbytes + self.conv.nbytes

    def copy(self, device=None) -> "RunState":
        if self.length < 0:
            raise ValueError("this running state is from a step that failed")
        to = (lambda t: t.clone()) if device is None or torch.device(device) == self.S.device else (lambda t: t.to(device))
        return RunState(to(self.S), to(self.conv), self.length)

    @torch.inference_mode()
    def load(self, saved: "RunState") -> None:
        """Become a copy of a saved state. On a GPU without waiting: steps launched later run after the copy."""
        self.S.copy_(saved.S, non_blocking=True)
        self.conv.copy_(saved.conv, non_blocking=True)
        self.length = saved.length

    @torch.inference_mode()
    def reset(self) -> None:
        self.S.zero_()
        self.conv.zero_()
        self.length = 0



class StatePool:
    """The running states of the requests at work, on a GPU: S [slots, layers, ...] and conv, at addresses that never change, so that a
    recorded step finds them. The last slot belongs to nobody: rows that only fill a recorded step up write there."""

    def __init__(self, cfg: ModelConfig, slots: int, dtype: torch.dtype, device, arena=None):
        s, c = RunState.shapes(cfg)
        empty = arena.empty if arena is not None else lambda shape, d: torch.empty(shape, dtype=d, device=device)
        self.S, self.conv = empty((slots + 1, *s), torch.float32), empty((slots + 1, *c), dtype)
        self.slots = self.spare = slots
        self.free = list(range(slots - 1, -1, -1))

    def take(self) -> RunState:
        if not self.free:
            raise RuntimeError(f"all {self.slots} running states are in use")
        i = self.free.pop()
        state = RunState(self.S[i], self.conv[i], slot=i)
        state.reset()
        return state

    def give_back(self, state: RunState) -> None:
        self.free.append(state.slot)
        state.slot, state.length = None, -1


class SavedStates:
    """Copies of running states, each belonging to one exact text (Step 123).

    A text is named like the KV blocks are: the fingerprint of its full blocks, and the tokens after them. A saved state is of use only
    together with the keys and values of that text, which the block pool (or the KV store in RAM) holds. They lie in ordinary RAM: a
    request needs one at its start, and copying one takes milliseconds.

    No room: first go states whose keys and values are gone, then the `spent` ones (a later state of the same conversation has taken
    their place), then the ones not used for the longest time. So a long conversation does not push out another one's only state."""

    def __init__(self, max_bytes: int, alive, pin: bool = False):
        """pin: for states on a GPU; pinned RAM, which is used again and again since pinning takes long."""
        # alive(fingerprint): does anybody still hold the keys and values up to there?
        self.pin, self.spares = pin, []
        self.max_bytes, self.alive = max_bytes, alive
        self.kept: OrderedDict[tuple[bytes, tuple[int, ...]], RunState] = OrderedDict()     # oldest use first
        self.tails: dict[bytes, set[tuple[int, ...]]] = {}
        self.spent: set = set()
        self.saves = 0

    def nbytes(self) -> int:
        return sum(s.nbytes for s in self.kept.values())

    def find(self, tokens: list[int], digests: list[bytes], most: int) -> list[tuple[bytes, tuple[int, ...]]]:
        """The names of all states on this text's way, at most `most` tokens long; the longest first."""
        out = []
        for i in range(len(digests), -1, -1):
            parent = digests[i - 1] if i else b""
            for tail in sorted(self.tails.get(parent, ()), key=len, reverse=True):
                at = i * BLOCK_SIZE
                if 0 < at + len(tail) <= most and tuple(tokens[at:at + len(tail)]) == tail:
                    out.append((parent, tail))
        return out

    def use(self, name) -> RunState:
        self.kept.move_to_end(name)
        self.spent.discard(name)
        return self.kept[name]

    def save(self, name, state: RunState) -> bool:
        """False: there is no room for even one."""
        if name in self.kept:
            self.use(name)
            return True
        if state.nbytes > self.max_bytes:
            return False
        while self.nbytes() + state.nbytes > self.max_bytes:
            self._drop(next((n for n in self.kept if n[0] and not self.alive(n[0])), None)
                       or next((n for n in self.kept if n in self.spent), None) or next(iter(self.kept)))
        if self.pin:
            to = self.spares.pop() if self.spares else RunState(*(torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for t in (state.S, state.conv)))
            to.load(state)                      # the GPU writes it when the steps launched so far are done
        else:
            to = state.copy()
        self.kept[name] = to
        self.tails.setdefault(name[0], set()).add(name[1])
        self.saves += 1
        return True

    def _drop(self, name) -> None:
        gone = self.kept.pop(name)
        if self.pin:
            self.spares.append(gone)            # (copies into and out of it run in the order they were asked for)
        self.spent.discard(name)
        self.tails[name[0]].discard(name[1])
        if not self.tails[name[0]]:
            del self.tails[name[0]]

    def clear(self) -> None:
        self.kept.clear()
        self.spares.clear()
        self.tails.clear()
        self.spent.clear()


def places(prompt: list[int], turn: int | None, tool_result: int | None, user: int | None) -> list[int]:
    """Where a chat's state is worth saving while its prompt is read (positions; the state after the tokens before them).

    turn: the token that opens a message; tool_result: the one that opens a tool's result; user: the first token of the word "user".
    - after the first message: the instructions and tools, which other conversations of the same agent share;
    - after the last thing the person wrote: these models' templates take the thinking out of older replies as soon as the person writes
      again, so the next text differs from this one right after that place;
    - before the reply: clients that do not send the thinking back differ there.
    The end of the reply is saved too, when it is known. Without messages: the last full block."""
    at = [i for i, t in enumerate(prompt) if t == turn] if turn is not None else []
    if len(at) < 2:
        n = (len(prompt) - 1) // BLOCK_SIZE * BLOCK_SIZE
        return [n] if n else []
    asked = [b for a, b in zip(at, at[1:]) if prompt[a + 1] == user and tool_result not in prompt[a:min(a + 5, b)]]
    return sorted({at[1], at[-1], *asked[-1:]})
