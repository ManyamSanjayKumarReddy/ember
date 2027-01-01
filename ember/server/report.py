"""Step 120b: "why was this slow?", for each request.

Where its time went (waited, woke, read, wrote), and if a part of the prompt that was known had to be read again, why. For that the last
prompts are kept as token numbers, in RAM, and compared only among requests with the same API key: what a report says about a prompt, its
sender knew already.

Step 134: a changed prompt is found when it arrives, before it is read; and each key has totals and its most expensive requests.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..kv.blocks import BLOCK_SIZE

KEEP = 64               # prompts remembered per model
WORTH = 256             # tokens read again below this are not worth a sentence
SLOW_AGAIN = 1024       # ... from this on, or after waiting so many seconds, the server prints the report as well
SLOW_WAIT = 5.0
COSTLY = 3              # the most expensive requests kept for each key


@dataclass(eq=False)
class Seen:
    key: str
    tokens: np.ndarray                  # the prompt; when the request is done also its reply
    done: bool = False


def common(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    differ = np.flatnonzero(a[:n] != b[:n])
    return int(differ[0]) if len(differ) else n


def goes_on(old: np.ndarray, new: np.ndarray) -> int:
    """How much of `old`'s rest is in `new`'s rest too, in tokens: many: the same text with a change in front; few: another text."""
    k = 8
    if len(old) < k or len(new) < k:
        return 0
    pieces = {p.tobytes() for p in np.lib.stride_tricks.sliding_window_view(new, k)}
    parts = [old[i:i + k].tobytes() in pieces for i in range(0, len(old) - k + 1, k)]
    return k * sum(parts) if 2 * sum(parts) >= len(parts) else 0


def work(report: dict) -> float:
    """What a request cost the GPU, in seconds: waiting costs it nothing."""
    return report["seconds"]["read"] + report["seconds"]["wrote"]


class Totals:
    """One key's, since the server started."""

    def __init__(self):
        self.requests = self.tokens = self.from_cache = self.again = self.reply = 0
        self.read = self.wrote = self.waited = self.woke = 0.0
        self.costly: list[dict] = []                # reports, the most expensive first

    def add(self, report: dict, again: int) -> None:
        """again: how many of the tokens that were read were known."""
        s, p = report["seconds"], report["prompt"]
        self.requests += 1
        self.tokens += p["tokens"]
        self.from_cache += p["from_cache"]
        self.again += again
        self.reply += report["reply"]["tokens"]
        self.read += s["read"]
        self.wrote += s["wrote"]
        self.waited += s["waited"]
        self.woke += s["woke"]
        self.costly = most_costly([*self.costly, report])

    def __add__(self, other: "Totals") -> "Totals":
        out = Totals()
        for name, value in vars(self).items():
            setattr(out, name, value + getattr(other, name))
        out.costly = most_costly(out.costly)
        return out

    def show(self) -> dict:
        return {"requests": self.requests,
                "seconds": {"waited": round(self.waited, 1), "woke": round(self.woke, 1), "read": round(self.read, 1), "wrote": round(self.wrote, 1)},
                "prompt": {"tokens": self.tokens, "from_cache": self.from_cache, "read": self.tokens - self.from_cache, "read_again": self.again},
                "reply": {"tokens": self.reply}}


def most_costly(reports: list[dict]) -> list[dict]:
    return sorted(reports, key=work, reverse=True)[:COSTLY]


class Reports:
    """One model's."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seen: deque[Seen] = deque(maxlen=KEEP)
        self.last: deque[tuple[str, dict]] = deque(maxlen=KEEP)          # (key, report), newest first
        self.totals: dict[str, Totals] = {}

    def arrived(self, key: str, prompt: list[int]) -> tuple[Seen, list[Seen]]:
        before = [s for s in list(self.seen) if s.key == key]        # (the worker adds what it read ahead, Step 137)
        me = Seen(key, np.asarray(prompt, dtype=np.int32))
        self.seen.append(me)
        return me, before

    def moved(self, prompt: np.ndarray, before: list[Seen], worth: int = WORTH) -> tuple[int, int] | None:
        """(how much of `prompt` is known but stands behind a change, where the change is), in tokens. That part cannot come from the cache,
        so this is certain before the prompt is read. None: less than `worth`."""
        lengths = [common(s.tokens, prompt) for s in before]
        n = max(lengths, default=0)
        rest = [s.tokens[n:] for s, m in zip(before, lengths) if m == n][-4:] if len(prompt) - n >= worth else []
        known = max((goes_on(old, prompt[n:]) for old in rest if len(old) >= worth), default=0)
        return (known, n) if known >= worth else None

    def changed(self, me: Seen, before: list[Seen]) -> tuple[int, int] | None:
        """`moved` for a prompt that just arrived, if it is much."""
        return self.moved(me.tokens, before, SLOW_AGAIN)

    def why_read(self, prompt: np.ndarray, cached: int, before: list[Seen], unloaded: bool, enabled: bool, no_state: int = 0) -> tuple[int, str] | None:
        """How many tokens that this key had sent before were read again, and why; None: nothing worth a sentence."""
        if len(prompt) - cached < WORTH or not before:
            return None
        lengths = [common(s.tokens, prompt) for s in before]
        n = max(lengths)
        like = [s for s, m in zip(before, lengths) if m == n]
        forgotten = min(n, len(prompt) - 1) - cached
        if forgotten >= max(WORTH, BLOCK_SIZE):
            if not enabled:
                why = "the server keeps no finished conversations (prefix-cache-mb: 0)"
            elif unloaded:
                why = "the model had been unloaded, and its conversations with it"
            elif not any(s.done for s in like):
                why = "another request was still reading the same text"
            elif no_state >= min(WORTH, forgotten):
                why = f"this kind of model can only go on from a place where its state was saved; the last one before the change was at token {cached:,}"
            else:
                why = "there was no room to keep them. A larger --prefix-cache-mb, --kv-cache-mb or --kv-ram-mb keeps more"
            return forgotten, f"{forgotten:,} tokens that were known had to be read again: {why}"
        # the start is the same up to n; is what follows the old text behind a change?
        moved = self.moved(prompt, like)
        if moved:
            text = self.tokenizer.decode(prompt[max(0, n - 6):n + 10].tolist()).replace("\n", " ").strip()
            return moved[0], (f"about {moved[0]:,} tokens that were known had to be read again: the prompt changed at token {n:,} of {len(prompt):,}, and what comes "
                              f"after a change counts as new. The place, in this prompt: \"…{text}…\"")
        return None

    def finished(self, rid: str, me: Seen, before: list[Seen], history: list[int], stats, total: float, wake: float | None, found: str,
                 enabled: bool, problem: str | None) -> dict:
        prompt = np.asarray(history[:stats.prompt_tokens], dtype=np.int32)
        me.tokens, me.done = np.asarray(history, dtype=np.int32), True
        read = max(0.0, stats.prefill_seconds - stats.waited_seconds)
        wake = wake or 0.0
        waited = max(0.0, total - stats.decode_seconds - read - wake)
        why = self.why_read(prompt, stats.cached_tokens, before, found == "unloaded", enabled, stats.no_state)
        report = {
            "id": rid, "time": round(time.time(), 1),
            "seconds": {"total": round(total, 3), "waited": round(waited, 3), "woke": round(wake, 3), "read": round(read, 3), "wrote": round(stats.decode_seconds, 3)},
            "prompt": {"tokens": stats.prompt_tokens, "from_cache": stats.cached_tokens, "read": stats.prompt_tokens - stats.cached_tokens},
            "reply": {"tokens": stats.completion_tokens, "per_second": round(stats.decode_tps, 1), "longest_pause": round(stats.longest_pause, 3)},
            "at_once": stats.at_once,
        }
        if stats.stepped_back:
            report["stepped_back"] = stats.stepped_back
        if why:
            report["read_again"] = why[1]
        if problem:
            report["tool_call_error"] = problem
        self.last.appendleft((me.key, report))
        self.totals.setdefault(me.key, Totals()).add(report, why[0] if why else 0)
        return report

    def slow(self, report: dict, said: bool = False) -> str | None:
        """A line for the server's own output, without anybody's text. said: that the prompt changed was said when it came."""
        s, parts = report["seconds"], []
        why = report.get("read_again", "").split(" The place, in this prompt")[0]
        if why and report["prompt"]["read"] >= SLOW_AGAIN and not (said and ": the prompt changed at token" in why):
            parts.append(why)
        if "stepped_back" in report:
            parts.append(f"made room for other requests {report['stepped_back']} times. A larger --kv-cache-mb avoids that")
        if s["waited"] >= SLOW_WAIT:
            parts.append(f"waited {s['waited']:.1f} s for other requests")
        return f"{report['id']}: " + "; ".join(parts) if parts else None
