"""Step 120b: "why was this slow?", for each request.

Where its time went (waited, woke, read, wrote), and if a part of the prompt that was known had to be read again, why. For that the last
prompts are kept as token numbers, in RAM, and compared only among requests with the same API key: what a report says about a prompt, its
sender knew already.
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


class Reports:
    """One model's."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seen: deque[Seen] = deque(maxlen=KEEP)
        self.last: deque[tuple[str, dict]] = deque(maxlen=KEEP)          # (key, report), newest first

    def arrived(self, key: str, prompt: list[int]) -> tuple[Seen, list[Seen]]:
        before = [s for s in self.seen if s.key == key]
        me = Seen(key, np.asarray(prompt, dtype=np.int32))
        self.seen.append(me)
        return me, before

    def why_read(self, prompt: np.ndarray, cached: int, before: list[Seen], unloaded: bool, enabled: bool, no_state: int = 0) -> str | None:
        """Why tokens that this key had sent before were read again; None: nothing worth a sentence."""
        if len(prompt) - cached < WORTH or not before:
            return None
        lengths = [common(s.tokens, prompt) for s in before]
        n = max(lengths)
        like = [s for s, m in zip(before, lengths) if m == n]
        forgotten = min(n, len(prompt) - 1) - cached
        if forgotten >= max(WORTH, BLOCK_SIZE):
            again = f"{forgotten:,} tokens that were known had to be read again: "
            if not enabled:
                return again + "the server keeps no finished conversations (prefix-cache-mb: 0)"
            if unloaded:
                return again + "the model had been unloaded, and its conversations with it"
            if not any(s.done for s in like):
                return again + "another request was still reading the same text"
            if no_state >= min(WORTH, forgotten):
                return again + f"this kind of model can only go on from a place where its state was saved; the last one before the change was at token {cached:,}"
            return again + "there was no room to keep them. A larger --prefix-cache-mb, --kv-cache-mb or --kv-ram-mb keeps more"
        # the start is the same up to n; is what follows the old text behind a change?
        moved = max(goes_on(s.tokens[n:], prompt[n:]) for s in like[-4:])
        if moved >= WORTH:
            text = self.tokenizer.decode(prompt[max(0, n - 6):n + 10].tolist()).replace("\n", " ").strip()
            return (f"about {moved:,} tokens that were known had to be read again: the prompt changed at token {n:,} of {len(prompt):,}, and what comes "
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
            report["read_again"] = why
        if problem:
            report["tool_call_error"] = problem
        self.last.appendleft((me.key, report))
        return report

    def slow(self, report: dict) -> str | None:
        """A line for the server's own output, without anybody's text."""
        s, parts = report["seconds"], []
        why = report.get("read_again", "").split(" The place, in this prompt")[0]
        if why and report["prompt"]["read"] >= SLOW_AGAIN:
            parts.append(why)
        if "stepped_back" in report:
            parts.append(f"made room for other requests {report['stepped_back']} times. A larger --kv-cache-mb avoids that")
        if s["waited"] >= SLOW_WAIT:
            parts.append(f"waited {s['waited']:.1f} s for other requests")
        return f"{report['id']}: " + "; ".join(parts) if parts else None
