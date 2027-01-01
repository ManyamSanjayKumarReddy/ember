"""Step 137: read ahead while the user types.

gpt-oss and Qwen3 leave the thinking of earlier turns out of the next prompt, so what stands behind it has other tokens before it and must be read
again. What that will be is known as soon as the reply ends: the same conversation, rendered by the model's template as if the user had written
again, up to the place where the user's text goes. The server reads it while it has nothing else to do; a real request stops that.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .report import WORTH, Seen, common

KEEP = 8                # conversations that wait for it
TOO_OLD = 600.0         # seconds; nobody is typing any more


@dataclass(eq=False)
class Ahead:
    host: object                                # hosting.lifecycle.ModelHost
    key: str                                    # whose conversation (report.Seen)
    history: list[int]                          # what the cache has of it
    build: Callable[[], list[int] | None]       # how the next prompt begins; called when there is time
    line: object                                # log.Line
    prompt: list[int] | None = None
    seq: object = None                          # while it is read
    read: int = 0
    seconds: float = 0.0
    since: float = field(default_factory=time.perf_counter)

    def worth(self) -> bool:
        """Is there still something to read for it?"""
        if self.host.state != "active" or not self.host.engine.prefix_cache.enabled or time.perf_counter() - self.since > TOO_OLD:
            return False
        if self.prompt is None:
            self.prompt = self.build() or []
        new = np.asarray(self.prompt, dtype=np.int32)
        if len(new) - common(np.asarray(self.history, dtype=np.int32), new) < WORTH:
            return False
        return all(common(s.tokens, new) < len(new) for s in list(self.host.reports.seen))       # else the user's message is here already

    def stopped(self) -> None:
        """It is off the engine: done, or a request came. What was read is in the cache."""
        seq, self.seq = self.seq, None
        self.read += max(0, seq.computed - seq.stats.cached_tokens)
        self.host.metrics.ahead_tokens += max(0, seq.computed - seq.stats.cached_tokens)
        self.seconds += time.perf_counter() - seq.t_arrival
        if seq.computed:
            self.host.reports.seen.append(Seen(self.key, np.asarray(self.prompt[:seq.computed], dtype=np.int32), True))
        if seq.done and self.read >= WORTH:
            self.line.ahead(self.read, self.seconds)
