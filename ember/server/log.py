"""What the server says about each request while it works (Step 130, `log-requests`): one line when it comes, one every ten seconds until it
is done, one when it is done or refused. Numbers only, never a word of anybody's text."""
from __future__ import annotations

import asyncio
import itertools
import sys
import time

EVERY = 10.0                    # seconds between two lines about one long reply


def clean(text: str, most: int = 200) -> str:
    """Text from outside on one line: it may not write lines of its own into the log."""
    text = "".join(c if c.isprintable() else "?" for c in text)
    return text if len(text) <= most else text[:most] + "…"


def many(n: int, what: str) -> str:
    return f"{n:,} {what}{'s' * (n != 1)}"


class RequestLog:
    def __init__(self, on: bool = True):
        self.on = on
        self.numbers = itertools.count(1)

    def say(self, line: str) -> None:
        if self.on:
            print(f"{time.strftime('%H:%M:%S')} {line}", file=sys.stderr, flush=True)

    def start(self, model: str, prompt: int, room: int) -> "Line":
        """room: what a conversation can have here, prompt and reply together."""
        return Line(self, f"#{next(self.numbers)} {model}", prompt, room)

    def refused(self, method: str, path: str, status: int, why: str) -> None:
        self.say(f"refused, {status}: {method} {clean(path, 80)}: {clean(why)}")


class Line:
    """One request's lines."""

    def __init__(self, log: RequestLog, who: str, prompt: int, room: int):
        self.log, self.who, self.ended = log, who, False
        self.prompt, self.timer = prompt, None
        log.say(f"{who}: started, prompt of {many(prompt, 'token')}, room for {room:,}")

    def watch(self, req) -> None:
        """Every ten seconds a line about `req` (scheduler.Request), also while nothing comes out of it: a tool call is sent when it is whole."""
        if self.log.on and not self.ended:
            self.timer = asyncio.get_running_loop().call_later(EVERY, self._tick, req)

    def _tick(self, req) -> None:
        if self.ended:
            return
        written = len(req.seq.history) - self.prompt if req.seq is not None else 0
        self.log.say(f"{self.who}: " + (f"writing, {many(written, 'token')} so far" if written > 0 else "reading the prompt, or waiting for its turn"))
        self.watch(req)

    def changed(self, known: int, at: int) -> None:
        """Said before the prompt is read (report.Reports.changed)."""
        self.log.say(f"{self.who}: the prompt changed at token {at:,}, so about {known:,} known tokens behind it are read again")

    def _end(self) -> None:
        self.ended = True
        if self.timer is not None:
            self.timer.cancel()

    def done(self, r: dict, finish: str) -> None:
        """r: the request's report (ember/server/report.py)."""
        self._end()
        s, p, w = r["seconds"], r["prompt"], r["reply"]
        before = "".join(f", {what} {s[key]:.1f} s" for key, what in (("waited", "waited"), ("woke", "waking the model took")) if s[key] >= 0.5)
        end = {"stop": "", "tool_calls": ", tool call", "length": ", cut: it reached max_tokens or the end of the conversation's room"}.get(finish, f", {finish}")
        self.log.say(f"{self.who}: done in {s['total']:.1f} s{before}, read {many(p['read'], 'token')} in {s['read']:.1f} s ({p['from_cache']:,} from cache), "
                     f"wrote {many(w['tokens'], 'token')}" + (f" at {w['per_second']:.0f} per second" if w["tokens"] > 1 else "") + end)

    def ahead(self, read: int, seconds: float) -> None:
        """Step 137."""
        self.log.say(f"{self.who}: read {many(read, 'token')} ahead for the next message in {seconds:.1f} s")

    def left(self) -> None:
        """The client hung up, or the request failed."""
        if not self.ended:
            self._end()
            self.log.say(f"{self.who}: ended early (the client hung up, or an error above)")
