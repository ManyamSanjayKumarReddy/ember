"""What Ember shows in a terminal while it starts (BUILD_LOG Step 131): its name, one line per step, one bar per download, and what to
do next. In a file or a pipe the same as plain lines."""
from __future__ import annotations

import os
import shutil
import sys
import textwrap
import time
from collections import deque

NAME = ("█▀▀ █▀▄▀█ █▀▀▄ █▀▀ █▀▀▄",
        "█▀▀ █ ▀ █ █▀▀▄ █▀▀ █▀▀▄",
        "▀▀▀ ▀   ▀ ▀▀▀  ▀▀▀ ▀  ▀")
WIDE = 11                                   # columns of the labels


def tty(out=None) -> bool:
    return (out or sys.stderr).isatty() and os.environ.get("TERM") != "dumb"


def paint(text: str, code: str, out=None) -> str:
    return f"\x1b[{code}m{text}\x1b[0m" if tty(out) and "NO_COLOR" not in os.environ else text


def bold(text: str, out=None) -> str:
    return paint(text, "1", out)


def dim(text: str, out=None) -> str:
    return paint(text, "2", out)


def ember(text: str, out=None) -> str:
    return paint(text, "38;5;208", out)         # orange


def say(text: str = "") -> None:
    sys.stdout.flush()                          # what was printed before stands before it
    print(text, file=sys.stderr, flush=True)


def banner(version: str) -> None:
    if tty() and "utf" in (sys.stderr.encoding or "").lower():
        say()
        for i, line in enumerate(NAME):
            say("  " + ember(line) + (dim(f"   {version}") if i == 2 else ""))
        say()
    else:
        say(version)


def step(label: str, text: str) -> None:
    """`  Memory    13.8 GB weights + ...`, folded under itself in a terminal."""
    width = max(40, shutil.get_terminal_size().columns - WIDE - 4) if tty() else 10**6
    lines = textwrap.wrap(text, width, break_on_hyphens=False, break_long_words=False) or [""]
    say(f"  {ember(f'{label:<{WIDE}}')}{lines[0]}")
    for line in lines[1:]:
        say("  " + " " * WIDE + line)


def ready(models: list[str], url: str, note: str = "", *, port: int = 8000, background: bool = False, key: bool = False, agent: bool = True) -> None:
    """The last thing before the requests: what runs, where, and which commands work now."""
    which = "" if port == 8000 else f" {port}"
    rows = [("Chat page", url, ""), ("API", f"{url}/v1", "needs the key: -H \"Authorization: Bearer KEY\"" if key else ""),
            ("Chat here", "ember chat", "")]
    if agent:
        rows.append(("OpenCode", "ember connect opencode", "in your project's folder; then: opencode"))
        rows.append(("Any agent", "ember connect", "address, model and text to copy"))
    rows += [("Servers", "ember ps", "")] + ([("Log", f"ember logs{which} -f", ""), ("Restart", f"ember restart{which}", "after a change in the settings file")] if background else [])
    rows.append(("Stop", f"ember stop{which}", "" if background else "or Ctrl+C here"))
    say()
    say("  " + paint(f"{'Ready':<{WIDE}}", "1;32") + f"{bold(', '.join(models))}{f'  {dim(note)}' if note else ''}")
    say()
    for label, what, more in rows:
        say(f"  {label:<{WIDE}}{bold(what)}" + (dim(f"   {more}") if more else ""))
    if not background:
        say()
        say(dim("  The commands work in any other terminal. To keep this one free: ember serve -d"))
    say()


def size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


class Bar:
    """One line for a whole download. update() is told how much is there; without a terminal it says a line every 15 seconds."""

    def __init__(self, total: int, clock=time.monotonic):
        self.total, self.clock, self.last = max(total, 1), clock, clock()
        self.seen: deque = deque()              # (when, how much) of the last 20 seconds: the speed now, not since the start

    def text(self, have: int) -> str:
        now = self.clock()
        self.seen.append((now, have))
        while now - self.seen[0][0] > 20:
            self.seen.popleft()
        then, had = self.seen[0]
        speed = (have - had) / max(now - then, 1e-3)
        text = f"{size(have)} of {size(self.total)}"
        if speed >= 1e5:                        # the Hub's client writes large pieces at once; between two there is nothing to tell
            left = (self.total - have) / speed
            text += f", {speed / 1e6:.0f} MB/s" + (f", {f'{left / 60:.0f} min' if left >= 90 else f'{left:.0f} s'} left" if left >= 1 else "")
        return text

    def update(self, have: int) -> None:
        have = min(have, self.total)
        if tty():
            full = int(24 * have / self.total)
            say_over(f"  {' ' * WIDE}{ember('━' * full)}{dim('━' * (24 - full))} {have * 100 // self.total:3d}%  {self.text(have)}")
        else:
            text = self.text(have)
            if self.clock() - self.last >= 15:
                self.last = self.clock()
                say(f"  {' ' * WIDE}{text}")

    def end(self) -> None:
        if tty():
            say_over("")


def say_over(line: str) -> None:
    sys.stderr.write(f"\r\x1b[2K{line}")
    sys.stderr.flush()
