"""The servers of this machine's user (BUILD_LOG Step 131): `ember serve -d`, `ember ps`, `ember logs`, `ember restart`, `ember stop`.

Every `ember serve` leaves a small file while it runs, ~/.local/state/ember/run/PORT.json; there is no service in between. One in the
background writes into ~/.local/state/ember/logs/PORT.log.
"""
from __future__ import annotations

import errno
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from ..loading.hub import ModelError

BACKGROUND = "EMBER_BACKGROUND"             # set for the process that `serve -d` starts


def state_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "ember"


def log_path(port: int) -> Path:
    return state_dir() / "logs" / f"{port}.log"


def key_path(port: int) -> Path:
    return state_dir() / "keys" / f"{port}.key"


def key_path_of(url: str) -> Path:
    """The key of a server elsewhere, typed in once for `ember connect`. By the whole address: it is never sent to another one."""
    return state_dir() / "keys" / (re.sub(r"[^A-Za-z0-9.-]+", "_", url) + ".key")


def write_private(path: Path, text: str) -> None:
    """Whole or not at all, and only for this user."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    new = path.with_name(f".{path.name}.{os.getpid()}")
    with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(text)
    new.replace(path)


def born(pid: int) -> str | None:
    """When a process started, in the kernel's ticks: with it a number that was given out again is not taken for the old process."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except OSError:
        return None
    return None if fields[0] in ("Z", "X") else fields[19]


def same_name(model: str) -> str:
    """One name for one model: a folder or a file by its whole path, a name from the Hub as it is."""
    path = Path(model).expanduser()
    return str(path.resolve()) if path.exists() else model


# ------------------------------------------------------------------------------------------------ the server's side
class Note:
    """This process's file. If it cannot be written, the server runs all the same."""

    def __init__(self, host: str, port: int, models: list[str], specs: list[str] = [], key: bool = False):
        here = "localhost" if host in ("0.0.0.0", "127.0.0.1", "::", "::1", "") else f"[{host}]" if ":" in host else host
        self.path = state_dir() / "run" / f"{port}.json"
        self.what = {"pid": os.getpid(), "born": born(os.getpid()), "port": port, "url": f"http://{here}:{port}", "models": models,
                     "since": time.time(), "ready": False, "background": BACKGROUND in os.environ,
                     "specs": [same_name(s) for s in specs], "key": key}

    def write(self, **more) -> None:
        self.what.update(more)
        try:
            write_private(self.path, json.dumps(self.what))
        except OSError as e:
            print(f"note: `ember ps` will not know this server: {self.path}: {e.strerror}", file=sys.stderr)

    def remove(self) -> None:
        try:
            if json.loads(self.path.read_text())["pid"] == os.getpid():
                self.path.unlink()
        except (OSError, ValueError, KeyError):
            pass


def keep_key(port: int, key: str | None) -> None:
    """The settings file's key, for `ember connect` and `ember chat` of the same user; without one, an old one goes away."""
    try:
        if key:
            write_private(key_path(port), key)
        else:
            key_path(port).unlink(missing_ok=True)
    except OSError:
        pass


def check_port(host: str, port: int) -> None:
    """Before minutes of loading, not after."""
    try:
        family, kind, proto, _, address = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
        with socket.socket(family, kind, proto) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(address)
    except socket.gaierror:
        raise ModelError(f"there is no address {host!r} on this machine; host is 127.0.0.1, or 0.0.0.0 to let other machines in") from None
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            r = next((r for r in running() if r["port"] == port), None)
            raise ModelError(f"port {port} is taken" + (f": Ember already serves {', '.join(r['models'])} there. To put this in its place, first `ember stop {port}` "
                                                        f"(with a settings file in one step: `ember restart {port} --config FILE`). Or" if r else
                                                        " by another program;") + f" take another one: --port {port + 1}") from None
        raise ModelError(f"cannot listen on {host}, port {port}: {e.strerror}" + ("; ports below 1024 need root" if e.errno == errno.EACCES else "")) from None


# ------------------------------------------------------------------------------------------------ the other commands' side
def running() -> list[dict]:
    out = []
    for path in sorted((state_dir() / "run").glob("*.json")):
        try:
            r = json.loads(path.read_text())
            alive = r["born"] is not None and born(r["pid"]) == r["born"]
        except (OSError, ValueError, KeyError):
            continue
        if alive:
            out.append(r)
        else:
            path.unlink(missing_ok=True)                    # it was killed
    return sorted(out, key=lambda r: r["port"])


def pick(port: int | None, what: str) -> dict:
    """The one that is meant."""
    all_ = running()
    if port is not None:
        r = next((r for r in all_ if r["port"] == port), None)
        if r is None:
            raise ModelError(f"no Ember runs on port {port}" + (f"; there is one on {', '.join(str(r['port']) for r in all_)}" if all_ else ""))
        return r
    if not all_:
        raise ModelError("no Ember is running. Start one: ember serve MODEL -d")
    if len(all_) > 1:
        raise ModelError("several are running; say which: " + ", ".join(f"ember {what} {r['port']}" for r in all_))
    return all_[0]


def not_twice(specs: list[str], config: str | None) -> None:
    """Step 133: a second copy of a model that runs already takes the memory again, or lands on the slow CPU. Nobody means that."""
    for r in running():
        for spec in specs:
            if same_name(spec) in r.get("specs", r["models"]):
                port = r["port"]
                raise ModelError(f"{spec} {'runs already' if r['ready'] else 'is starting already'}, at {r['url']}. It was not loaded again.\n"
                                 "  Use it:          ember chat, or for an agent: ember connect\n"
                                 + (f"  New settings:    ember restart {port} --config {config}\n" if config else
                                    f"  New settings:    ember stop {port}, then this command again\n") +
                                 "  A second copy:   this command with --device cuda (or cpu) and another --port")


def how(r: dict) -> tuple[list[str], str, dict[str, str]]:
    """(arguments, folder, environment) a server was started with. From the kernel: then it needs no copy, which would hold the key."""
    proc = Path(f"/proc/{r['pid']}")
    try:
        argv = [os.fsdecode(a) for a in (proc / "cmdline").read_bytes().split(b"\0")[:-1]]
        env = dict(os.fsdecode(e).partition("=")[::2] for e in (proc / "environ").read_bytes().split(b"\0") if b"=" in e)
        folder = os.readlink(proc / "cwd")
        argv = argv[argv.index("serve"):]
    except (OSError, ValueError):
        raise ModelError(f"cannot see how the server on port {r['port']} was started. Stop it with `ember stop {r['port']}` and start it by hand") from None
    if not os.path.isdir(folder):
        raise ModelError(f"the folder that the server on port {r['port']} was started in is gone: {folder.removesuffix(' (deleted)')}. "
                         f"Stop it with `ember stop {r['port']}` and start it by hand")
    env.pop(BACKGROUND, None)
    return argv, folder, env


def ago(seconds: float) -> str:
    s = int(seconds)
    return f"{s} s" if s < 90 else f"{s // 60} min" if s < 5400 else f"{s / 3600:.0f} h" if s < 172800 else f"{s // 86400} days"


def ps() -> None:
    rows = [("PORT", "STATUS", "UP", "PID", "MODEL")]
    for r in running():
        rows.append((str(r["port"]), ("ready" if r["ready"] else "starting") + ("" if r["background"] else ", in a terminal"),
                     ago(time.time() - r["since"]), str(r["pid"]), ", ".join(r["models"])))
    if len(rows) == 1:
        return print("No Ember is running. Start one: ember serve MODEL -d")
    wide = [max(len(row[i]) for row in rows) for i in range(4)]
    for row in rows:
        print("   ".join(c.ljust(w) for c, w in zip(row, wide)) + "   " + row[4])


def stop(port: int | None = None, every: bool = False, patience: float = 20.0) -> None:
    which = running() if every else [pick(port, "stop")]
    if not which:
        print("No Ember is running.")
    for r in which:
        _signal(r, signal.SIGTERM)
        end = time.monotonic() + patience
        while born(r["pid"]) == r["born"] and time.monotonic() < end:
            time.sleep(0.1)
        if born(r["pid"]) == r["born"]:
            _signal(r, signal.SIGKILL)
            time.sleep(0.5)
        (state_dir() / "run" / f"{r['port']}.json").unlink(missing_ok=True)
        print(f"Stopped {', '.join(r['models'])} (port {r['port']})", flush=True)


def _signal(r: dict, what: int) -> None:
    try:
        if born(r["pid"]) == r["born"]:
            os.kill(r["pid"], what)
    except ProcessLookupError:
        pass


def tail(path: Path, lines: int) -> tuple[str, int]:
    """The last lines, and where the file ended."""
    with open(path, "rb") as f:
        end = f.seek(0, os.SEEK_END)
        f.seek(max(0, end - 400 * lines))
        data = f.read(end)
        end = f.tell()
    return "".join(data.decode(errors="replace").splitlines(True)[-lines:]) if lines else "", end


def logs(port: int | None = None, follow: bool = False, lines: int = 50) -> None:
    all_ = [r for r in running() if r["background"]]
    if port is None:
        if len(all_) > 1:
            port = pick(None, "logs")["port"]
        elif all_:
            port = all_[0]["port"]
        else:                                               # the newest one: why did it stop?
            old = sorted((state_dir() / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
            if not old:
                raise ModelError("there is no log: only servers started with `ember serve -d` have one, the others write into their own terminal")
            port = int(old[-1].stem)
    path = log_path(port)
    r = next((r for r in running() if r["port"] == port), None)
    if r and not r["background"]:
        raise ModelError(f"the server on port {port} writes into the terminal it was started in; `ember serve -d` keeps a log")
    if not path.exists():
        raise ModelError(f"there is no log for port {port}")
    text, at = tail(path, lines)
    sys.stdout.write(text)
    sys.stdout.flush()
    if not follow:
        return
    try:
        while True:
            alive = r is not None and born(r["pid"]) == r["born"]
            at = _more(path, at, sys.stdout)
            if not alive:
                return print("(this server has stopped)", file=sys.stderr)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()


def totals(port: int | None = None) -> None:
    """Step 134: what the requests cost since the server started, and the most expensive ones. With keys: those of the key found here."""
    from .connect import ask, open_door
    url = pick(port, "logs --totals")["url"]
    print(tell(ask(url, "/v1/requests", open_door(url)[1])))


def tell(d: dict) -> str:
    """`GET /v1/requests` in words. The place of a change in the prompt has the user's text: left out, as in the log."""
    t = d["totals"]
    if not t["requests"]:
        return "No request is done yet."
    p, s = t["prompt"], t["seconds"]
    out = [f"{t['requests']:,} request{'s' * (t['requests'] != 1)} since the start",
           f"  prompts   {p['tokens']:,} tokens, {p['from_cache']:,} from cache ({p['from_cache'] / max(1, p['tokens']):.0%}), {p['read']:,} read in {s['read']:.1f} s",
           f"  replies   {t['reply']['tokens']:,} tokens in {s['wrote']:.1f} s"]
    if p["read_again"]:
        out.append(f"  again     {p['read_again']:,} of the tokens that were read were known already ({p['read_again'] / max(1, p['read']):.0%})")
    out.append("The most expensive:")
    for r in d["most_expensive"]:
        rs = r["seconds"]
        out.append(f"  {time.strftime('%H:%M:%S', time.localtime(r['time']))}  {rs['read'] + rs['wrote']:.1f} s: read {r['prompt']['read']:,} of {r['prompt']['tokens']:,} "
                   f"tokens in {rs['read']:.1f} s, wrote {r['reply']['tokens']:,} in {rs['wrote']:.1f} s")
        if "read_again" in r:
            out.append(f"            {r['read_again'].split(' The place, in this prompt')[0]}")
    return "\n".join(out)


def _more(path: Path, at: int, out, but: str | None = None) -> int:
    with open(path, "rb") as f:
        f.seek(at)
        data = f.read()
    if data:
        text = data.decode(errors="replace")
        out.write("".join(line for line in text.splitlines(True) if not (but and line.startswith(but))))
        out.flush()
    return at + len(data)


def start(argv: list[str], port: int, env: dict[str, str]) -> dict | None:
    """The same command once more, without a terminal. Shows its log until it is ready and returns its note; None: the user did not wait."""
    path = log_path(port)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        path.replace(path.with_suffix(".log.1"))
    log = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    # The command itself, not `python -m ember`: that would take a folder called ember in the user's project for the package.
    me = [sys.argv[0]] if os.path.basename(sys.argv[0]) == "ember" else ["-m", "ember.cli.main"]
    child = subprocess.Popen([sys.executable, *me, *argv], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             env={**env, BACKGROUND: "1", "PYTHONUNBUFFERED": "1"})
    os.close(log)
    at = 0
    try:
        while True:
            done = child.poll()
            at = _more(path, at, sys.stderr, but="Ready: ")          # that one is for the log; the caller shows more
            if done is not None:
                raise ModelError(f"it did not start (exit code {done}). The lines above are in {path}")
            r = next((r for r in running() if r["pid"] == child.pid), None)
            if r and r["ready"]:
                _more(path, at, sys.stderr, but="Ready: ")
                return r
            time.sleep(0.1)
    except KeyboardInterrupt:
        print(f"\nIt goes on starting in the background. See it: ember logs {port} -f   Stop it: ember stop {port}", file=sys.stderr)
        return None


def is_local(url: str) -> int | None:
    """The port, if the address is this machine."""
    from urllib.parse import urlsplit
    u = urlsplit(url)
    return (u.port or 80) if u.hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or any(r["url"] == url for r in running()) else None


def find_url(url: str | None) -> str:
    """Given, or the one that runs here, or the usual one (in Docker, `ember ps` does not see it)."""
    if url:
        return url.rstrip("/").removesuffix("/v1")
    ready = [r for r in running() if r["ready"]]
    if len(ready) > 1:
        raise ModelError(f"several servers are running; say which: {', '.join('--url ' + r['url'] for r in ready)}")
    return ready[0]["url"] if ready else "http://localhost:8000"


def keys_for(url: str) -> list[tuple[str, str]]:
    """(the key, how OpenCode's settings name it) that may open this server: the user's own first, then what the server left, then what was typed in."""
    out = []
    own = os.environ.get("EMBER_API_KEY", "").split(",")[0].strip()
    if own:
        out.append((own, "{env:EMBER_API_KEY}"))
    port = is_local(url)
    if port is not None:
        try:
            out.append((key_path(port).read_text().strip(), "{file:%s}" % key_path(port)))
        except OSError:
            pass
    try:
        out.append((key_path_of(url).read_text().strip(), "{file:%s}" % key_path_of(url)))
    except OSError:
        pass
    return out
