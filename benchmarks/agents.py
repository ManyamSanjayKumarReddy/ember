"""How well a server works for coding agents. For any server with an OpenAI-style address; needs only Python, and OpenCode for `tasks`.

    python benchmarks/agents.py tasks http://127.0.0.1:8000 MODEL OUT_DIR [--rounds 3] [--context 65536]
    python benchmarks/agents.py cases http://127.0.0.1:8000 MODEL OUT_DIR --context 65536

`tasks`: OpenCode repairs a small Python project (shop/), adds a feature with a test, and explains the files. Every task starts from a
known state and is checked by our own tests, not by what the agent says. A proxy between OpenCode and the server notes for each
request: prompt tokens, how many of them came from the server's cache (its own `cached_tokens`), time to the first token, errors.
`cases`: four things users report. Two sessions that take turns; a clock at the top of the prompt; a tool call cut off by the token
limit, and the next request after it; a prompt larger than the context.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SHOP = Path(__file__).resolve().parent / "shop"
STEP = 3000                     # prompts from this size on are the agent's own steps, not a title or a summary


class Reply:
    """Reads an answer, streamed or not, as it arrives."""

    def __init__(self, start: float):
        self.start, self.first, self.usage, self.finish, self.error = start, None, {}, None, None
        self.text, self.thinking, self.calls = "", "", {}

    def message(self, d: dict):
        self.text += d.get("content") or ""
        self.thinking += d.get("reasoning_content") or d.get("reasoning") or ""
        for n, c in enumerate(d.get("tool_calls") or []):
            f, got = c.get("function") or {}, self.calls.setdefault(c.get("index", n), {"id": "", "name": "", "arguments": ""})
            got["id"] = c.get("id") or got["id"]
            got["name"] += f.get("name") or ""
            got["arguments"] += f.get("arguments") or ""
        if self.first is None and (self.text or self.thinking or self.calls):
            self.first = time.time() - self.start

    def event(self, o: dict):
        if o.get("error"):
            self.error = o["error"] if isinstance(o["error"], str) else o["error"].get("message") or json.dumps(o["error"])
        self.usage = o.get("usage") or self.usage
        for c in o.get("choices") or []:
            self.message(c.get("delta") or c.get("message") or {})
            self.finish = c.get("finish_reason") or self.finish

    def line(self, raw: bytes):
        if raw.startswith(b"data:") and raw[5:].strip() != b"[DONE]":
            try:
                self.event(json.loads(raw[5:]))
            except ValueError:
                self.error = f"not JSON: {raw[:200]!r}"

    def row(self, status: int) -> dict:
        def fine(a):
            try:
                return isinstance(json.loads(a), dict)
            except ValueError:
                return False
        cached = (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return {"status": status, "prompt": self.usage.get("prompt_tokens"), "cached": cached, "written": self.usage.get("completion_tokens"),
                "first_s": self.first and round(self.first, 3), "total_s": round(time.time() - self.start, 3), "finish": self.finish,
                "calls": [c["name"] for c in self.calls.values()], "bad_calls": [c["arguments"][-200:] for c in self.calls.values() if not fine(c["arguments"])],
                "text": len(self.text), "thinking": len(self.thinking), "error": self.error}


def post(url: str, body: dict, on_line=lambda raw: None, headers=None, on_start=lambda status, headers: None, timeout=900) -> tuple[Reply, int]:
    u = urlsplit(url)
    r = Reply(time.time())
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    c.request("POST", u.path, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    a = c.getresponse()
    on_start(a.status, a.headers)
    if "event-stream" in (a.headers.get("Content-Type") or ""):
        for raw in a:
            r.line(raw)
            on_line(raw)
    else:
        raw = a.read()
        on_line(raw)
        try:
            r.event(json.loads(raw))
        except ValueError:
            r.error = raw[:500].decode(errors="replace")
    c.close()
    return r, a.status


def proxy(target: str, sampling: dict) -> tuple[str, list[dict]]:
    """A server in front of `target` that passes everything on, with `sampling` added, and notes the chat requests."""
    rows: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urlsplit(target)
            c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=60)
            c.request("GET", self.path)
            a = c.getresponse()
            data = a.read()
            self.send_response(a.status)
            self.send_header("Content-Type", a.headers.get("Content-Type") or "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))) | sampling
            if body.get("stream"):
                body["stream_options"] = {"include_usage": True}

            def begin(status, headers):
                self.send_response(status)
                self.send_header("Content-Type", headers.get("Content-Type") or "application/json")
                self.send_header("Connection", "close")
                self.end_headers()

            def pass_on(raw):
                self.wfile.write(raw)
                self.wfile.flush()
            at = time.time()
            try:
                r, status = post(target + self.path, body, pass_on, on_start=begin)
                rows.append({"at": at, **r.row(status)})
            except OSError as e:                                # the agent hung up, or the server went away
                rows.append({"at": at, "status": 0, "error": repr(e)})
            self.close_connection = True

    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_port}", rows


# ------------------------------------------------------------------------------------------------ tasks
RUN = "`python3 test_cart.py`"
TASKS = {
    "fix": f"Run {RUN}. Some tests fail. Find the bugs in cart.py and prices.py and fix them, until all tests pass. Do not change the tests.",
    "feature": f"Add a method `discount(percent)` to Cart in cart.py that lowers the total by that percent (before tax), add a test for it to test_cart.py, and run {RUN}.",
    "explain": "Read all Python files here and write a file NOTES.md that explains in a few sentences what each one does.",
}
REPAIRED = [("cart.py", "self.items[name] = count", "self.items[name] = self.items.get(name, 0) + count"),
            ("cart.py", "if self.items[name] < 0:", "if self.items[name] <= 0:"),
            ("cart.py", "price_of(n) for n, c", "price_of(n) * c for n, c"),
            ("prices.py", "TAX_PERCENT // 10\n", "TAX_PERCENT // 100\n")]
# "lowers the total" can be read in two ways: the cart remembers it, or the method returns the lower total
DISCOUNT = "from cart import Cart\nc = Cart(); c.add('apple', 2); c.add('milk'); assert c.total() == 264; r = c.discount(50); assert 132 in (c.total(), r), (c.total(), r)\n"


def python(work: Path, *args) -> bool:
    try:
        return subprocess.run([sys.executable, *args], cwd=work, capture_output=True, timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def solved(task: str, work: Path) -> bool:
    if task == "explain":
        notes = work / "NOTES.md"
        return notes.exists() and all(f in notes.read_text() for f in ("cart.py", "prices.py", "test_cart.py"))
    has_test = task == "fix" or "discount" in (work / "test_cart.py").read_text()
    own = python(work, "test_cart.py")
    shutil.copy(SHOP / "test_cart.py", work / "original_tests.py")
    return own and has_test and python(work, "original_tests.py") and (task == "fix" or python(work, "-c", DISCOUNT))


def tasks(a):
    url, rows = proxy(a.url, json.loads(a.sampling))
    chosen = {k: v for k, v in TASKS.items() if k in a.only.split(",")}
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="agents_"))             # the agent's projects and not inside `out`: it reads what is around
    home = Path(tempfile.gettempdir()) / "agents_home"          # kept: OpenCode sets up a new home for two minutes, in the middle of the first task
    home.mkdir(exist_ok=True)
    # enabled_providers: without it OpenCode may fall back to its own cloud model and send it what it reads
    config = out / "opencode.json"
    config.write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json", "autoupdate": False, "share": "disabled", "enabled_providers": ["local"],
        "model": f"local/{a.model}", "small_model": f"local/{a.model}",
        "provider": {"local": {"npm": "@ai-sdk/openai-compatible", "name": "Local", "options": {"baseURL": url + "/v1", "apiKey": "none"},
                               "models": {a.model: {"name": a.model, "limit": {"context": a.context, "output": 8192}}}}}}))
    results = []
    for n in range(a.rounds):
        for task, words in chosen.items():
            work = temp / f"{task}{n}"
            shutil.copytree(SHOP, work, ignore=shutil.ignore_patterns("__pycache__"))
            if task != "fix":
                for file, old, new in REPAIRED:
                    text = (work / file).read_text()
                    assert old in text, (file, old)
                    (work / file).write_text(text.replace(old, new))
                assert python(work, "test_cart.py")
            subprocess.run("git init -q . && git add -A && git -c user.name=t -c user.email=t@example.com commit -qm start", shell=True, cwd=work, check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith("XDG_")} | {"PWD": str(work), "OPENCODE_CONFIG": str(config), "HOME": str(home)}
            seen, t = len(rows), time.time()
            with open(out / f"{task}{n}.log", "w") as log:
                p = subprocess.Popen(["opencode", "run", "--auto", "--format", "json", "--model", f"local/{a.model}", words],
                                     cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                try:
                    p.wait(a.limit)
                    over = False
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                    over = True
            took = time.time() - t
            if over:
                time.sleep(2)                                   # the request it was waiting for ends
            mine = rows[seen:]
            (out / f"{task}{n}.diff").write_text(subprocess.run("git add -A; git diff --cached", shell=True, cwd=work, capture_output=True, text=True).stdout)
            if not mine:
                sys.exit(f"{task}: the server saw no request, so this is not a test of it. See {out / f'{task}{n}.log'}")
            steps = [r for r in mine if (r.get("prompt") or 0) >= STEP]
            sent, again = 0, 0
            for before, r in zip(steps, steps[1:]):             # known text: the prompt of the step before
                known = min(before["prompt"], r["prompt"])
                sent += known
                again += max(0, known - (r["cached"] or 0))
            reads = [r["first_s"] for r in steps[1:] if r.get("first_s")]
            results.append({"task": task, "round": n, "solved": solved(task, work), "seconds": round(took, 1), "server_s": round(sum(r.get("total_s", 0) for r in mine), 1), "time_over": over, "requests": len(mine), "steps": len(steps),
                            "prompt": sum(r["prompt"] for r in steps), "known": sent, "read_again": again, "cached_reported": all(r["cached"] is not None for r in steps),
                            "first_token_later_steps_s": reads and round(statistics.median(reads), 3), "slowest_first_token_s": max(reads, default=None),
                            "errors": [r["error"] for r in mine if r.get("error")], "bad_calls": sum(len(r.get("bad_calls") or []) for r in mine), "rows": mine})
            print(json.dumps({k: v for k, v in results[-1].items() if k != "rows"}), flush=True)
            (out / "tasks.json").write_text(json.dumps(results, indent=1))
    shutil.rmtree(temp, ignore_errors=True)
    for task in chosen:
        r = [x for x in results if x["task"] == task]
        print(f"{task}: solved {sum(x['solved'] for x in r)} of {len(r)}, median {statistics.median(x['seconds'] for x in r):.0f} s")
    known = sum(x["known"] for x in results)
    print(f"known tokens read again: {sum(x['read_again'] for x in results):,} of {known:,}")


# ------------------------------------------------------------------------------------------------ cases
WORDS = "order price cart stock store label count total item rate table index query field route parse cache queue block frame".split()
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a text file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]


def filler(seed, lines: int) -> str:
    r = random.Random(repr(seed))
    return "\n".join(f"def {r.choice(WORDS)}_{r.choice(WORDS)}_{i}({r.choice(WORDS)}): return {r.choice(WORDS)} * {r.randrange(1000)}  # {r.choice(WORDS)} {r.choice(WORDS)}" for i in range(lines))


def cases(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {}
    run = str(time.time_ns())

    def ask(messages, stream=True, **more) -> tuple[dict, Reply]:
        body = {"model": a.model, "messages": messages, "stream": stream, "temperature": 0, "max_tokens": 48, **more}
        if stream:
            body["stream_options"] = {"include_usage": True}
        r, status = post(a.url + "/v1/chat/completions", body)
        return r.row(status), r

    def note(name, row):
        result.setdefault(name, []).append(row)
        print(name, json.dumps({k: v for k, v in row.items() if v not in (None, [], "")}), flush=True)
        (out / "cases.json").write_text(json.dumps(result, indent=1))

    def talk(name, sessions: int, turns: int, clock=False):
        chats = [[{"role": "system", "content": f"You are helper {s} of run {run}{name}.\nThe project:\n{filler((run, name, s), a.lines)}"},
                  {"role": "user", "content": "What does the first function do? One short sentence."}] for s in range(sessions)]
        last: dict = {}
        for turn in range(turns):
            for s, chat in enumerate(chats):
                if clock:
                    top = re.sub(r"^Time: .*\n", "", chat[0]["content"])
                    chat[0]["content"] = f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n{top}"
                    time.sleep(1.1)
                row, r = ask(chat)
                row |= {"session": s, "turn": turn}
                if s in last and row["prompt"]:
                    row["read_again"] = max(0, min(last[s], row["prompt"]) - (row["cached"] or 0))
                note(name, row)
                last[s] = row["prompt"] or 0
                chat += [{"role": "assistant", "content": r.text or "It returns a number."},
                         {"role": "user", "content": f"Here is more code:\n{filler((name, s, turn), 12)}\nAnd what does its last function do? One short sentence."}]
    talk("two sessions", 2, a.turns)
    talk("clock on top", 1, a.turns, clock=True)

    want = [{"role": "user", "content": f"Run {run}. Use write_file to write numbers.txt with the numbers 1 to 80 as English words, one per line. Call the tool at once."}]
    whole, _ = ask(want, tools=TOOLS, max_tokens=3000)
    note("tool call, whole", whole)
    if whole["written"] and whole["calls"]:
        for stream in (True, False):
            row, r = ask(want, stream=stream, tools=TOOLS, max_tokens=int(whole["written"] * 0.7))
            note(f"tool call, cut off ({'streamed' if stream else 'in one piece'})", row | {"text_end": r.text[-120:]})
        # what an agent does next: the broken call stays in the conversation
        broken = [{"id": "call_1", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "numbers.txt", "content": "one\\ntwo\\nthr'}}]
        row, r = ask(want + [{"role": "assistant", "content": "", "tool_calls": broken}, {"role": "tool", "tool_call_id": "call_1", "content": "Error: the arguments are not valid JSON"}],
                     tools=TOOLS, max_tokens=3000)
        note("the request after a broken call", row)

    secret = "The secret word is marmalade."
    chars = int(a.context * 1.3 * 3.6)                          # this text has 2.6 to 3.5 characters per token
    big = filler(run, chars // 70)
    row, r = ask([{"role": "system", "content": f"{secret} Run {run}."}, {"role": "user", "content": f"{big}\n\nWhat is the secret word? Answer with the word only."}], max_tokens=600)
    note("prompt larger than the context", row | {"characters": len(big), "knew_the_start": "marmalade" in (r.text + r.thinking).lower(), "answer": r.text[:120]})


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("what", choices=["tasks", "cases"])
p.add_argument("url")
p.add_argument("model")
p.add_argument("out")
p.add_argument("--rounds", type=int, default=3)
p.add_argument("--only", default=",".join(TASKS), help="these tasks, with commas")
p.add_argument("--sampling", default="{}", help='the same for every server, for example {"temperature": 0.6, "top_p": 0.95}. Without it each uses its own defaults, which differ')
p.add_argument("--context", type=int, default=65536, help="tokens of context: what OpenCode is told (tasks), what the server has (cases)")
p.add_argument("--limit", type=int, default=300, help="seconds per task")
p.add_argument("--turns", type=int, default=4)
p.add_argument("--lines", type=int, default=250, help="lines of code at the top of each session, about 25 tokens each")
if __name__ == "__main__":
    args = p.parse_args()
    args.url = args.url.rstrip("/").removesuffix("/v1")
    {"tasks": tasks, "cases": cases}[args.what](args)
