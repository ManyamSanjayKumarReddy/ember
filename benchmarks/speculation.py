"""Speculative decoding over HTTP, for any OpenAI-compatible server: chat, code and an edit that repeats its input.

    python benchmarks/speculation.py --server NAME=URL [--users 1,8,32] [--rounds 1] [--out FILE.json]

Greedy, at most 200 tokens per reply. tokens/s is measured while all users are being answered: from the last user's first token to the
first user's last one (on a real server others take the place of those who finish). The API reports tokens per reply, not per
chunk, so a chunk's share of the tokens is its share of the characters. "per chunk" = tokens per piece of the stream: on vLLM about the
tokens per round; Ember sends every token as a piece of its own, there it stays near 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

THINGS = ["a bicycle", "a sailing boat", "a kite", "a refrigerator", "a violin", "a compass", "a glacier", "a bee colony",
          "a volcano", "a mechanical watch", "a rainbow", "a suspension bridge", "a microwave oven", "a telescope", "a hot-air balloon",
          "a submarine", "a wind turbine", "a camera", "a lighthouse", "a piano", "a tornado", "a coral reef", "a steam engine",
          "a helicopter", "a battery", "a sundial", "a loudspeaker", "a zip fastener", "a pendulum", "a solar panel", "a tide", "a snowflake"]
JOBS = ["is prime", "is a palindrome", "is a leap year", "is a perfect square", "is a valid IPv4 address", "is a power of two",
        "is an anagram of another", "is a valid email address"]
FIELDS = ["name", "city", "email", "team", "country", "phone", "street", "title"]
TASKS = ("chat", "code", "edit")


def code(i: int) -> str:
    f, g = FIELDS[i % 8], FIELDS[(i + 3) % 8]
    return f'''def load_users(path):
    users = []
    with open(path) as f:
        for line in f:
            {f}, age, {g} = line.strip().split(",")
            users.append({{"{f}": {f}, "age": int(age), "{g}": {g}}})
    return users


def adults(users, limit={18 + i}):
    return [u for u in users if u["age"] >= limit]


def by_{g}(users):
    groups = {{}}
    for u in users:
        groups.setdefault(u["{g}"], []).append(u["{f}"])
    return groups
'''


def ask(task: str, i: int) -> str:
    if task == "chat":
        return f"Explain in a few paragraphs how {THINGS[i % 32]} works or comes about."
    if task == "code":
        return f"Write a Python function that checks whether a value {JOBS[i % 8]}, with a docstring, and {2 + i // 8} example calls with their results."
    return "Rewrite this code exactly, but rename the function `adults` to `grown_ups`. Output only the code.\n\n" + code(i)


async def one(client: httpx.AsyncClient, url: str, headers: dict, model: str, prompt: str, tokens: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    chunks, text, thought, usage = [], [], [], None                # chunks: (time, characters)
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body, headers=headers) as r:
        if r.status_code != 200:
            raise SystemExit(f"{url}: {r.status_code} {(await r.aread())[:300]!r}")
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if d.get("choices"):
                delta = d["choices"][0]["delta"]
                a, b = delta.get("reasoning_content") or delta.get("reasoning") or "", delta.get("content") or ""
                if a or b:
                    chunks.append((time.perf_counter(), len(a) + len(b)))
                    thought.append(a)
                    text.append(b)
    return {"chunks": chunks, "tokens": usage["completion_tokens"], "text": "".join(thought) + "\n---\n" + "".join(text)}


async def run(url: str, headers: dict, model: str, task: str, users: int, tokens: int) -> dict:
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=256)) as client:
        rs = await asyncio.gather(*(one(client, url, headers, model, ask(task, i), tokens) for i in range(users)))
    start, end = max(r["chunks"][0][0] for r in rs), min(r["chunks"][-1][0] for r in rs)
    inside = 0.0
    for r in rs:
        per = r["tokens"] / sum(n for _, n in r["chunks"])
        inside += sum(n * per for t, n in r["chunks"] if start < t <= end)
    n = sum(r["tokens"] for r in rs)
    return {"tok_s": inside / (end - start) if end > start else None, "tokens": n, "per_chunk": n / sum(len(r["chunks"]) for r in rs),
            "seconds": max(r["chunks"][-1][0] for r in rs) - start, "text": rs[0]["text"], "texts": [r["text"] for r in rs]}


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", action="append", required=True, metavar="NAME=URL", help="several: they take turns")
    ap.add_argument("--model", help="the model's name on the server (default: the first it has)")
    ap.add_argument("--key", default="none", help="API key")
    ap.add_argument("--users", default="1,8,32")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    headers, servers = {"Authorization": f"Bearer {a.key}"}, dict(s.split("=", 1) for s in a.server)
    models = {n: a.model or httpx.get(f"{u}/v1/models", headers=headers).json()["data"][0]["id"] for n, u in servers.items()}
    users = [int(u) for u in a.users.split(",")]
    for name, url in servers.items():                              # not measured
        for u in users:
            await run(url, headers, models[name], "edit", u, 40)
    out: dict = {n: {} for n in servers}
    for r in range(a.rounds):
        for name in list(servers) if r % 2 == 0 else list(servers)[::-1]:
            for u in users:
                for task in TASKS:
                    got = await run(servers[name], headers, models[name], task, u, a.tokens)
                    texts = got.pop("texts")
                    out[name].setdefault(f"{task} {u}", []).append(got)
                    print(f"{name} {task} {u}: {got['tok_s'] or 0:.1f} tokens/s, {got['per_chunk']:.2f} per chunk, {got['tokens']} tokens, "
                          f"{len(set(texts))} different texts", flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
