"""How fast a server answers, for any OpenAI-compatible server: one user's reply, many users at once, long prompts.

    python benchmarks/serving.py --server ember=http://127.0.0.1:8000 --server vllm=http://127.0.0.1:8001 --tokenizer Qwen/Qwen2.5-1.5B-Instruct

Several servers take turns (A, B, B, A, ...), so that a card that gets slower takes the same from all. Prompts are pieces of a text
and begin with a number of their own, so that no prefix cache helps. Replies have a fixed length (`ignore_eos`, which vLLM, SGLang and
Ember know). The servers need room for the longest prompt and its reply: `ember serve MODEL --max-seq 8192`. Needs: pip install httpx "tokenizers<0.22" huggingface_hub
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import statistics
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

TEXT = Path(__file__).resolve().parents[1] / "ember/quant/calibration.txt"
number = itertools.count(int(time.time()) % 100_000 * 1000)


class Prompts:
    def __init__(self, tokenizer: str):
        path = Path(tokenizer)
        if path.is_dir():
            self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        else:
            self.tok = Tokenizer.from_pretrained(tokenizer)
        self.ids = self.tok.encode(TEXT.read_text(encoding="utf-8"), add_special_tokens=False).ids

    def make(self, n: int) -> str:
        head = f"Request {next(number)}:"
        k = n - len(self.tok.encode(head, add_special_tokens=False).ids)
        start = next(number) * 97 % (len(self.ids) - k)
        return head + self.tok.decode(self.ids[start:start + k])


async def one(client: httpx.AsyncClient, url: str, headers: dict, model: str, prompt: str, reply: int) -> dict:
    body = {"model": model, "prompt": prompt, "max_tokens": reply, "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}
    t0, first, last, tokens = time.perf_counter(), None, None, 0
    async with client.stream("POST", f"{url}/v1/completions", json=body, headers=headers) as r:
        if r.status_code != 200:
            raise SystemExit(f"{url}: {r.status_code} {(await r.aread()).decode(errors='replace')[:300]}")
        async for line in r.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])
                tokens = (d.get("usage") or {}).get("completion_tokens", tokens)
                if d.get("choices") and d["choices"][0].get("text"):
                    last = time.perf_counter()
                    first = first or last
    return {"first": first - t0, "decode": last - first, "tokens": tokens}


async def many(url, headers, model, prompts: list[str], reply: int) -> tuple[list[dict], float]:
    # a new client each time: reusing many kept-alive connections sends the requests one by one, over seconds
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=512)) as client:
        t0 = time.perf_counter()
        rs = await asyncio.gather(*(one(client, url, headers, model, p, reply) for p in prompts))
        return rs, time.perf_counter() - t0


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", action="append", required=True, metavar="NAME=URL")
    ap.add_argument("--tokenizer", required=True, help="the model's folder, or its name on huggingface.co")
    ap.add_argument("--key", default="none", help="API key")
    ap.add_argument("--users", default="1,8,32")
    ap.add_argument("--prompts", default="1024,4096", help="lengths, in tokens")
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    headers, servers, prompts = {"Authorization": f"Bearer {a.key}"}, dict(s.split("=", 1) for s in a.server), Prompts(a.tokenizer)
    models = {n: httpx.get(f"{u}/v1/models", headers=headers).json()["data"][0]["id"] for n, u in servers.items()}
    rows: dict[str, dict[str, list[float]]] = {}
    for r in range(-1, a.rounds):                                   # round -1 warms up
        for name in list(servers) if r % 2 == 0 else list(servers)[::-1]:
            at = servers[name], headers, models[name]

            def note(row: str, value: float) -> None:
                if r >= 0:
                    rows.setdefault(row, {}).setdefault(name, []).append(value)
            for u in map(int, a.users.split(",")):
                reply = 512 if u == 1 else 256
                rs, wall = await many(*at, [prompts.make(128) for _ in range(u)], reply)
                if u == 1:
                    note("1 user, tokens/s", (rs[0]["tokens"] - 1) / rs[0]["decode"])
                else:
                    note(f"{u} users, all tokens/s", sum(x["tokens"] for x in rs) / wall)
                    each = [x["decode"] / (x["tokens"] - 1) * 1e3 for x in rs]          # TPOT: one number per request
                    note(f"{u} users, time per token, mean, ms", statistics.mean(each))
                    note(f"{u} users, time per token, p50, ms", statistics.median(each))
                    note(f"{u} users, slowest first token, ms", max(x["first"] for x in rs) * 1e3)
            for n in map(int, a.prompts.split(",")):
                rs, _ = await many(*at, [prompts.make(n)], 1)
                note(f"{n}-token prompt, first token, ms", rs[0]["first"] * 1e3)
    print("| | " + " | ".join(servers) + " |")
    print("|---" * (len(servers) + 1) + "|")
    for row, by in rows.items():
        print(f"| {row} | " + " | ".join(f"{statistics.median(by[n]):,.1f}" for n in servers) + " |")


if __name__ == "__main__":
    asyncio.run(main())
