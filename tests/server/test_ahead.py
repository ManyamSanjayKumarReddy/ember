"""Step 137: what the next message will find changed is read while the user types (needs Qwen3-0.6B, whose template drops earlier thinking)."""
import json
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FOUND = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots").glob("*/model.safetensors"))
MODEL = Path(os.environ.get("QWEN3", FOUND[-1].parent if FOUND else "missing"))
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="Qwen3-0.6B is not here")
TOOLS = [{"type": "function", "function": {"name": "read", "description": "Reads a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def server(**kw):
    from ember import Engine
    from ember.server.app import create_app
    from ember.server.log import RequestLog
    return TestClient(create_app(Engine(MODEL, quant="int8", kv_cache_mb=512, max_seq=4096, sleepable=True), log=RequestLog(True), **kw))


def turn(name: str, lines: int = 30) -> list[dict]:
    """A user message and one step of an agent, with thinking and a tool's result."""
    file = "\n".join(f"{name}_{i} = {i * 37 % 101}  # the {'red blue green old new cold'.split()[i % 6]} box" for i in range(lines))
    return [{"role": "user", "content": f"Read {name}.py. Then answer with the word done, nothing else. /no_think"},
            {"role": "assistant", "content": "", "reasoning_content": f"I have to read {name}.py first, and then I can answer.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": f"{name}.py"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": file}]


def ask(c, messages, **kw):
    t0 = time.perf_counter()
    r = c.post("/v1/chat/completions", json={"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": 300} | kw)
    assert r.status_code == 200, r.text
    r = r.json()
    return r["choices"][0], r["usage"], time.perf_counter() - t0


def quiet(c, tokens: int = 1, wait: float = 60) -> int:
    """Until so many tokens were read ahead and nothing runs; how many it were."""
    end = time.time() + wait
    while time.time() < end:
        n = next(int(float(x.split()[-1])) for x in c.get("/metrics").text.splitlines() if x.startswith("ember_read_ahead_tokens_total"))
        if n >= tokens:
            return n
        time.sleep(0.05)
    return 0


def next_messages(messages, choice, text="Thank you. What is 2 + 3? /no_think"):
    return [*messages, choice["message"], {"role": "user", "content": text}]


def test_the_next_message_finds_it_read(capsys):
    seen = {}
    for on in (False, True):
        with server(read_ahead=on) as c:
            first, _, _ = ask(c, turn("shelf"))
            assert first["finish_reason"] == "stop"
            read = quiet(c) if on else 0
            second, usage, _ = ask(c, next_messages(turn("shelf"), first))
            p = usage["prompt_tokens"]
            seen[on] = second["message"]["content"], p - usage["prompt_tokens_details"]["cached_tokens"], read, usage["ember"].get("read_again")
            assert c.get("/health").json()["running"] == 0
    err = capsys.readouterr().err
    assert seen[False][1] > 400 and "the prompt changed" in seen[False][3], seen       # without it the last turn is read again
    assert seen[True][1] < 60 and seen[True][2] > 400 and seen[True][3] is None, seen
    assert seen[True][0] == seen[False][0]
    assert "tokens ahead for the next message in" in err and "shelf" not in err


def test_a_request_stops_it_and_it_goes_on(monkeypatch):
    import ember.engine.engine as E
    monkeypatch.setattr(E, "BACKGROUND_CHUNK", 16)                                      # many steps
    with server() as c:
        first, _, _ = ask(c, turn("crate", 60))
        time.sleep(0.3)
        other, usage, _ = ask(c, [{"role": "user", "content": "Say hello. /no_think"}], max_tokens=5)
        part = quiet(c)
        assert other["message"]["content"] is not None and 0 < part < 800, part
        whole = quiet(c, 800)                                                          # the rest, and nothing twice
        time.sleep(0.5)
        assert 800 <= whole == quiet(c) < 1400, (part, whole)
        _, usage, _ = ask(c, next_messages(turn("crate", 60), first), max_tokens=5)
        assert usage["prompt_tokens"] - usage["prompt_tokens_details"]["cached_tokens"] < 60


def test_not_when_there_is_no_use():
    with server() as c:
        ask(c, [{"role": "user", "content": "What is 2 + 3? /no_think"}])                         # short: reading it again costs nothing
        first, _, _ = ask(c, turn("lamp"), max_tokens=5)                                # cut: the client may ask for the rest
        assert first["finish_reason"] == "length"
        time.sleep(1)
        assert quiet(c, 1, 0.1) == 0
        first, _, _ = ask(c, turn("shelf"))                                             # the user's message came before it was read
        assert first["finish_reason"] == "stop"
        ask(c, next_messages(turn("shelf"), first), max_tokens=5)
        n = quiet(c, 1, 1)
        time.sleep(1)
        assert quiet(c, n, 1) == n                                                      # nothing for it afterwards
        assert c.post(f"/v1/models/{c.app.state.host.name}/sleep").status_code == 200             # reading ahead does not count as answering
        assert c.get("/health").json()["state"] == "asleep"


@pytest.mark.parametrize("repo", ["openai--gpt-oss-20b", "Qwen--Qwen3-0.6B"])
def test_how_the_next_prompt_begins(repo):
    from ember.model.tokenizer import Tokenizer
    folder = sorted((Path.home() / f".cache/huggingface/hub/models--{repo}/snapshots").glob("*/tokenizer.json"))
    if not folder:
        pytest.skip("its tokenizer is not here")
    tk, messages = Tokenizer(folder[-1].parent), turn("shelf")
    reply = {"role": "assistant", "content": "done", "reasoning_content": "The file is read."}
    begins = tk.next_start(messages, reply, TOOLS)
    for new in ("Now a test.", "  7 < 8?", "\n\nß", "[the user's next message"):
        for sent in (reply, {"role": "assistant", "content": "done"}):                  # clients with and without the thinking
            assert tk.encode_chat([*messages, sent, {"role": "user", "content": new}], tools=TOOLS)[:len(begins) - 1] == begins[:-1]
    now = tk.encode_chat(messages, tools=TOOLS)
    assert begins[:len(now)] != now                                                     # the thinking is gone
