"""A client that hangs up stops its reply, streamed or not. With a real server: a hang-up is the socket closing."""
import http.client
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))


@pytest.fixture(scope="module")
def port():
    from ember import Engine
    from ember.server.app import create_app
    sock = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(create_app(Engine(MODEL, kv_cache_mb=128, max_seq=4096, sleepable=True)), log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    yield sock.getsockname()[1]
    server.should_exit = True
    thread.join(30)


def ask(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
    return c


def answer(port, method, path, body=None):
    r = ask(port, method, path, body).getresponse()
    return r.status, r.read().decode()


def until(what, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.05)
    return False


def running(port):
    return json.loads(answer(port, "GET", "/health")[1])["running"]


def body(**kw):
    return {"messages": [{"role": "user", "content": "Count to ten thousand."}], "max_tokens": 2000, "temperature": 0, "ignore_eos": True} | kw


@pytest.mark.parametrize("stream", [False, True])
def test_a_hang_up_stops_the_reply(port, stream):
    c = ask(port, "POST", "/v1/chat/completions", body(stream=stream))
    assert until(lambda: running(port) == 1)
    c.sock.close()
    assert until(lambda: running(port) == 0), "still writing for nobody"
    name = json.loads(answer(port, "GET", "/v1/models")[1])["data"][0]["id"]
    assert answer(port, "POST", f"/v1/models/{name}/sleep")[0] == 200            # and the model may sleep
    status, text = answer(port, "POST", "/v1/chat/completions", body(max_tokens=5))         # which the next one wakes
    assert status == 200 and json.loads(text)["usage"]["completion_tokens"] == 5
