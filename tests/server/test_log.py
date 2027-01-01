"""Step 130: what the server says about each request while it works."""
import os
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
SECRET = "Tell me about the purple elephant"


def server(on=True, keys=None):
    from ember import Engine
    from ember.server.app import create_app
    from ember.server.log import RequestLog
    return TestClient(create_app(Engine(MODEL, kv_cache_mb=128, max_seq=1024, sleepable=True), log=RequestLog(on), keys=keys))


def body(**kw):
    return {"messages": [{"role": "user", "content": SECRET}], "max_tokens": 12, "temperature": 0, "ignore_eos": True} | kw


def test_lines(capsys, monkeypatch):
    from ember.server import log
    with server() as c:
        capsys.readouterr()
        c.post("/v1/chat/completions", json=body())
        said = capsys.readouterr().err
        assert "#1 " in said and ": started, prompt of" in said and ", room for 1,024\n" in said and "wrote 12 tokens at" in said and "cut: it reached" in said
        assert "elephant" not in said and len(said.splitlines()) == 2, said
        monkeypatch.setattr(log, "EVERY", 0.05)                         # a long reply: signs of life, streamed or not
        c.post("/v1/chat/completions", json=body(max_tokens=100, stream=True))
        said = capsys.readouterr().err
        assert "#2 " in said and "writing, " in said and said.count("done in") == 1, said
        time.sleep(0.2)
        assert not capsys.readouterr().err                              # and none after its end
        c.post("/v1/chat/completions", json=body(n=3))
        c.post("/v1/completions", json={"prompt": "a " * 2000})
        c.get("/nothing%0A12:00:00 made up")
        said = capsys.readouterr().err.splitlines()
        assert len(said) == 3 and "refused, 400" in said[0] and "refused, 400" in said[1] and "refused, 404" in said[2], "\n".join(said)
    assert log.clean("a\n12:00:00 made up") == "a?12:00:00 made up"


def test_changed_prompt_is_said_before_it_is_read(capsys, monkeypatch):
    from ember import Engine
    from ember.server.app import create_app
    from ember.server.log import RequestLog
    monkeypatch.setattr("ember.server.log.EVERY", 1000)                 # no signs of life, however slow the machine is
    words = " ".join(f"Line {i}: the {'red blue green old new cold'.split()[i % 6]} box number {i * 37 % 101} holds {i * 7 % 13} things." for i in range(120))
    with TestClient(create_app(Engine(MODEL, kv_cache_mb=256, max_seq=4096, sleepable=True), log=RequestLog(True))) as c:
        def lines(text, **kw):
            capsys.readouterr()
            r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": text}], "max_tokens": 3, "temperature": 0} | kw)
            assert r.status_code == 200, r.text
            return capsys.readouterr().err.splitlines()
        assert len(lines("Time 10:31. " + words)) == 2
        for stream in (False, True):
            said = lines(f"Time 1{stream:d}:32. " + words, stream=stream)
            assert len(said) == 3 and ": started" in said[0] and "the prompt changed at token" in said[1] and ": done in" in said[2], "\n".join(said)
            assert "Time 1" not in "".join(said) and "box" not in "".join(said)
        assert len(lines("Time 10:31. " + words + " And now?")) == 2                # goes on: nothing to say


def test_off_and_keys(capsys):
    from ember.server.access import Key, _digest
    with server(False) as c:
        capsys.readouterr()
        c.post("/v1/chat/completions", json=body())
        assert not capsys.readouterr().err
    with server(keys=[Key("me", _digest("k" * 20))]) as c:
        capsys.readouterr()
        r = c.get("/v1/requests", headers={"Authorization": "Bearer wrong-wrong-wrong"})
        said = capsys.readouterr().err
        assert r.status_code == 401 and "curl" in r.json()["error"]["message"] and "refused, 401: GET /v1/requests" in said and "wrong-wrong" not in said


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
