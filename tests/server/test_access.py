"""Step 115: API keys and limits. The gate alone in front of a small app, then with a real server and the OpenAI client."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

from ember.server import access
from ember.server.access import Gate, Key, _digest, load_keys
from ember.settings import SettingsError

A, B = "sk-alice-0123456789", "sk-boss-0123456789ab"
MODEL = Path(__file__).resolve().parents[2] / "models/SmolLM2-135M-Instruct"


def call(gate, path="/v1/chat/completions", key=None, method="POST", scheme="Bearer") -> tuple[int, dict, bytes]:
    return asyncio.run(acall(gate, path, key, method, scheme))


async def acall(gate, path="/v1/chat/completions", key=None, method="POST", scheme="Bearer"):
    out = []

    async def send(m):
        out.append(m)
    headers = [(b"authorization", f"{scheme} {key}".encode())] if key else []
    await gate({"type": "http", "path": path, "method": method, "headers": headers}, None, send)
    return out[0]["status"], {k.decode(): v.decode() for k, v in out[0]["headers"]}, b"".join(m.get("body", b"") for m in out[1:])


async def hello(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"hello"})


def test_who_is_let_in():
    g = Gate(hello, [Key("alice", _digest(A)), Key("boss", _digest(B), admin=True)])
    for key, scheme in ((None, ""), ("nonsense", "Bearer"), (A[:-1], "Bearer"), (A + "x", "Bearer"), (A, "Basic"), ("", "Bearer")):
        status, headers, body = call(g, key=key, scheme=scheme)
        assert status == 401 and headers["www-authenticate"] == "Bearer"
        e = json.loads(body)["error"]
        assert e["code"] == "invalid_api_key" and e["type"] == "authentication_error" and "param" in e
        assert not key or key not in body.decode()
    assert call(g, key=A)[2] == call(g, key=B, scheme="bearer")[2] == b"hello"
    # open: health (without details) and the chat page; not the rest
    assert call(g, "/health", method="GET") [::2] == (200, b'{"status":"ok"}') and call(g, "/health", A, "GET")[2] == b"hello"
    assert call(g, "/", method="GET")[0] == 200
    assert call(g, "/metrics", method="GET")[0] == call(g, "/v1/models", method="GET")[0] == 401
    assert call(g, "/metrics", A, "GET")[0] == call(g, "/v1/models", A, "GET")[0] == 200
    # the models' state: admins only
    for what in ("sleep", "wake", "unload", "sleep_after"):
        assert call(g, f"/v1/models/org/m/{what}", A)[0] == 403 and call(g, f"/v1/models/org/m/{what}", B)[0] == 200


def test_requests_per_minute(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(access.time, "monotonic", lambda: now[0])
    g = Gate(hello, [Key("a", _digest(A), per_minute=2), Key("b", _digest(B))])
    assert call(g, key=A)[0] == 200
    now[0] += 30
    assert call(g, key=A)[0] == 200
    now[0] += 10.5
    status, headers, body = call(g, key=A)
    assert status == 429 and headers["retry-after"] == "20" and json.loads(body)["error"]["code"] == "rate_limit_exceeded"
    assert call(g, "/v1/models", A, "GET")[0] == 200                # does not count
    assert all(call(g, key=B)[0] == 200 for _ in range(5))            # another key is not affected
    now[0] += 19.6                                                    # the first request is a minute old; refused ones did not count
    assert call(g, key=A)[0] == 200 and call(g, key=A)[0] == 429


def test_requests_at_once():
    async def go():
        release = asyncio.Event()

        async def stream(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await release.wait()
            await send({"type": "http.response.body", "body": b"end"})

        async def broken(scope, receive, send):
            raise RuntimeError
        k = Key("a", _digest(A), at_once=2)
        g = Gate(stream, [k])
        running = [asyncio.create_task(acall(g, key=A)) for _ in range(2)]
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        status, headers, _ = await acall(g, key=A)
        assert status == 429 and headers["retry-after"] == "1" and k.running == 2
        running[0].cancel()                                           # a client that goes away gives its place back
        await asyncio.gather(running[0], return_exceptions=True)
        assert k.running == 1
        release.set()
        await running[1]
        assert (await acall(g, key=A))[0] == 200 and k.running == 0
        with pytest.raises(RuntimeError):
            await acall(Gate(broken, [k]), key=A)
        assert k.running == 0
    asyncio.run(go())


def test_key_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("EMBER_API_KEY", raising=False)
    assert load_keys(None) == []
    f = tmp_path / "keys"
    f.write_text(f"# people\nalice {A} requests-per-minute=60 requests-at-once=4\n\nboss {B} admin # me\n")
    f.chmod(0o600)
    k = access.load_keys(None, one="sk-file-0123456789ab")
    assert len(k) == 1 and k[0].admin and k[0].digest == access._digest("sk-file-0123456789ab")
    for bad in ("short", "has a space in it 123", "one,two,three,four,five"):
        with pytest.raises(SettingsError) as e:
            access.load_keys(None, one=bad)
        assert "api-key" in str(e.value) and bad not in str(e.value)
    monkeypatch.setenv("EMBER_API_KEY", "sk-env-0123456789ab")
    a, b, e = load_keys(str(f), per_minute=9)
    assert (a.name, a.per_minute, a.at_once, a.admin) == ("alice", 60, 4, False)
    assert (b.per_minute, b.at_once, b.admin) == (9, None, True) and e.admin and e.per_minute == 9
    assert "EMBER_API_KEY" not in access.os.environ and capsys.readouterr().err == ""
    assert A not in repr(a) and B not in repr(b)
    f.chmod(0o644)
    load_keys(str(f))
    assert "chmod 600" in capsys.readouterr().err
    for text, line in ((f"alice {A} speed=5\n", 1), (f"\n{A}\n", 2), ("a short\n", 1), (f"a {A}\nb {A}\n", 2), (f"a {A} requests-at-once=x\n", 1)):
        f.write_text(text)
        with pytest.raises(SettingsError) as err:
            load_keys(str(f))
        assert f"line {line}" in str(err.value) and A not in str(err.value) and "short" not in str(err.value)
    with pytest.raises(SettingsError, match="there are no keys"):
        load_keys(None, per_minute=5)
    with pytest.raises(SettingsError, match="cannot read"):
        load_keys(str(tmp_path / "none"))


def test_warning(capsys):
    access.warn_if_open("127.0.0.1", [])
    access.warn_if_open("localhost", [])
    access.warn_if_open("::1", [])
    access.warn_if_open("0.0.0.0", [Key("a", b"")])
    assert capsys.readouterr().err == ""
    access.warn_if_open("0.0.0.0", [])
    assert "without an API key" in capsys.readouterr().err


def test_with_a_server():
    from fastapi.testclient import TestClient
    from ember.engine.engine import Engine
    from ember.server.app import create_app
    keys = [Key("alice", _digest(A), per_minute=2), Key("boss", _digest(B), admin=True)]
    name = MODEL.name
    body = {"model": name, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}
    with TestClient(create_app(Engine(MODEL, kv_cache_mb=64, sleepable=True), keys=keys)) as c:
        assert c.post("/v1/chat/completions", json=body).status_code == 401
        auth = {"Authorization": f"Bearer {A}"}
        assert c.post("/v1/chat/completions", json=body, headers=auth).json()["choices"][0]["message"]["content"]
        with c.stream("POST", "/v1/chat/completions", json=body | {"stream": True}, headers=auth) as r:
            assert r.read().endswith(b"data: [DONE]\n\n")
        r = c.post("/v1/chat/completions", json=body, headers=auth)
        assert r.status_code == 429 and 0 < int(r.headers["retry-after"]) <= 60
        assert c.post(f"/v1/models/{name}/sleep", headers=auth).status_code == 403
        assert c.post(f"/v1/models/{name}/sleep", headers={"Authorization": f"Bearer {B}"}).json()["state"] == "asleep"
        # errors in OpenAI's form
        boss = {"Authorization": f"Bearer {B}"}
        assert c.post("/v1/models/none/wake", headers=boss).json()["error"]["type"] == "invalid_request_error"
        assert c.get("/nothing", headers=boss).json()["error"]["message"] == "Not Found"
        r = c.post("/v1/chat/completions", json={"messages": "x"}, headers=boss)
        assert r.status_code == 422 and r.json()["error"]["message"].startswith("messages:")


def test_another_sites_page():
    from fastapi.testclient import TestClient
    from ember.engine.engine import Engine
    from ember.server.app import create_app
    with TestClient(create_app(Engine(MODEL, kv_cache_mb=64, sleepable=True))) as c:
        path = f"/v1/models/{MODEL.name}/sleep"
        assert c.post(path, headers={"Origin": "https://evil.example"}).status_code == 403
        assert c.post(path, headers={"Origin": "http://testserver"}).json()["state"] == "asleep"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_the_log_says_what_was_wrong_with_the_key():
    """Step 133: a line of the log is enough to see why a client gets 401; nothing of the key is in it."""
    from ember.server.access import what_came
    says = lambda *v: what_came([(b"host", b"x"), *((b"authorization", a) for a in v)])  # noqa: E731
    assert says() == "no key came with it"
    assert "empty" in says(b"Bearer ") and "empty" in says(b"Bearer") and "empty" in says(b"Bearer none")
    assert "name of a variable" in says(b"Bearer {env:EMBER_API_KEY}") and "Bearer KEY" in says(b"Basic abc")
    assert says(b"Bearer sk-secret-secret") == "a wrong key came with it"
