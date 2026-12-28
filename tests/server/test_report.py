"""Step 120b: the report names the cause when known text is read again. Each cause is made on purpose."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = str(ROOT / "models/SmolLM2-135M-Instruct")
WORDS = " ".join(f"Line {i}: the {'red blue green old new cold'.split()[i % 6]} box number {i * 37 % 101} holds {i * 7 % 13} things." for i in range(90))


def ask(c, system, text="Hello", key=None, **more):
    r = c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"} if key else {},
               json={"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}], "max_tokens": 3, "temperature": 0, **more})
    assert r.status_code == 200, r.text
    return r.json()["usage"]["ember"]


def server(keys=None, **engine):
    from fastapi.testclient import TestClient

    from ember import Engine
    from ember.server.app import create_app
    return TestClient(create_app(Engine(MODEL, **{"kv_cache_mb": 256, "max_seq": 4096, "sleepable": True, **engine}), keys=keys))


def test_causes():
    with server() as c:
        a = ask(c, "Time: 10:31. " + WORDS)
        assert "read_again" not in a and a["prompt"]["from_cache"] == 0
        b = ask(c, "Time: 10:31. " + WORDS, "Something else")                      # a conversation that starts alike: nothing to say
        assert "read_again" not in b and b["prompt"]["read"] < 40
        d = ask(c, "Time: 10:32. " + WORDS)                                            # the clock in front changed
        print(d)
        assert "changed at token" in d["read_again"] and "10:32" in d["read_again"] and d["prompt"]["read"] > 1000
        e = ask(c, "You are a poet. " + " ".join(reversed(WORDS.split())))              # another text
        assert "read_again" not in e
        s = d["seconds"]
        assert abs(s["total"] - s["waited"] - s["woke"] - s["read"] - s["wrote"]) < 0.01 and s["read"] > 0
        rows = c.get("/v1/requests").json()["data"]
        assert len(rows) == 4 and rows[1]["read_again"] == d["read_again"]
    with server(prefix_cache_mb=2, kv_ram_mb=0) as c:                                  # hardly any room to keep them
        ask(c, "A. " + WORDS)
        ask(c, "B. " + " ".join(reversed(WORDS.split())))
        r = ask(c, "A. " + WORDS)
        print(r)
        assert "no room to keep them" in r["read_again"]
    with server(prefix_cache_mb=0) as c:
        ask(c, "A. " + WORDS)
        assert "prefix-cache-mb: 0" in ask(c, "A. " + WORDS)["read_again"]


def test_keys_are_apart():
    from ember.server.access import Key, _digest
    with server([Key("ann", _digest("a" * 24)), Key("bob", _digest("b" * 24))]) as c:
        ask(c, "Secret 1. " + WORDS, key="a" * 24)
        r = ask(c, "Secret 2. " + WORDS, key="b" * 24)                              # reads the same text behind another start
        assert "read_again" not in r
        rows = c.get("/v1/requests", headers={"Authorization": "Bearer " + "b" * 24}).json()["data"]
        assert len(rows) == 1
        assert c.get("/v1/requests").status_code == 401


def test_stream_and_waiting():
    import json
    from concurrent.futures import ThreadPoolExecutor
    with server(max_batch=1) as c:
        with ThreadPoolExecutor(2) as pool:
            r = list(pool.map(lambda t: ask(c, "You help.", t, max_tokens=60, ignore_eos=True), ["one", "two"]))
        waited = sorted(x["seconds"]["waited"] for x in r)
        assert waited[0] < 0.2 < waited[1], r
        with c.stream("POST", "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 3, "stream": True,
                                                              "stream_options": {"include_usage": True}}) as s:
            last = [json.loads(x[6:]) for x in s.iter_lines() if x.startswith("data: {")][-1]
        assert last["usage"]["ember"]["reply"]["tokens"] <= 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
