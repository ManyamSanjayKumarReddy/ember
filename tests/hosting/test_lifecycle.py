"""Step 93: a server's model sleeps by itself, wakes on arrival, and obeys the API.

Run:  python tests/hosting/test_lifecycle.py
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from ember.engine.engine import Engine  # noqa: E402
from ember.gpu.memory import GPUMemoryFull  # noqa: E402
from ember.engine.sampler import SamplingParams  # noqa: E402
from ember.server.app import create_app  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PATH = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
LONG = "The history of the city begins with a small harbour. " * 12


def _engine(sleepable=True):
    return Engine(PATH, device=DEV, quant="none", max_batch=4, kv_cache_mb=64, sleepable=sleepable, kv_ram_mb=128)


def _client(sleep_after=None, sleepable=True):
    return TestClient(create_app(_engine(sleepable), SamplingParams(temperature=0), sleep_after, load=_engine))


def _state(c):
    return c.get("/v1/models").json()["data"][0]


def _until_asleep(c, seconds=10):
    t0 = time.time()
    while _state(c)["state"] != "asleep" and time.time() - t0 < seconds:
        time.sleep(0.05)
    return _state(c)


def _ask(c, prompt=LONG, n=8, **kw):
    r = c.post("/v1/completions", json={"prompt": prompt, "max_tokens": n, "ignore_eos": True, **kw})
    assert r.status_code == 200, r.text
    return r


def _metric(c, line):
    return next(float(x.split()[-1]) for x in c.get("/metrics").text.splitlines() if x.startswith(line))


def test_sleeps_by_itself_and_wakes():
    c = _client()
    first = _ask(c)                                         # may compile kernels first
    c.post("/v1/models/SmolLM2-135M-Instruct/sleep_after", json={"seconds": 0.5})
    assert "x-ember-found" not in first.headers
    text = first.json()["choices"][0]["text"]
    for _ in range(3):
        c.get("/health")                                    # looking at it does not keep it awake
        s = _until_asleep(c)
        assert s["state"] == "asleep" and s["device_mb"] == 0 and s["sleep_ram_mb"] > 0, s
        r = _ask(c)
        assert r.headers["x-ember-found"] == "asleep" and float(r.headers["x-ember-wake-ms"]) > 0
        body = r.json()
        assert body["choices"][0]["text"] == text
        assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == body["usage"]["prompt_tokens"] - 1
    assert _metric(c, 'ember_sleeps_total{model="SmolLM2-135M-Instruct",cause="idle"}') == 3
    assert _metric(c, "ember_wake_seconds_count") == 3 and _metric(c, "ember_cold_time_to_first_token_seconds_count") == 3
    assert _metric(c, "ember_generated_tokens_total") == 32
    assert _state(c)["last_wake_ms"] > 0


def test_api():
    c = _client()
    url = "/v1/models/SmolLM2-135M-Instruct/"
    text = _ask(c).json()["choices"][0]["text"]
    assert c.post(url + "sleep").json()["state"] == "asleep"
    assert c.post(url + "sleep").json()["state"] == "asleep"        # twice is fine
    assert c.get("/health").json()["state"] == "asleep"
    with c.stream("POST", "/v1/completions", json={"prompt": LONG, "max_tokens": 8, "ignore_eos": True,
                                                   "stream": True}) as r:
        assert r.headers["x-ember-found"] == "asleep" and "x-ember-wake-ms" in r.headers
        got = "".join(json.loads(x[6:])["choices"][0]["text"] for x in r.iter_lines()
                      if x.startswith("data: {"))
    assert got == text
    c.post(url + "sleep")
    r = c.post(url + "wake").json()
    assert r["state"] == "active" and r["last_wake_ms"] > 0
    assert c.post("/v1/models/other/sleep").status_code == 404
    assert c.post(url + "sleep_after", json={"seconds": -1}).status_code == 422
    c.post(url + "sleep_after", json={"seconds": 0.3})
    assert _until_asleep(c)["state"] == "asleep"
    c.post(url + "sleep_after", json={"seconds": None})
    # while requests run: refused, and they finish
    out = []
    t = threading.Thread(target=lambda: out.append(_ask(c, n=300)))
    t.start()
    while c.get("/health").json()["running"] == 0:
        time.sleep(0.01)
    codes = [c.post(url + x).status_code for x in ("sleep", "unload")]
    t.join()
    assert codes == [409, 409], codes
    assert out[0].json()["usage"]["completion_tokens"] == 300


def test_deep_sleep_by_api_and_when_ram_is_short():
    from ember.hosting import pool as pool_module
    app = create_app(_engine(), SamplingParams(temperature=0), None, ram_reserve=100)
    c, pool, url = TestClient(app), app.state.pool, "/v1/models/SmolLM2-135M-Instruct/"
    _ask(c)
    text = _ask(c).json()["choices"][0]["text"]
    s = c.post(url + "sleep?deep=true").json()
    assert s["state"] == "asleep" and s["deep"] and s["sleep_ram_mb"] == 0, s
    r = _ask(c)
    assert r.headers["x-ember-found"] == "deep" and r.json()["choices"][0]["text"] == text
    assert r.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == r.json()["usage"]["prompt_tokens"] - 1
    assert not _state(c)["deep"]
    if DEV == "cuda":                                               # else the next sleep is deep at once
        app.state.host.engine.to_ram()
    real, pool_module.ram = pool_module.ram, lambda: (50, 1000)     # RAM is short
    try:
        c.post(url + "sleep")
        t0 = time.time()
        while not _state(c)["deep"] and time.time() - t0 < 20:
            time.sleep(0.05)
        assert _state(c)["deep"]
    finally:
        pool_module.ram = real
    assert _ask(c).json()["choices"][0]["text"] == text
    assert _metric(c, 'ember_sleeps_total{model="SmolLM2-135M-Instruct",cause="deep_ram"}') == 1
    if DEV == "cpu":                                                # awake and idle: it sleeps
        pool_module.ram = lambda: (50, 1000)
        try:
            assert _until_asleep(c, 20)["state"] == "asleep"
        finally:
            pool_module.ram = real


def test_unload_and_load_again():
    import weakref
    app = create_app(_engine(), SamplingParams(temperature=0), None, load=_engine)
    c, host = TestClient(app), app.state.host
    text = _ask(c).json()["choices"][0]["text"]
    ref = weakref.ref(host.engine)
    s = c.post("/v1/models/SmolLM2-135M-Instruct/unload").json()
    assert s["state"] == "unloaded" and s["device_mb"] == s["sleep_ram_mb"] == 0
    assert ref() is None, "something still holds the engine"
    assert c.get("/health").json()["state"] == "unloaded" and c.get("/metrics").status_code == 200
    r = _ask(c)
    assert r.headers["x-ember-found"] == "unloaded" and r.json()["choices"][0]["text"] == text
    assert _state(c)["state"] == "active"


def test_no_room_to_wake():
    """Another program took the GPU's memory: the request fails with 503, the model stays asleep, later ones work."""
    app = create_app(_engine(), SamplingParams(temperature=0), None)
    c, host = TestClient(app), app.state.host
    _ask(c)
    c.post("/v1/models/SmolLM2-135M-Instruct/sleep")
    arena, real = host.engine.model.sleeper.base, host.engine.model.sleeper.base.map

    def full():
        raise GPUMemoryFull("no memory")
    arena.map = full
    for stream in (False, True):
        r = c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 4, "stream": stream})
        assert r.status_code == 503, (r.status_code, r.text)
    assert _state(c)["state"] == "asleep"
    arena.map = real
    _ask(c)
    assert _state(c)["state"] == "active"


def test_off():
    app = create_app(_engine(sleepable=False), SamplingParams(temperature=0))
    c = TestClient(app)
    _ask(c)
    for what in ("sleep", "unload"):
        assert c.post(f"/v1/models/SmolLM2-135M-Instruct/{what}").status_code == 409
    assert _state(c)["state"] == "active" and _state(c)["sleep_after"] is None


if __name__ == "__main__":
    if not PATH.exists():
        sys.exit("needs models/SmolLM2-135M-Instruct")
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
