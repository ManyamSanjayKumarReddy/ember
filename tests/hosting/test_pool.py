"""Step 94: several models take turns on one device, and nobody's text changes.

Run:  python tests/hosting/test_pool.py
"""
import gc
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from ember.gpu import memory as gpu_memory  # noqa: E402
from ember.engine.engine import Engine  # noqa: E402
from ember.hosting.lifecycle import ModelHost  # noqa: E402
from ember.hosting.pool import ModelPool  # noqa: E402
from ember.engine.sampler import SamplingParams  # noqa: E402
from ember.server.app import create_app  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PATH = Path(os.environ.get("SMOLLM", ROOT / "models/SmolLM2-135M-Instruct"))
NAMES = ("a", "b", "c")
_open: list = []


def _engine(name="a"):
    e = Engine(PATH, device=DEV, quant="none", max_batch=4, kv_cache_mb=256 if DEV == "cuda" else 64, sleepable=True, kv_ram_mb=64,
               max_seq=2048)
    e.name = name
    e.warmup() if DEV == "cuda" else None
    return e


def _app(fit, turn=2.0, names=NAMES, load=None):
    if _open:                                               # the last test's models leave the memory
        c, pool = _open.pop()
        c.__exit__(None, None, None)
        for h in pool.hosts.values():
            h.engine, h.state = None, "unloaded"
        gc.unfreeze()
        gc.collect()
    hosts = []
    for n in names:
        hosts.append(ModelHost(_engine(n), None, load, SamplingParams(temperature=0)))
        hosts[-1].model_bytes = hosts[-1].device_bytes()
        hosts[-1].sleep()
    app = create_app(hosts, limit_bytes=int(hosts[0].model_bytes * (fit + 0.5)), turn=turn)
    c = TestClient(app)
    c.__enter__()                                           # one event loop for all requests, as in a real server
    _open.append((c, app.state.pool))
    return c, app.state.pool


def _ask(c, model, prompt="Once upon a time", n=8, **kw):
    return c.post("/v1/completions", json={"model": model, "prompt": prompt, "max_tokens": n, "ignore_eos": True, **kw})


def _text(r):
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["text"]


def _awake(pool):
    return "".join(h.name for h in pool.hosts.values() if h.state == "active")


def test_pause():
    """Requests interrupted in the middle, at any point, continue with the same text and read almost nothing again."""
    e = _engine()
    prompts = [list(range(20 + i * 50, 20 + i * 50 + n)) for i, n in enumerate((5, 40, 150, 33))]

    def run(pause_every):
        e.prefix_cache.clear()
        seqs = [e.new_sequence(p, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True))
                for p, n in zip(prompts, (40, 25, 30, 1))]
        for s in seqs:
            e.submit(s)
        i = 0
        while not all(s.done for s in seqs):
            e.step()
            i += 1
            if pause_every and i % pause_every == 0:
                if i % 2:
                    e.sleep(pause=True)
                else:
                    e.pause()
                assert not e.running
        assert not e.has_work() or e.step() is not None
        return [s.history for s in seqs], [s.stats.cached_tokens for s in seqs]
    want, _ = run(0)
    for k in (1, 3, 4, 7):
        got, cached = run(k)
        assert got == want, k
        assert cached == [0] * 4, cached                    # a pause does not count as a cached prompt
    pool = e.model.kv_pool()
    while e.has_work():
        e.step()
    assert sum(pool.refs) <= 1                              # nothing leaked (the graphs' spare block)


def test_least_recently_used_leaves():
    c, pool = _app(fit=2)
    want = _text(_ask(c, "a"))
    assert _awake(pool) == "a"
    _ask(c, "b")
    assert _awake(pool) == "ab"
    _ask(c, "a")
    assert _text(_ask(c, "c")) == want and _awake(pool) == "ac"         # b was used longest ago
    r = _ask(c, "b")
    assert _awake(pool) == "bc" and r.headers["x-ember-found"] == "asleep"
    assert not gpu_memory._spare
    assert _ask(c, "nobody").status_code == 404
    assert [m["id"] for m in c.get("/v1/models").json()["data"]] == list(NAMES)
    text = c.get("/metrics").text
    assert text.count("# TYPE ember_model_state") == 1 and 'ember_sleeps_total{model="b",cause="room"} 1' in text
    assert set(c.get("/health").json()["models"]) == set(NAMES)


def test_busy_models_take_turns():
    """Three busy models, room for one: all answer, with the text they give alone."""
    c, pool = _app(fit=1, turn=0.3)
    prompts = ["Once upon a time", "The capital of France", "def main():", "In the year 1900"]
    n = 60 if DEV == "cpu" else 400
    want = {p: _text(_ask(c, "a", p, n)) for p in prompts}
    out = {}

    def one(m, p):
        out[m, p] = _text(_ask(c, m, p, n))
    ts = [threading.Thread(target=one, args=(m, p)) for m in NAMES for p in prompts]
    for t in ts:
        t.start()
    most = 0
    while any(t.is_alive() for t in ts):
        most = max(most, len(_awake(pool)))
        time.sleep(0.01)
    for t in ts:
        t.join()
    assert len(out) == 12, out.keys()
    wrong = [k for k, v in out.items() if v != want[k[1]]]
    assert not wrong, wrong
    pauses = [h.metrics.pauses for h in pool.hosts.values()]
    assert most == 1 and sum(pauses) >= 2, (most, pauses)
    print(f"  12 requests to 3 models, {sum(pauses)} pauses in the middle, same texts")


def test_joining_is_fair():
    """Whatever the models used before and whoever starts first, busy models get equal steps. No model needed."""
    for first in ("a", "b", "ab"):
        hosts = {n: SimpleNamespace(gpu_time=t, head_start=0.0, stepping=False, state="active", work=False)
                 for n, t in (("a", 60.0), ("b", 0.0))}
        for h in hosts.values():
            h.engine = SimpleNamespace(has_work=lambda h=h: h.work)
        pool = ModelPool.__new__(ModelPool)
        pool.hosts = hosts

        def steps(n):
            got = dict.fromkeys(hosts, 0)
            for _ in range(n):
                h = pool.next_to_step()
                h.gpu_time += 0.02
                got[next(k for k, v in hosts.items() if v is h)] += 1
            return got

        for n in first:
            hosts[n].work = True
        steps(10)
        for h in hosts.values():
            h.work = True
        got = steps(1000)
        assert abs(got["a"] - got["b"]) <= 2, (first, got)
        used = sum(h.gpu_time for h in hosts.values())      # the counter of /metrics holds only time that was used
        assert abs(used - 60 - 1010 * 0.02) < 1e-6, used


def test_fair_steps():
    """Two busy models that fit together get the same share of the time."""
    c, pool = _app(fit=2, names=("a", "b"))
    for m in "ab":
        _ask(c, m)
    a, b = pool.hosts.values()
    a.gpu_time += 1000                                      # what was used before does not count against it
    t0 = a.gpu_time, b.gpu_time
    ts = [threading.Thread(target=_ask, args=(c, m, "Hello there", 100 if DEV == "cpu" else 600)) for m in "aaab"]
    for t in ts:
        t.start()
    shares = []
    while all(t.is_alive() for t in ts):
        if a.stepping and b.stepping:
            shares.append((a.gpu_time, b.gpu_time))
        time.sleep(0.005)
    for t in ts:
        t.join()
    da, db = (y - x for x, y in zip(shares[2], shares[-1]))
    assert 0.7 < da / db < 1.4, (da, db, t0)


def test_no_room_and_cancel():
    c, pool = _app(fit=1, turn=0.2, names=("a", "b"))
    limit, pool.limit = pool.limit, 1000
    r = _ask(c, "a")
    assert r.status_code == 503 and "needs" in r.text, r.text
    pool.limit = limit
    # a client that leaves while its model is paused
    t = threading.Thread(target=_ask, args=(c, "b", "Hello", 150 if DEV == "cpu" else 800))
    a, b = pool.hosts.values()
    long = a.engine.new_sequence([5, 6, 7], SamplingParams(temperature=0, max_tokens=1000, ignore_eos=True))

    class Owner:
        cancelled = False
    long.owner = Owner
    _ask(c, "a")
    c.app.state.pool.hosts["a"].engine.submit(long)
    t.start()
    t0 = time.time()
    while a.state != "asleep" and time.time() - t0 < 30:
        time.sleep(0.01)
    assert a.state == "asleep" and a.paused_at is not None
    Owner.cancelled = True
    t.join()
    time.sleep(0.5)
    assert not a.engine.has_work() and a.state == "asleep" and a.paused_at is None
    assert _ask(c, "a").status_code == 200


if __name__ == "__main__":
    import faulthandler
    faulthandler.dump_traceback_later(150, exit=True)
    if not PATH.exists():
        sys.exit("needs models/SmolLM2-135M-Instruct")
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            print("--", name, flush=True)
            f()
            print("ok", name, flush=True)
