"""Step 113: which device and format `auto` means. No GPU needed: it is described."""
import json
import struct

import pytest

from ember.quant import q4file
from ember.loading.choose import Gpu, choose, sizes
from ember.loading.hub import ModelError

D, V, LAYERS = 1000, 1000, 10
CFG = dict(architectures=["LlamaForCausalLM"], vocab_size=V, hidden_size=D, intermediate_size=D, num_attention_heads=10, num_hidden_layers=LAYERS)


@pytest.fixture
def model(tmp_path):
    """A model of 1000 M weights in 32-bit floats, as far as its headers say: 2 GB in 16 bits, 0.63 in 4."""
    d = tmp_path / "m"
    d.mkdir()
    header, at = {}, 0
    for name, shape in {"model.embed_tokens.weight": [V, D], "lm_head.weight": [V, D], "model.norm.weight": [D],
                        **{f"model.layers.{i}.mlp.up_proj.weight": [D, 10**5] for i in range(LAYERS)}}.items():
        n = 4 * shape[0] * (shape[1] if len(shape) > 1 else 1)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [at, at + n]}
        at += n
    text = json.dumps(header).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text)
    (d / "config.json").write_text(json.dumps(CFG))
    return d


def gpu(gb: float, cap=(8, 9)) -> Gpu:
    return Gpu("Test GPU", int(gb * 1e9), cap)


def test_choices(model, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    full, small, packed = sizes(model)
    assert abs(full - 2.004e9) < 1e6 and abs(small - 0.6276e9) < 1e6 and not packed

    def pick(g, **kw):
        c = choose(model, gpu=g, kv_cache_mb=1000, **kw)
        return c.device, c.dtype, c.quant
    assert pick(gpu(24)) == ("cuda", "bfloat16", "none")
    assert pick(gpu(3.5)) == ("cuda", "bfloat16", "q4")                     # 2.0 + 1.0 + 1.1 do not fit
    c = choose(model, gpu=gpu(3.5), kv_cache_mb=1000)
    assert c.by_layer and c.make_q4 and "do not fit" in c.why
    # Step 126: asked for by name, the 16-bit model fits, but not in float32 as the weights are made (4.0 + 2.1)
    c = choose(model, gpu=gpu(5.5), kv_cache_mb=1000, quant="q4")
    assert c.by_layer and c.make_q4 and "as asked" in c.why
    assert not choose(model, gpu=gpu(6.5), kv_cache_mb=1000, quant="q4").by_layer
    q4file.default_path(model).parent.mkdir()
    q4file.default_path(model).write_bytes(b"")
    assert not choose(model, gpu=gpu(3.5), kv_cache_mb=1000).make_q4
    assert pick(gpu(2)) == ("cpu", "float32", "int8")
    assert pick("no NVIDIA GPU") == ("cpu", "float32", "int8")
    assert pick(gpu(24, (7, 5))) == ("cpu", "float32", "int8")
    # what the user says is kept
    assert pick(gpu(24), quant="q4") == ("cuda", "bfloat16", "q4")
    assert pick(gpu(24), device="cpu") == ("cpu", "float32", "int8")
    assert pick(gpu(24), quant="int8") == ("cpu", "float32", "int8")
    assert pick(gpu(3.5), dtype="bfloat16", device="cuda") == ("cuda", "bfloat16", "none")
    assert pick("none", dtype="float32") == ("cpu", "float32", "none")
    assert pick("none", quant="none") == ("cpu", "float32", "none")
    assert pick("none", device="cpu", quant="q4") == ("cpu", "float32", "q4")       # tests and comparisons
    with pytest.raises(ModelError, match="for GPUs"):
        pick("no NVIDIA GPU", quant="q4")
    assert choose(model, gpu=gpu(4.5), kv_cache_mb=1000, reserve=10**9).quant == "q4"      # a draft model needs room too


def test_memory_plan(model):
    """Step 120c: 2 GB of weights; 10 layers x 2 x 10 heads x 100 x 2 bytes = 40 KB per token."""
    from ember.loading.choose import Choice, memory_plan
    c = Choice("cuda", "bfloat16", "none", "")
    cfg = json.loads((model / "config.json").read_text())
    (model / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 131072}))
    said = lambda free, max_seq=4096, kv=1000, **kw: memory_plan(model, c, max_seq, kv, gpu=gpu(free), **kw)  # noqa: E731
    a = said(24)
    assert "2.0 GB weights + 1.0 GB conversations + 1.1 GB for work = 4.1 GB of 24.0 GB free" in a[0] and "Room for 6 full" in a[0], a
    assert "--max-seq 32768" in a[1] and "(3 conversations" in a[1]
    assert len(said(24, advise=False)) == 1 and len(said(4.2)) == 1                       # no room for a long one: no advice
    assert "does not fit" in (b := said(24, 32768))[0] and "--kv-cache-mb 1314" in b[1], b
    assert "about --max-seq 18432 --kv-cache-mb" in (d := said(4.0, 32768, kv=500))[1], d
    assert "loading may fail. --kv-cache-mb" in (e := said(3.6))[1], e
    assert memory_plan(model, Choice("cpu", "float32", "int8", ""), 4096, 1000, gpu=gpu(24)) == []
    # Step 129: what Ember took by itself is never followed by a suggestion for more (that one ran out of memory)
    from ember.loading.choose import room
    for tenth in range(35, 120):
        seq, kv, _ = room(model, c, None, None, None, gpu=gpu(tenth / 10))
        assert len(plan := said(tenth / 10, seq, kv)) == 1 or seq == 4096, plan


def test_room_for_agents(model):
    """Step 127: `ember serve MODEL` alone must take an agent's first message (6,000 tokens). 40 KB per token, 2 GB of weights."""
    from ember.loading.choose import Choice, memory_plan, room
    c = Choice("cuda", "bfloat16", "none", "")
    cfg = json.loads((model / "config.json").read_text())
    (model / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 131072}))
    said = lambda free, seq=None, kv=None, prefix=None, **kw: room(model, c, seq, kv, prefix, gpu=gpu(free), **kw)  # noqa: E731
    assert said(24) == (65536, 3 * 2564, 3 * 2564)
    assert said(10)[0] == 65536 and said(6)[0] == 32768 and said(4.2)[0] == 16384
    for free in (24, 10, 6, 4.2):                                          # what it chose fits, and it says nothing more
        seq, kv, _ = said(free)
        assert len(plan := memory_plan(model, c, seq, kv, gpu=gpu(free))) == 1 and "Room for" in plan[0], plan
    # what the user says is kept
    assert said(24, seq=5000)[0] == 5000 and said(24, kv=3000) == (32768, 3000, 3000) and said(24, prefix=0)[2] == 0
    assert said(24, seq=100000, kv=500) == (100000, 500, 512)
    # several models, a CPU: as before
    assert said(24, alone=False) == (4096, 2048, 512)
    assert room(model, Choice("cpu", "float32", "int8", ""), None, None, None, gpu=gpu(24)) == (4096, 2048, 512)
    (model / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 8192}))
    assert said(24)[0] == 8192


def test_memory_for_work():
    """Step 129: Qwen3-8B with --quant none ran out of memory in its warm-up, since every model got 1.1 GB. MB as measured on an L4."""
    from types import SimpleNamespace as Cfg

    from ember.loading.choose import work
    for d, wide, hybrid, experts, measured in [(4096, 12288, False, 0, 1846), (3584, 18944, False, 0, 1557), (4096, 12288, True, 0, 1188), (2880, 2880, False, 32, 1295)]:
        mb = work(Cfg(hidden_size=d, intermediate_size=wide, hybrid=hybrid, n_experts=experts)) / 2**20
        assert measured < mb <= 2048
    assert work(Cfg(hidden_size=576, intermediate_size=1536, hybrid=False, n_experts=0)) == 2**30       # a small one: as before


def test_4_bits_where_16_leave_little_room(model):
    """Step 128: 2 GB in 16 bits; two conversations of 65,536 tokens take 5.4 GB."""
    cfg = json.loads((model / "config.json").read_text())
    (model / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 131072}))
    pick = lambda free, **kw: choose(model, gpu=gpu(free), **{"kv_cache_mb": 1000, "agents": True, **kw})  # noqa: E731
    assert pick(24).quant == pick(9.2).quant == "none"
    assert (c := pick(8.5)).quant == "q4" and "little room" in c.why and "--quant none" in c.why
    assert pick(8.5, agents=False).quant == "none"                          # the user chose the room, or there are several models
    assert pick(8.5, quant="none").quant == "none" and pick(8.5, dtype="bfloat16").quant == "none"
    assert "do not fit" in pick(3.5).why
    (model / "config.json").write_text(json.dumps({**cfg, "max_position_embeddings": 8192}))
    assert pick(5).quant == "none"                                          # a model with short conversations needs less


def test_memory_plan_with_running_states():
    """Step 124: the running states' part is not promised to conversations. Qwen3.5-27B's numbers."""
    from types import SimpleNamespace

    from ember.loading.choose import state_slots
    cfg = SimpleNamespace(state_bytes=lambda: 150 * 2**20)
    assert state_slots(cfg, 3000, 128) == (4, 750)
    assert state_slots(cfg, 100000, 8) == (8, 1350)
    assert state_slots(cfg, 100, 8)[0] == 1


def test_big_embedding_in_8_bits(tmp_path):
    def small(rows, tied=False):
        header, at = {}, 0
        for name in ("model.embed_tokens.weight",) + (() if tied else ("lm_head.weight",)):
            header[name] = {"dtype": "BF16", "shape": [rows, 1024], "data_offsets": [at, at + 2 * rows * 1024]}
            at += 2 * rows * 1024
        text = json.dumps(header).encode()
        (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text)
        return sizes(tmp_path)[1] / (rows * 1024)
    assert small(2**20) == 1.625 and small(2**20 - 1) == pytest.approx(2.625) and small(2**20, tied=True) == 2.625


def test_weights_missing(model):
    (model / "model.safetensors").unlink()
    with pytest.raises(ModelError, match="model.safetensors is missing"):
        choose(model, gpu="none")


def test_where_4bit_weights_go(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    snap = tmp_path / "hub/models--org--name/snapshots/0123456789abcdef"
    snap.mkdir(parents=True)
    want = tmp_path / "cache/ember/q4/org--name--0123456789ab.safetensors"
    assert q4file.default_path(snap) == want
    want.parent.mkdir(parents=True)
    want.write_bytes(b"")
    assert q4file.default_path(snap, reading=True) == want
