"""Step 116: what a machine without our build tools gets to see."""
import json
import os

import pytest

from ember.loading import choose
from ember.kernels import compiler
from ember import kernels
from ember.loading.hub import ModelError


def test_compiler_for_triton(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("CC", "")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(kernels, "zig", lambda: None)
    assert "pip install ziglang" in compiler.missing()
    monkeypatch.setattr(kernels, "zig", lambda: ["/my python/bin/python", "-m", "ziglang"])
    monkeypatch.setattr(compiler.sysconfig, "get_paths", lambda: {"include": str(tmp_path)})
    assert "Python.h" in compiler.missing()
    (tmp_path / "Python.h").touch()
    assert compiler.missing() is None
    cc = os.environ["CC"]
    assert os.access(cc, os.X_OK) and "'/my python/bin/python' -m ziglang cc -w \"$@\"" in open(cc).read()


def test_old_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(kernels, "cpu_too_old", lambda: "this CPU has no AVX2")
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "hidden_size": 8, "intermediate_size": 8, "num_attention_heads": 2, "num_hidden_layers": 1,
        "vocab_size": 8, "rms_norm_eps": 1e-5, "max_position_embeddings": 64}))
    monkeypatch.setattr(choose, "sizes", lambda folder: (100, 50, False))
    c = choose.choose(tmp_path, device="cpu")
    assert c.quant == "none" and "AVX2" in c.why
    with pytest.raises(ModelError, match="AVX2"):
        choose.choose(tmp_path, device="cpu", quant="int8")


def test_no_triton():
    """`pip install ember-llm` for the CPU brings no Triton (Step 117: `ember serve` crashed there)."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    folder = root / "models/SmolLM2-135M-Instruct"
    if not folder.exists():
        pytest.skip("no models/SmolLM2-135M-Instruct")
    code = f"""
import sys
sys.modules["triton"] = None                    # `import triton` raises ImportError
from fastapi.testclient import TestClient
from ember import Engine
from ember.server.app import create_app
for quant in ("int8", "none"):
    engine = Engine({str(folder)!r}, quant=quant, kv_cache_mb=64, sleepable=True, draft="ngram")
    with TestClient(create_app(engine)) as c:
        ask = dict(messages=[dict(role="user", content="Say hi")], max_tokens=5)
        for more in (dict(temperature=0), dict(temperature=1, top_k=5, top_p=0.9, min_p=0.01, repetition_penalty=1.2)):
            assert c.post("/v1/chat/completions", json=ask | more).status_code == 200
        name = c.get("/v1/models").json()["data"][0]["id"]
        assert c.post(f"/v1/models/{{name}}/sleep").status_code == 200
        assert c.post("/v1/chat/completions", json=ask).status_code == 200
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=root, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
