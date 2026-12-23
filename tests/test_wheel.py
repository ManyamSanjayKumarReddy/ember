"""Step 116: what a machine without our build tools gets to see."""
import json
import os

import pytest

from ember import choose, compiler, kernels
from ember.hub import ModelError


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
    assert os.access(cc, os.X_OK) and "'/my python/bin/python' -m ziglang cc \"$@\"" in open(cc).read()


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
