"""Step 113: models by name. No network: the Hub is played by a table of files."""
import json
import shutil
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

from ember.loading import hub

LLAMA = {"architectures": ["LlamaForCausalLM"]}
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja")


def fake_hub(monkeypatch, tmp_path, files: dict[str, int], config: dict = LLAMA, error: Exception | None = None):
    """A repo with these files; snapshot_download notes what it was asked for."""
    import huggingface_hub as h
    asked = {}
    (tmp_path / "config.json").write_text(json.dumps(config))

    def info(self, repo, revision=None, **kw):
        if error:
            raise error
        return SimpleNamespace(sha="c0ffee", siblings=[SimpleNamespace(rfilename=f, size=n) for f, n in files.items()])

    def snapshot(repo, revision=None, allow_patterns=None, local_files_only=False, cache_dir=None):
        if local_files_only:
            raise FileNotFoundError
        asked.update(repo=repo, revision=revision, files=allow_patterns)
        return str(tmp_path)
    monkeypatch.setattr(h.HfApi, "model_info", info)
    monkeypatch.setattr(h, "snapshot_download", snapshot)
    monkeypatch.setattr(h, "hf_hub_download", lambda repo, f, revision=None, cache_dir=None: str(tmp_path / f))
    return asked


def refused(name: str) -> str:
    with pytest.raises(hub.ModelError) as e:
        hub.resolve(name)
    return str(e.value)


def test_only_what_is_needed(monkeypatch, tmp_path):
    files = dict.fromkeys(FILES, 10) | {"model-00001-of-00002.safetensors": 5, "model-00002-of-00002.safetensors": 5, "model.safetensors.index.json": 1,
                                        "consolidated.safetensors": 10, "pytorch_model.bin": 10, "onnx/model.onnx": 10, "original/model.safetensors": 10, "README.md": 1}
    asked = fake_hub(monkeypatch, tmp_path, files)
    path, name = hub.resolve("some/model@v2")
    assert (path, name) == (str(tmp_path), "some/model") and asked["revision"] == "v2"
    assert set(asked["files"]) == {*FILES, "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"}


def test_gguf_repos(monkeypatch, tmp_path):
    parts = [f"big-q8_0-0000{i}-of-00002.gguf" for i in (1, 2)]
    asked = fake_hub(monkeypatch, tmp_path, dict.fromkeys(["m-q4_k_m.gguf", "m-q2_k.gguf", "mmproj-q4_k_m.gguf", *parts], 5))
    assert hub.resolve("some/m-GGUF") == (str(tmp_path / "m-q4_k_m.gguf"), None) and asked["files"] == ["m-q4_k_m.gguf"]
    assert hub.resolve("some/m-GGUF:Q8_0")[0].endswith(parts[0]) and asked["files"] == parts
    assert "m-q2_k.gguf" in refused("some/m-GGUF:q5_0")


def test_refused_before_the_download(monkeypatch, tmp_path):
    files = dict.fromkeys(FILES, 10) | {"model.safetensors": 5}
    asked = fake_hub(monkeypatch, tmp_path, files, {"architectures": ["GemmaForCausalLM"]})
    assert "GemmaForCausalLM" in refused("a/b") and "Qwen2ForCausalLM" in refused("a/b")
    fake_hub(monkeypatch, tmp_path, files, LLAMA | {"quantization_config": {"quant_method": "awq"}})
    assert "AWQ" in refused("a/b")
    fake_hub(monkeypatch, tmp_path, dict.fromkeys(FILES, 10) | {"pytorch_model.bin": 5})
    assert ".bin" in refused("a/b")
    fake_hub(monkeypatch, tmp_path, {"config.json": 1, "model.safetensors": 5})
    assert "tokenizer.json" in refused("a/b")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: namedtuple("U", "free")(10**9))
    fake_hub(monkeypatch, tmp_path, dict.fromkeys(FILES, 10) | {"model.safetensors": 3 * 10**9})
    assert "3.0 GB on disk" in refused("a/b")
    assert not asked


def test_errors(monkeypatch, tmp_path):
    from huggingface_hub import errors as E
    r = SimpleNamespace(status_code=403, headers={}, request=None)

    def http(cls):
        e = cls.__new__(cls)
        Exception.__init__(e, "x")
        e.response = r
        return e
    for error, text in ((http(E.GatedRepoError), "hf auth login"), (http(E.RepositoryNotFoundError), "no model of that name"),
                        (http(E.RevisionNotFoundError), "not this revision"), (ConnectionError(), "no connection")):
        fake_hub(monkeypatch, tmp_path, {}, error=error)
        assert text in refused("a/b"), text


def test_local_paths_win(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = Path("org/model")
    folder.mkdir(parents=True)
    assert "without a config.json" in refused("org/model")
    (folder / "config.json").write_text(json.dumps(LLAMA))
    assert hub.resolve("org/model") == ("org/model", None)
    Path("org/x.gguf").write_bytes(b"")
    assert hub.resolve("org/x.gguf") == ("org/x.gguf", None)
    for bad in ("./nothing", "org/none.gguf", "word"):
        assert "Give a folder" in refused(bad)
