"""4-bit weights saved to a file (BUILD_LOG Step 66).

`ember/q4.safetensors`, in a subfolder of the model's folder, holds every 4-bit matrix of `Transformer.to_4bit` as three
tensors: `<name>.q` (uint8 [N, K/2], two weights per byte), `<name>.scale` and `<name>.min` (fp16 [N, K/group]).
Names: `layers.<i>.wqkv`, `layers.<i>.wo`, `layers.<i>.w_gate_up`, `layers.<i>.w_down` (the engine's fused
matrices) and `lm_head` if it is 4-bit. The norms, biases and the embedding still come from the model's files.

The metadata (all strings, as safetensors wants) says how the file was made and for which model:
format, version, group, method, calib_tokens, lm_head ("1"/"0") and config_sha256, a hash of the model's
config.json, so the file is never used with another model.

    python -m engine quantize --model models/Qwen2.5-1.5B-Instruct --device cuda [--lm-head]
    python -m engine serve --model models/Qwen2.5-1.5B-Instruct --device cuda --dtype bfloat16 --quant q4
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# A subfolder (Step 71's fixes): model loaders such as vLLM read every *.safetensors at the top of a model folder, and
# refused to start on our names when the file sat there as ember-q4.safetensors (Step 70). That name still loads.
FILE_NAME = "ember/q4.safetensors"
OLD_FILE_NAME = "ember-q4.safetensors"
FORMAT, VERSION = "ember-q4", "1"
NAMES = ("wqkv", "wo", "w_gate_up", "w_down")


def config_sha(model_dir: str | Path) -> str:
    return hashlib.sha256((Path(model_dir) / "config.json").read_bytes()).hexdigest()


def default_path(model_dir: str | Path, reading: bool = False) -> Path:
    """Where quantize writes; when reading, a file under the old name is found too (with a note)."""
    new, old = Path(model_dir) / FILE_NAME, Path(model_dir) / OLD_FILE_NAME
    if reading and not new.exists() and old.exists():
        import sys
        print(f"note: using {old}; other tools (e.g. vLLM) may try to load it as part of the model. "
              f"Move it to {new}.", file=sys.stderr)
        return old
    return new


def save(model, model_dir: str | Path, path: str | Path | None = None, calib_tokens: int = 0) -> Path:
    """Writes the 4-bit matrices of `model` (after `to_4bit`). Returns the file's path."""
    from .gpu_q4 import Q4Weight
    path = Path(path) if path else default_path(model_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors, groups, methods = {}, set(), set()

    def put(name: str, w) -> None:
        if not isinstance(w, Q4Weight):
            raise ValueError(f"{name} is not 4-bit: run model.to_4bit() first")
        for part, t in zip(("q", "scale", "min"), w.packed()):
            tensors[f"{name}.{part}"] = t.cpu().contiguous()
        groups.add(w.group)
        methods.add(w.method)

    for i, L in enumerate(model.layers):
        for n in NAMES:
            put(f"layers.{i}.{n}", getattr(L, n))
    head4 = isinstance(model.lm_head, Q4Weight)
    if head4:
        put("lm_head", model.lm_head)
    meta = {"format": FORMAT, "version": VERSION, "group": ",".join(str(g) for g in sorted(groups)),
            "method": ",".join(sorted(methods)), "calib_tokens": str(calib_tokens), "lm_head": "1" if head4 else "0",
            "config_sha256": config_sha(model_dir), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata=meta)
    tmp.replace(path)                     # never a half-written file under the real name
    return path


def read_meta(path: str | Path) -> dict:
    with safe_open(str(path), framework="pt") as f:
        return dict(f.metadata() or {})


def one_layout(w) -> bool:
    """Step 100: on a GPU with our CUDA kernel, the weights lie there once, in its order. EMBER_Q4_LAYOUTS=all: in up to
    three, as before."""
    from . import q4_marlin
    return (os.environ.get("EMBER_Q4_LAYOUTS") != "all" and w.device.type == "cuda" and w.dtype == torch.bfloat16
            and q4_marlin.supports(w.shape, w.group) and q4_marlin.available() is None)


def load(path: str | Path, model_dir: str | Path, device: torch.device | str = "cpu",
         dtype: torch.dtype = torch.bfloat16) -> tuple[dict, dict]:
    """Returns ({name: Q4Weight on `device`}, metadata). Refuses a file made for another model or format."""
    from .gpu_q4 import Q4Weight
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no 4-bit weights at {path}: make them with\n"
                                f"    python -m engine quantize --model {model_dir} [--device cuda]")
    meta = read_meta(path)
    if meta.get("format") != FORMAT or meta.get("version") != VERSION:
        raise ValueError(f"{path} is not an {FORMAT} v{VERSION} file (metadata {meta})")
    if meta.get("config_sha256") != config_sha(model_dir):
        raise ValueError(f"{path} was made for another model (its config.json differs from {model_dir}'s)")
    out = {}
    with safe_open(str(path), framework="pt", device=str(device)) as f:
        names = sorted({k.rsplit(".", 1)[0] for k in f.keys()})
        for name in names:
            q, s, m = (f.get_tensor(f"{name}.{part}") for part in ("q", "scale", "min"))
            group = 2 * q.shape[1] // s.shape[1]
            w = out[name] = Q4Weight.from_packed(q, s, m, group, meta.get("method", "?"), dtype)
            if one_layout(w):
                w.to_single()
            del q, s, m
    return out, meta
