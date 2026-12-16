"""Triton autotuning results kept on disk between runs (BUILD_LOG Step 71's fixes).

Our 4-bit and matrix-vector kernels are autotuned per shape on first use: every block size is timed, the fastest is
kept in the tuner's in-memory cache. On an L4 that took ~170 s of a 4-bit server's first requests (Step 70), and
again after every restart. Triton 3.3 has no on-disk cache for these choices, so this module keeps one:
`~/.cache/ember/autotune.json` ($XDG_CACHE_HOME respected; EMBER_AUTOTUNE_CACHE=0 turns it off), with one section per
GPU, Triton and PyTorch version, and entries {tuner name: {shape key: index of the chosen config}}.

    tuner = triton.autotune(configs=..., key=[...])(kernel)
    autotune_cache.attach("q4_mm/2/small/32", tuner)      # loads earlier choices for this GPU
    ...
    autotune_cache.save()                                 # also runs at exit
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path

_tuners: dict = {}          # name -> autotuner
_tables: dict = {}          # name -> {str key: JSON value}: other choices made by timing (Step 72)
_loaded: dict | None = None


def _enabled() -> bool:
    return os.environ.get("EMBER_AUTOTUNE_CACHE", "1") != "0"


def path() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "ember" / "autotune.json"


def _section() -> str:
    import torch
    import triton
    return f"{torch.cuda.get_device_name()} | triton {triton.__version__} | torch {torch.__version__}"


def _read() -> dict:
    global _loaded
    if _loaded is None:
        try:
            _loaded = json.loads(path().read_text()).get(_section(), {})
        except (OSError, ValueError, RuntimeError):     # no file, a broken one, or no GPU
            _loaded = {}
    return _loaded


def _key_to_str(key: tuple) -> str:
    return json.dumps(list(key))


def attach(name: str, tuner) -> None:
    """Register a tuner; restore its saved choices (a choice whose config no longer exists is ignored)."""
    if not _enabled():
        return
    _tuners[name] = tuner
    for k, i in _read().get(name, {}).items():
        if 0 <= i < len(tuner.configs):
            tuner.cache[tuple(json.loads(k))] = tuner.configs[i]


def table(name: str) -> dict:
    """A dict of choices kept on disk under `name` (Step 72: 4-bit kernel or unpack per shape); fill it, save()
    writes it. With the cache off, an empty dict that is never saved."""
    if name not in _tables:
        _tables[name] = dict(_read().get(name, {})) if _enabled() else {}
    return _tables[name]


def save() -> None:
    """Write every registered tuner's choices (merged with what the file holds for other GPUs and versions)."""
    if not _enabled() or not (_tuners or _tables):
        return
    try:
        section = _section()
    except RuntimeError:               # no GPU: choices are per GPU, nothing to file them under
        return
    entries = {name: dict(t) for name, t in _tables.items()}
    for name, tuner in _tuners.items():
        index = {id(c): i for i, c in enumerate(tuner.configs)}
        entries[name] = {_key_to_str(k): index[id(c)] for k, c in tuner.cache.items() if id(c) in index}
    try:
        p = path()
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            whole = json.loads(p.read_text())
        except (OSError, ValueError):
            whole = {}
        whole[section] = {**whole.get(section, {}), **entries}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(whole, indent=1))
        tmp.replace(p)
    except OSError:
        pass                    # a read-only home: tuning simply happens again next time


atexit.register(save)
