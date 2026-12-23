"""Triton autotuning results kept on disk between runs (BUILD_LOG Step 71's fixes).

Our 4-bit and matrix-vector kernels are autotuned per shape on first use: every block size is timed, the fastest is
kept in the tuner's in-memory cache. On an L4 that took ~170 s of a 4-bit server's first requests (Step 70), and
again after every restart. Triton 3.3 has no on-disk cache for these choices, so this module keeps one:
`~/.cache/ember/autotune.json` ($XDG_CACHE_HOME respected; EMBER_AUTOTUNE_CACHE=0 turns it off), with one section per
GPU, Triton and PyTorch version, and entries {tuner name: {shape key: the chosen config}}. Since Step 77 a config is
written as what it is ("BLOCK_M=16 BLOCK_N=64 BLOCK_KP=32 | warps 4 | stages 3"), not its place in the list, so a
choice survives a list that was pruned or reordered (older files hold indices: still read).

Step 77: choices made on a GPU can also ship with Ember, in `engine/autotune_defaults.json` ({GPU name: section}),
used for every key the user's own file doesn't have (EMBER_AUTOTUNE_DEFAULTS=0: not used). Made from a server's
warm-up on that GPU with `python -m engine.autotune_cache export <autotune.json> [GPU name]`.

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


DEFAULTS = Path(__file__).with_name("autotune_defaults.json")
_defaults: dict | None = None


def _gpu() -> str:
    import torch
    return torch.cuda.get_device_name()


def _read_defaults() -> dict:
    """The shipped choices for this GPU (Step 77), or {}."""
    global _defaults
    if _defaults is None:
        _defaults = {}
        if os.environ.get("EMBER_AUTOTUNE_DEFAULTS", "1") != "0":
            try:
                _defaults = json.loads(DEFAULTS.read_text()).get(_gpu(), {})
            except (OSError, ValueError, RuntimeError, AssertionError):
                pass
    return _defaults


def _key_to_str(key: tuple) -> str:
    return json.dumps(list(key))


def describe(cfg) -> str:
    """A config as text: its block sizes, warps and stages (Step 77)."""
    kw = " ".join(f"{k}={v}" for k, v in cfg.kwargs.items())
    return f"{kw} | warps {cfg.num_warps} | stages {cfg.num_stages}"


def _find(tuner, choice):
    """The tuner's config for a saved choice: an index (files before Step 77) or a description."""
    if isinstance(choice, int):
        return tuner.configs[choice] if 0 <= choice < len(tuner.configs) else None
    return next((c for c in tuner.configs if describe(c) == choice), None)


def attach(name: str, tuner) -> None:
    """Register a tuner; restore its saved choices, then the shipped ones for keys still missing (Step 77). A choice
    whose config is no longer in the list is ignored (the shape is tuned again)."""
    if not _enabled():
        return
    _tuners[name] = tuner
    for source in (_read_defaults().get(name, {}), _read().get(name, {})):     # the user's own win
        for k, choice in source.items():
            cfg = _find(tuner, choice)
            if cfg is not None:
                tuner.cache[tuple(json.loads(k))] = cfg


def table(name: str) -> dict:
    """A dict of choices kept on disk under `name` (Step 72: 4-bit kernel or unpack per shape); fill it, save()
    writes it. With the cache off, an empty dict that is never saved."""
    if name not in _tables:
        _tables[name] = {**_read_defaults().get(name, {}), **_read().get(name, {})} if _enabled() else {}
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
        entries[name] = {_key_to_str(k): describe(c) for k, c in tuner.cache.items()}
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


def export(src: str, gpu: str | None = None, dst: Path = DEFAULTS) -> dict:
    """Step 77: put the section of `src` (an autotune.json) for `gpu` (default: its only GPU) into the shipped
    defaults, keyed by the GPU's name alone, merged with what is shipped (Step 81). Entries saved as indices (before
    Step 77) are skipped."""
    whole = json.loads(Path(src).read_text())
    sections = {k: v for k, v in whole.items() if gpu is None or k.split(" | ")[0] == gpu}
    if len(sections) != 1:
        raise SystemExit(f"pick one GPU: {[k.split(' | ')[0] for k in whole]}")
    (section_name, section), = sections.items()
    clean = {name: {k: v for k, v in entries.items() if not isinstance(v, int)} for name, entries in section.items()}
    try:
        shipped = json.loads(dst.read_text())
    except (OSError, ValueError):
        shipped = {}
    gpu_name = section_name.split(" | ")[0]
    merged = shipped.get(gpu_name, {})          # Step 81: merge, so tables this run never met are kept
    for name, entries in clean.items():
        merged[name] = {**merged.get(name, {}), **entries}
    shipped[gpu_name] = merged
    dst.write_text(json.dumps(shipped, indent=1, sort_keys=True) + "\n")
    return {name: len(v) for name, v in merged.items()}


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "export":
        print(export(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    else:
        print("usage: python -m engine.autotune_cache export <autotune.json> [GPU name]")
