"""A C compiler for Triton (BUILD_LOG Step 116).

For each GPU kernel Triton writes a small C launcher and compiles it on first use: with $CC, gcc or clang. A machine that only runs
models may have none. The package `ziglang` (`pip install 'ember-llm[gpu]'`) is a whole C compiler in a wheel; Triton wants the path of one
program, so it gets a two-line script that starts it.
"""
from __future__ import annotations

import os
import shlex
import shutil
import sys
import sysconfig
from pathlib import Path


def missing() -> str | None:
    """Sets $CC if needed. None if Triton can compile, else what to do."""
    from ..kernels import cache_dir, zig
    if not (os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")):
        if not zig():
            return ("Ember's GPU kernels need a C compiler on first use, and this machine has none. Install one with "
                    "`pip install ziglang` or `apt install gcc`")
        cc = cache_dir() / "bin" / "cc"
        text = f'#!/bin/sh\nexec {shlex.join(zig())} cc -w "$@"\n'
        if not cc.exists() or cc.read_text() != text:
            cc.parent.mkdir(parents=True, exist_ok=True)
            tmp = cc.with_name(f"cc.{os.getpid()}")
            tmp.write_text(text)
            tmp.chmod(0o755)
            tmp.replace(cc)
        os.environ["CC"] = str(cc)
    header = Path(sysconfig.get_paths()["include"]) / "Python.h"
    if not header.exists():
        v = f"{sys.version_info.major}.{sys.version_info.minor}"
        return (f"Ember's GPU kernels are compiled on first use, and that needs Python's header files ({header} is missing). Install them with "
                f"`apt install python{v}-dev`, or use a Python from uv, conda or python.org, which has them")
    return None
