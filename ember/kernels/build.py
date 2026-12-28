"""Build Ember's compiled kernels ahead of time, for the wheel (Steps 85 and 116). No GPU needed.

    python -m ember.kernels.build cpu                 the C++ kernels, with `ziglang` for glibc 2.28 if it is installed, else g++
    python -m ember.kernels.build cuda [--archs ...]  the CUDA kernels, with nvcc
    python -m ember.kernels.build cuda --print FOLDER OUT      only the nvcc command (to run it in a container that has nvcc)
    python -m ember.kernels.build cuda --stamp        only the .json for a .so that is there already

Writes into ember/kernels/prebuilt/ (or $EMBER_KERNELS_DIR), next to each file the hash of the sources it was made from; a file
whose sources have changed since is not used.
"""
from __future__ import annotations

import argparse
import json
import shlex
import time
from pathlib import Path

from .. import kernels
from ..gpu import q4_marlin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cpu", "cuda"])
    ap.add_argument("--archs", default=q4_marlin.PREBUILT_ARCHS)
    ap.add_argument("--print", nargs=2, metavar=("FOLDER", "OUT"))
    ap.add_argument("--stamp", action="store_true")
    a = ap.parse_args()
    out, t0 = q4_marlin.prebuilt_dir(), time.time()
    if a.what == "cpu":
        zig = kernels.zig()
        so = out / kernels.CPU_NAME
        kernels.build_cpu(so, [*zig, "c++", "-target", "x86_64-linux-gnu.2.28", "-mcpu=x86_64_v3", "-fno-sanitize=undefined", "-s"] if zig else None)
        so.with_suffix(".sha256").write_text(kernels.cpu_sha256() + "\n")
    else:
        if a.print:
            return print(shlex.join(q4_marlin.nvcc_command(a.archs, a.print[1], folder=Path(a.print[0]))))
        so = out / f"{q4_marlin.NAME}.so"
        if not a.stamp:
            q4_marlin.build(so, a.archs)
        meta = {"archs": a.archs, "source_sha256": q4_marlin.source_sha256(), "binding_sha256": q4_marlin.binding_sha256()}
        so.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{so}: {so.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
