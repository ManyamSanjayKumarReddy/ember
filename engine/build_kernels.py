"""Step 85: build Ember's CUDA kernel ahead of time, for the images (no GPU needed).

    python -m engine.build_kernels [--out DIR] [--archs "8.0;8.6;8.9;9.0+PTX"]

Writes DIR/ember_q4_marlin.so (default engine/kernels/prebuilt/) and ember_q4_marlin.json with the torch and CUDA
versions and the .cu's hash; engine/q4_marlin.py loads it only under that same torch and source.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from engine import q4_marlin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=q4_marlin.prebuilt_dir())
    ap.add_argument("--archs", default=q4_marlin.PREBUILT_ARCHS)
    a = ap.parse_args()
    work = a.out / "build"
    t0 = time.time()
    q4_marlin.build(out=work, archs=a.archs, verbose=False)
    shutil.copy2(work / f"{q4_marlin.NAME}.so", a.out / f"{q4_marlin.NAME}.so")
    shutil.rmtree(work)
    meta = {"torch": torch.__version__, "cuda": torch.version.cuda, "archs": a.archs,
            "source_sha256": q4_marlin.source_sha256()}
    (a.out / f"{q4_marlin.NAME}.json").write_text(json.dumps(meta, indent=1))
    print(f"built {a.out / (q4_marlin.NAME + '.so')} in {time.time() - t0:.0f} s: {meta}")


if __name__ == "__main__":
    main()
