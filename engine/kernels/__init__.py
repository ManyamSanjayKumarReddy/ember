"""Hand-written kernels.

ops():  C++ (W8A16, decode), compiled on first use. The first call takes ~30-60 s
        (it runs the C++ compiler); after that it is cached in ~/.cache/torch_extensions.
rust(): the Rust module `engine_rs` (Stage 7: W8A8 AVX-VNNI prefill), built with
        `pip install ./rust`. Optional: None if it isn't installed.
"""

from __future__ import annotations

import functools
from pathlib import Path

HERE = Path(__file__).resolve().parent


@functools.cache
def ops():
    from torch.utils.cpp_extension import load
    return load(
        name="engine_int8_linear",
        sources=[str(HERE / "int8_linear.cpp")],
        # -march=native: use every instruction this CPU has (AVX2, FMA, ...).
        # -fopenmp: at::parallel_for spreads work over threads with OpenMP.
        extra_cflags=["-O3", "-march=native", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )


@functools.cache
def mxfp4():
    """C++ for gpt-oss's 4-bit weights on the CPU (Step 104), compiled on first use like ops(). None where it cannot be
    compiled (a GPU box without ninja): engine/mxfp4.py then unpacks in PyTorch, slowly."""
    import sys
    from torch.utils.cpp_extension import load
    try:
        return load(name="engine_mxfp4", sources=[str(HERE / "mxfp4.cpp")],
                    extra_cflags=["-O3", "-march=native", "-fopenmp"], extra_ldflags=["-fopenmp"], verbose=False)
    except RuntimeError as e:
        print(f"warning: no C++ kernel for MXFP4 weights ({e}); using slow PyTorch", file=sys.stderr)
        return None


@functools.cache
def rust():
    try:
        import engine_rs
    except ImportError:
        return None
    # One worker per physical core: the second hyperthread of a P-core adds nothing to these
    # kernels and slowed 4-bit decode down (BUILD_LOG Step 40b: 12 threads 62 ms, 10 threads 54 ms).
    engine_rs.set_threads(physical_cores())
    return engine_rs


def physical_cores() -> int:
    """Number of physical cores (hyperthread siblings counted once)."""
    import glob
    import os
    sibling_sets = set()
    for f in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"):
        with open(f) as fh:
            sibling_sets.add(fh.read().strip())
    return len(sibling_sets) or os.cpu_count() or 1


def w8a8_available() -> str | None:
    """None if the W8A8 prefill kernel can run here, else the reason it can't."""
    mod = rust()
    if mod is None:
        return "the Rust kernels aren't built (run: pip install ./rust)"
    if not mod.has_avx_vnni():
        return "this CPU has no AVX-VNNI"
    return None
