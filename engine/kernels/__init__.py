"""Hand-written C++ kernels, compiled on first use.

The first import takes ~30-60 s (it runs the C++ compiler); after that the
compiled library is cached in ~/.cache/torch_extensions and loads instantly.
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
