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
def rust():
    try:
        import engine_rs
    except ImportError:
        return None
    return engine_rs


def w8a8_available() -> str | None:
    """None if the W8A8 prefill kernel can run here, else the reason it can't."""
    mod = rust()
    if mod is None:
        return "the Rust kernels aren't built (run: pip install ./rust)"
    if not mod.has_avx_vnni():
        return "this CPU has no AVX-VNNI"
    return None
