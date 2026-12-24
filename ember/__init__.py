"""A small, readable LLM inference engine built from scratch for learning."""

import os

from .env import adopt_old_names

adopt_old_names()                   # before any module reads its variables
# Triton 3.10 will turn this off unless it is set, and 3.9 warns about that at every start. The kernels were measured with it on.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from .engine import Chunk, Engine, GenerationStats  # noqa: E402
from .sampler import SamplingParams  # noqa: E402

__all__ = ["Engine", "Chunk", "GenerationStats", "SamplingParams"]
