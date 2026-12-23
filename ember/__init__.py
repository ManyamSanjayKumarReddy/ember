"""A small, readable LLM inference engine built from scratch for learning."""

from .env import adopt_old_names

adopt_old_names()                   # before any module reads its variables

from .engine import Chunk, Engine, GenerationStats  # noqa: E402
from .sampler import SamplingParams  # noqa: E402

__all__ = ["Engine", "Chunk", "GenerationStats", "SamplingParams"]
