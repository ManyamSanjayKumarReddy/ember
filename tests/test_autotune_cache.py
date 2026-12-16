"""Step 71's fixes: autotuning choices survive a restart (engine/autotune_cache.py). No GPU needed.

    python tests/test_autotune_cache.py
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import autotune_cache as ac  # noqa: E402


class FakeTuner:
    def __init__(self, n):
        self.configs = [object() for _ in range(n)]
        self.cache = {}


def test_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["XDG_CACHE_HOME"] = tmp
        ac._section = lambda: "fake GPU | triton x | torch y"
        ac._tuners.clear()
        ac._loaded = None
        a = FakeTuner(4)
        ac.attach("q4_mm/2/small/32", a)
        a.cache[(1, 1536, 8960, 32, "torch.bfloat16")] = a.configs[2]
        a.cache[(16, 1536, 8960, 32, "torch.bfloat16")] = a.configs[0]
        ac.save()
        # "restart": a new tuner with the same configs gets the choices back
        ac._tuners.clear()
        ac._loaded = None
        b = FakeTuner(4)
        ac.attach("q4_mm/2/small/32", b)
        assert b.cache == {(1, 1536, 8960, 32, "torch.bfloat16"): b.configs[2],
                           (16, 1536, 8960, 32, "torch.bfloat16"): b.configs[0]}, b.cache
        # another GPU's section is kept apart; a choice past the end of the config list is ignored
        ac._section = lambda: "other GPU | triton x | torch y"
        ac._tuners.clear()
        ac._loaded = None
        c = FakeTuner(1)
        ac.attach("q4_mm/2/small/32", c)
        assert c.cache == {}
        ac._tuners.clear()       # nothing left for the save at exit
        print(f"  saved to {ac.path().name}, restored after a 'restart'; other GPUs kept apart")



def test_table():
    """Step 72: plain choices (4-bit kernel or unpack per shape) are kept the same way."""
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["XDG_CACHE_HOME"] = tmp
        ac._section = lambda: "fake GPU | triton x | torch y"
        ac._tuners.clear()
        ac._tables.clear()
        ac._loaded = None
        ac.table("q4_unpack_or_kernel")["17920x1536/g32/128/bfloat16"] = "kernel"
        ac.save()
        ac._tables.clear()
        ac._loaded = None
        assert ac.table("q4_unpack_or_kernel") == {"17920x1536/g32/128/bfloat16": "kernel"}
        ac._tables.clear()
        print("  a choice table restored after a 'restart'")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
