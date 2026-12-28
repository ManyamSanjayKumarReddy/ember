"""Step 71's fixes: autotuning choices survive a restart (ember/gpu/autotune.py). No GPU needed.

    python tests/gpu/test_autotune_cache.py
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.gpu import autotune as ac  # noqa: E402


import triton  # noqa: E402

# On a real GPU the shipped choices for it (ember/gpu/autotune_defaults.json) would fill these tests' tables: pretend to
# be a GPU without any (test_defaults makes its own).
ac._gpu = lambda: "fake GPU"
ac._defaults = None


class FakeTuner:
    def __init__(self, n, start=0):
        self.configs = [triton.Config({"BLOCK_N": 16 * (i + 1)}, num_warps=4, num_stages=3)
                        for i in range(start, start + n)]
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
        # Step 77: a pruned / reordered list still finds the chosen config (saved as what it is, not its index)
        ac._tuners.clear()
        ac._loaded = None
        d = FakeTuner(3, start=1)           # configs 1..3 of the old list: config 0 is gone
        ac.attach("q4_mm/2/small/32", d)
        assert d.cache == {(1, 1536, 8960, 32, "torch.bfloat16"): d.configs[1]}, d.cache
        # another GPU's section is kept apart
        ac._section = lambda: "other GPU | triton x | torch y"
        ac._tuners.clear()
        ac._loaded = None
        c = FakeTuner(4)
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


def test_defaults():
    """Step 77: shipped choices for a GPU fill in what the user's own file lacks; the user's own win; an index-only
    file (before Step 77) still loads."""
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["XDG_CACHE_HOME"] = tmp
        ac._section = lambda: "fake GPU | triton x | torch y"
        ac._gpu = lambda: "fake GPU"
        old_file = Path(tmp) / "old.json"
        old_file.write_text('{"fake GPU | triton old | torch old": {"gemv": {"[1, 2]": "BLOCK_N=32 | warps 4 | '
                            'stages 3", "[3, 4]": "BLOCK_N=48 | warps 4 | stages 3", "[5, 6]": 1}, '
                            '"q4_unpack_or_kernel": {"a": "unpack"}}}')
        dst = Path(tmp) / "defaults.json"
        counts = ac.export(str(old_file), dst=dst)
        assert counts == {"gemv": 2, "q4_unpack_or_kernel": 1}, counts       # the index entry is skipped
        ac.DEFAULTS = dst
        ac._defaults = None
        ac._tuners.clear()
        ac._tables.clear()
        ac._loaded = {"gemv": {"[3, 4]": "BLOCK_N=16 | warps 4 | stages 3", "[7, 8]": 0}}     # the user's own file
        t = FakeTuner(4)
        ac.attach("gemv", t)
        assert t.cache == {(1, 2): t.configs[1], (3, 4): t.configs[0], (7, 8): t.configs[0]}, t.cache
        assert ac.table("q4_unpack_or_kernel") == {"a": "unpack"}
        ac._tuners.clear()
        ac._tables.clear()
        ac._loaded = None
        print("  shipped defaults fill gaps, the user's own choices win, old index entries still load")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
