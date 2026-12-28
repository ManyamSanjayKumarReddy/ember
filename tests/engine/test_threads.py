"""Step 74: thread count respects a container's CPU quota."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.engine.threads import cpus_allowed, detect_threads


def test_quota(tmp_path):
    (tmp_path / "cpu.max").write_text("400000 100000\n")
    assert cpus_allowed(str(tmp_path)) <= 4
    (tmp_path / "cpu.max").write_text("150000 100000\n")
    assert cpus_allowed(str(tmp_path)) <= 2
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert cpus_allowed(str(tmp_path)) >= 1


def test_v1(tmp_path):
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu/cpu.cfs_quota_us").write_text("200000")
    (tmp_path / "cpu/cpu.cfs_period_us").write_text("100000")
    assert cpus_allowed(str(tmp_path)) <= 2


def test_detect():
    assert 1 <= detect_threads() <= cpus_allowed()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            if fn.__code__.co_argcount:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
    print("OK")
