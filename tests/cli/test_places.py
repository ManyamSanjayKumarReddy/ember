"""Step 131: which disk has room, and what the user is told."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember import places, screen


def test_roomy(monkeypatch, tmp_path):
    a = tmp_path / "with space"
    a.mkdir()
    mounts = tmp_path / "mounts"
    escaped = str(a).replace(" ", "\\040")
    mounts.write_text(f"/dev/a / ext4 rw 0 0\ntmpfs {tmp_path} tmpfs rw 0 0\n/dev/b {tmp_path} ext4 ro 0 0\n/dev/c {escaped} ext4 rw 0 0\n/dev/d /gone xfs rw 0 0\n")
    monkeypatch.setattr(places, "LIKELY", ())
    where, free, ours = places.roomy(1, str(mounts))
    assert where == a and free > 0 and ours
    b = tmp_path / "data"
    b.mkdir()
    for likely in (a, b):                                   # equal room: the one with a usual name
        monkeypatch.setattr(places, "LIKELY", (str(likely),))
        mounts.write_text(f"none {escaped} 9p rw 0 0\nnone {b} 9p rw 0 0\n")
        assert places.roomy(1, str(mounts))[0] == likely
    assert places.roomy(2**60, str(mounts)) is None and places.roomy(1, "/nothing") is None


@pytest.mark.parametrize("ours", [True, False])
def test_message_has_the_command(monkeypatch, ours):
    monkeypatch.setattr(places, "roomy", lambda need: (Path("/data"), 189 * 10**9, ours))
    m = places.no_room("org/m", 13_800_000_000, Path("/"))
    assert "13.8 GB" in m and "export EMBER_MODELS_DIR=/data/models" in m and "models-dir: /data/models" in m and ("sudo mkdir" in m) != ours
    monkeypatch.setattr(places, "roomy", lambda need: None)
    assert "--models-dir" in places.no_room("org/m", 1, Path("/"))


def test_models_dir(monkeypatch, tmp_path):
    from ember.quant.q4file import cache_path
    monkeypatch.setenv("EMBER_MODELS_DIR", "")
    assert places.models_dir() is None and "q4" in str(cache_path("/m"))
    places.use(str(tmp_path))
    assert places.hub_cache() == tmp_path and cache_path("/m").parent == tmp_path / "ember-q4"


def test_bar():
    now = [0.0]
    b = screen.Bar(2 * 10**9, clock=lambda: now[0])
    b.text(10**9 // 2)                                      # half a GB was there from before: it does not count as speed
    now[0] = 5.0
    assert b.text(10**9) == "1.0 GB of 2.0 GB, 100 MB/s, 10 s left"
    now[0] = 60.0
    b.text(10**9)
    assert b.text(10**9) == "1.0 GB of 2.0 GB"              # nothing came for a while: no made-up time
