"""Where large files go (BUILD_LOG Step 131): the setting `models-dir`, and which disk has room."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

KINDS = {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "nfs", "nfs4", "fuseblk", "virtiofs", "ceph", "lustre", "gpfs", "9p"}      # 9p: gVisor and WSL
LIKELY = ("/data", "/workspace", "/scratch", "/mnt", "/media", "/home")      # before a mount with another name: that may be shared or slow
NOT = ("/boot", "/snap", "/proc", "/sys", "/dev", "/run", "/etc", "/usr", "/var/lib/docker", "/var/snap")


def models_dir() -> Path | None:
    """The setting `models-dir`; it travels as EMBER_MODELS_DIR, so that every command and every process sees the same."""
    d = os.environ.get("EMBER_MODELS_DIR")
    return Path(d).expanduser().absolute() if d else None


def use(folder: str | None) -> None:
    if folder:
        os.environ["EMBER_MODELS_DIR"] = str(Path(folder).expanduser().absolute())


def hub_cache() -> Path:
    from huggingface_hub import constants
    return models_dir() or Path(constants.HF_HUB_CACHE)


def ember_cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ember"


def packed_dir() -> Path:
    """4-bit weights Ember made of a model that is not in a folder of the user's."""
    d = models_dir()
    return d / "ember-q4" if d else ember_cache() / "q4"


def free(path: Path) -> int:
    """Bytes free where `path` is, or will be."""
    path = Path(path).absolute()
    return shutil.disk_usage(next(p for p in (path, *path.parents) if p.exists())).free


def roomy(need: int, mounts: str = "/proc/mounts") -> tuple[Path, int, bool] | None:
    """(where, bytes free, may we write there) of a disk that has `need`: first those we may write to, then those with a usual name, then the largest."""
    found = []
    try:
        lines = Path(mounts).read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        _, where, kind, options = line.split()[:4]
        where = Path(where.encode().decode("unicode_escape"))
        if kind not in KINDS or "ro" in options.split(",") or str(where) == "/" or any(where == Path(n) or Path(n) in where.parents for n in NOT):
            continue
        try:
            if where.is_dir() and (n := shutil.disk_usage(where).free) >= need:
                likely = any(where == Path(p) or Path(p) in where.parents for p in LIKELY)
                found.append((os.access(where, os.W_OK), likely, n, where))
        except OSError:
            continue
    if not found:
        return None
    ours, _, n, where = max(found)
    return where, n, ours


def no_room(name: str, need: int, disk: Path) -> str:
    """The message when a model does not fit where it would go, with the command that helps."""
    gb = lambda n: f"{n / 1e9:.1f} GB"  # noqa: E731
    text = f"{name} needs {gb(need)} on disk, and {disk} has only {gb(free(disk))} free."
    other = roomy(need + 2**30)
    if other is None:
        return f"{text} Free some space, or name a folder on another disk: --models-dir /other/disk/models"
    where, n, ours = other
    folder = where / "models"
    make = "" if ours else f"\n    sudo mkdir -p {folder} && sudo chown $USER {folder}"
    return (f"{text}\n\n  {where} has {gb(n)} free. To use it, put this before the same command:\n{make}\n    export EMBER_MODELS_DIR={folder}\n\n"
            f"  or, to keep it, write in your settings file:  models-dir: {folder}")
