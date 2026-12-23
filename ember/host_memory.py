"""RAM and the file behind it (BUILD_LOG Step 95): how much RAM is left, and where a sleeping model goes without it."""
from __future__ import annotations

import ctypes
import mmap
import os
import shutil
import tempfile
import threading
from pathlib import Path

import torch

DISK_RESERVE = 2**30            # never fill the disk further than this


def _cgroup(name: str) -> int | None:
    try:
        return int(Path("/sys/fs/cgroup", name).read_text())
    except (OSError, ValueError):               # no such file, or "max"
        return None


def ram() -> tuple[int, int]:
    """(bytes a process can still use without swapping, bytes there are). In a container, its own limit counts."""
    with open("/proc/meminfo") as f:
        m = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in f}
    free, total = m["MemAvailable"], m["MemTotal"]
    limit, used = _cgroup("memory.max"), _cgroup("memory.current")
    if limit is not None and used is not None and limit < total:
        with open("/sys/fs/cgroup/memory.stat") as f:       # file pages it could drop don't count as used
            files = next((int(x.split()[1]) for x in f if x.startswith("inactive_file ")), 0)
        free, total = min(free, limit - used + files), limit
    return max(0, free), total


def free_ram_mb() -> int:
    return ram()[0] // 2**20


def sleep_dir() -> Path:
    return Path(os.environ.get("EMBER_SLEEP_DIR") or
                Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ember")


def trim() -> None:
    """Memory this process has freed goes back to Linux. The C library keeps some for later: 620 MB of it after a
    GGUF file was repacked."""
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except AttributeError:                      # not glibc
        pass


def read_ahead(address: int, n: int, threads: int = 4, step: int = 2**25):
    """Bring a mapped file's pages in, in the background. One thread reading at a time, as page faults do, does not
    keep an SSD busy. Returns a function that stops it and waits until it has."""
    madvise = ctypes.CDLL(None).madvise         # called without the GIL
    madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    POPULATE_READ = 22                          # Linux 5.14; older: an error, and page faults do the work
    parts = iter(range(0, n, step))
    lock = threading.Lock()

    def run():
        while True:
            with lock:
                a = next(parts, None)
            if a is None or madvise(address + a, min(step, n - a), POPULATE_READ):
                return
    ts = [threading.Thread(target=run, daemon=True, name="read-ahead") for _ in range(threads)]
    for t in ts:
        t.start()

    def stop():
        nonlocal parts
        with lock:
            parts = iter(())
        for t in ts:
            t.join()
    return stop


class Image:
    """A file without a name: it takes disk space while someone holds it and is gone with the process, whatever
    ends that."""

    def __init__(self, size: int, will_write: int | None = None):
        """will_write: how much of it will be filled now (default: all). OSError: the disk has no room for that."""
        d = sleep_dir()
        d.mkdir(parents=True, exist_ok=True)
        need, free = size if will_write is None else will_write, shutil.disk_usage(d).free
        if free < need + DISK_RESERVE:
            raise OSError(f"{d}: {need / 2**20:.0f} MB needed for a sleeping model, {free / 2**20:.0f} MB free "
                          f"({DISK_RESERVE // 2**20} of them stay free); EMBER_SLEEP_DIR names another place")
        self.size = size
        self.file = tempfile.TemporaryFile(dir=d, buffering=0)
        self.fd = self.file.fileno()
        os.ftruncate(self.fd, size)

    def write(self, offset: int, t: torch.Tensor) -> None:
        """The bytes of a contiguous CPU tensor."""
        mv = memoryview(t.detach().view(-1).numpy()).cast("B")
        done = 0
        while done < len(mv):
            done += os.pwrite(self.fd, mv[done:done + 2**24], offset + done)

    def read(self, offset: int, t: torch.Tensor) -> None:
        mv = memoryview(t.numpy()).cast("B")
        done = 0
        while done < len(mv):
            n = os.preadv(self.fd, [mv[done:]], offset + done)
            if n <= 0:
                raise OSError("a sleeping model's file ended early")
            done += n

    def reserve(self, offset: int, n: int) -> None:
        """Disk space for a part that will be written through `mapped` (where a full disk would kill the process)."""
        os.posix_fallocate(self.fd, offset, n)

    def mapped(self) -> torch.Tensor:
        """The whole file as memory: Linux reads and writes it as needed."""
        return torch.frombuffer(mmap.mmap(self.fd, self.size, flags=mmap.MAP_SHARED), dtype=torch.uint8)

    def leave_ram(self) -> None:
        """Linux need not keep the file's pages in RAM any longer."""
        os.fsync(self.fd)
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)


def map_over(address: int, n: int, image: Image) -> None:
    """The file's first n bytes appear at `address` (page-aligned, inside a mapping of ours) instead of what was
    there. Writing there would not change the file."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    MAP_FIXED = 0x10
    got = libc.mmap(address, n, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | MAP_FIXED, image.fd, 0)
    if got != address:
        raise OSError(ctypes.get_errno(), "mapping a sleeping model's file failed")
