"""Hand-written kernels.

ops():   C++ (W8A16, decode), mxfp4(): C++ (gpt-oss's 4-bit weights). One library with plain C functions (Step 116), prebuilt in
         the wheel; in the source tree it is compiled on first use (a few seconds; g++, clang++ or `ziglang`) and kept in ~/.cache/ember.
rust():  the Rust module `ember_rs` (Stage 7: W8A8 AVX-VNNI prefill), part of the wheel; in the source tree built with
         `pip install ./rust`. Optional: None if it isn't installed.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CPU_SOURCES = [HERE / "int8_linear.cpp", HERE / "mxfp4.cpp"]
CPU_FLAGS = ["-O3", "-std=c++17", "-shared", "-fPIC", "-fno-exceptions", "-fno-rtti"]
CPU_NAME = "ember_cpu.so"
V3 = {"avx2", "fma", "bmi1", "bmi2", "f16c", "movbe", "abm"}        # x86-64-v3, in /proc/cpuinfo's words


@functools.cache
def cpu_too_old() -> str | None:
    """None if the CPU has what our CPU kernels are compiled for (x86-64-v3), else a sentence for the user."""
    import platform
    if platform.machine() not in ("x86_64", "AMD64"):
        return f"Ember's CPU kernels are written for x86-64 processors, this one is {platform.machine()}"
    try:
        with open("/proc/cpuinfo") as f:
            flags = next(line for line in f if line.startswith("flags")).split(":")[1].split()
    except (OSError, StopIteration):
        return None
    missing = sorted(V3 - set(flags))
    return (f"this CPU has no {', '.join(m.upper() for m in missing)}. Ember's CPU kernels need x86-64-v3: Intel since 2013 (Haswell), AMD since 2015. "
            "In a virtual machine, choose a CPU type that passes these on (for QEMU: host)") if missing else None


def cpu_sha256() -> str:
    return hashlib.sha256(b"".join(f.read_bytes() for f in (*CPU_SOURCES, HERE / "parallel.h"))).hexdigest()


def zig() -> list[str] | None:
    """The compiler in the package `ziglang`, if it is installed."""
    import importlib.util
    return [sys.executable, "-m", "ziglang"] if importlib.util.find_spec("ziglang") else None


def build_cpu(out: Path, compiler: list[str] | None = None) -> None:
    """The C++ kernels into one file, for any x86-64-v3 CPU."""
    if compiler is None:
        found = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if found:
            compiler = [found, "-march=x86-64-v3"]
        elif zig():
            compiler = [*zig(), "c++", "-mcpu=x86_64_v3", "-fno-sanitize=undefined"]
        else:
            raise RuntimeError("Ember's C++ kernels are not built and there is no compiler: install g++, or the package `ziglang` with pip")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp.so")
    subprocess.run([*compiler, *CPU_FLAGS, *map(str, CPU_SOURCES), "-o", str(tmp)], check=True)
    tmp.replace(out)


def cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ember"


def _openmp(lib) -> bool:
    """Hands our library PyTorch's OpenMP (see parallel.h)."""
    names = ("GOMP_parallel", "omp_get_num_threads", "omp_get_thread_num", "omp_get_max_threads")
    with open("/proc/self/maps") as f:
        paths = {line.split()[-1] for line in f if "omp" in line.rsplit("/", 1)[-1] and ".so" in line}
    for path in sorted(paths, key=lambda p: ("torch" not in p, p)):         # PyTorch's own first
        try:
            omp = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
            lib.ember_openmp(*(ctypes.cast(getattr(omp, n), ctypes.c_void_p) for n in names))
            return True
        except (OSError, AttributeError):
            continue
    return False


@functools.cache
def _library() -> ctypes.CDLL:
    if cpu_too_old():
        raise RuntimeError(cpu_too_old())
    sha = cpu_sha256()
    path = HERE / "prebuilt" / CPU_NAME
    stamp = path.with_suffix(".sha256")
    if not (path.exists() and stamp.exists() and stamp.read_text().strip() == sha):       # the source tree, or changed since
        path = cache_dir() / "kernels" / f"cpu-{sha[:16]}.so"
        if not path.exists():
            build_cpu(path)
    lib = ctypes.CDLL(str(path))
    P, N = ctypes.c_void_p, ctypes.c_int64
    for name, pointers, numbers in (("ember_openmp", 4, 0), ("int8_one", 4, 2), ("int8_small", 4, 3), ("int8_unpack", 3, 2),
                                    ("mxfp4_small", 4, 3), ("mxfp4_unpack", 3, 2)):
        f = getattr(lib, name)
        f.argtypes, f.restype = [P] * pointers + [N] * numbers, None
    if not _openmp(lib):
        print("warning: PyTorch's OpenMP library was not found; Ember's C++ kernels run on one thread", file=sys.stderr)
    return lib


TILE = 256          # weight rows unpacked at a time for a product with many inputs


def _check(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(what)


def _tiled(x: torch.Tensor, N: int, unpack) -> torch.Tensor:
    """x [M, K] times N weight rows, unpacked tile by tile into the cache; PyTorch's BLAS multiplies."""
    out, x_t = torch.empty(N, x.shape[0]), x.t()
    for n0 in range(0, N, TILE):
        n = min(TILE, N - n0)
        torch.mm(unpack(n0, n), x_t, out=out.narrow(0, n0, n))
    return out.t().contiguous()


class _Int8:
    """out[m, n] = scale[n] * sum_k x[m, k] q[n, k]: x float32 [M, K], q int8 [N, K], scale float32 [N]."""

    def __init__(self, lib):
        self.lib = lib

    @staticmethod
    def _args(x, q, scale):
        _check(x.dim() == 2 and x.dtype == torch.float32, "x must be [M, K] float32")
        _check(q.dim() == 2 and q.dtype == torch.int8 and scale.dtype == torch.float32, "q must be [N, K] int8, scale float32")
        _check(x.shape[1] == q.shape[1] and scale.numel() == q.shape[0], "shapes do not fit")
        return x.contiguous(), q.contiguous(), scale.contiguous()

    def int8_linear(self, x, q, scale, small_m: int = 16):
        if x.shape[0] > small_m:
            return self.int8_linear_tiled(x, q, scale)
        if x.shape[0] != 1:
            return self.int8_linear_small(x, q, scale)
        x, q, scale = self._args(x, q, scale)
        out = torch.empty(1, q.shape[0])
        self.lib.int8_one(x.data_ptr(), q.data_ptr(), scale.data_ptr(), out.data_ptr(), *q.shape)
        return out

    def int8_linear_small(self, x, q, scale):
        x, q, scale = self._args(x, q, scale)
        out = torch.empty(q.shape[0], x.shape[0])
        self.lib.int8_small(x.data_ptr(), q.data_ptr(), scale.data_ptr(), out.data_ptr(), x.shape[0], *q.shape)
        return out.t().contiguous()

    def int8_linear_tiled(self, x, q, scale):
        x, q, scale = self._args(x, q, scale)
        N, K = q.shape
        tile = torch.empty(TILE, K)

        def unpack(n0, n):
            self.lib.int8_unpack(q.data_ptr() + n0 * K, scale.data_ptr() + 4 * n0, tile.data_ptr(), n, K)
            return tile[:n]
        return _tiled(x, N, unpack)


class _Mxfp4:
    """x float32 [M, K], q uint8 [N, K/2], e uint8 [N, K/32] -> [M, N]."""

    def __init__(self, lib):
        self.lib = lib

    @staticmethod
    def _weights(q, e):
        _check(q.dtype == e.dtype == torch.uint8 and q.is_contiguous() and e.is_contiguous() and q.shape[0] == e.shape[0]
               and q.shape[1] == 16 * e.shape[1], "q uint8 [N, K/2], e uint8 [N, K/32]")
        return q.shape[0], 2 * q.shape[1]

    def unpack(self, q, e):
        N, K = self._weights(q, e)
        out = torch.empty(N, K)
        self.lib.mxfp4_unpack(q.data_ptr(), e.data_ptr(), out.data_ptr(), N, K)
        return out

    def linear(self, x, q, e):
        N, K = self._weights(q, e)
        _check(x.dim() == 2 and x.dtype == torch.float32 and x.shape[1] == K, "x must be [M, K] float32")
        x = x.contiguous()
        if x.shape[0] > 16:
            return _tiled(x, N, lambda n0, n: self.unpack(q.narrow(0, n0, n), e.narrow(0, n0, n)))
        out = torch.empty(N, x.shape[0])
        self.lib.mxfp4_small(x.data_ptr(), q.data_ptr(), e.data_ptr(), out.data_ptr(), x.shape[0], N, K)
        return out.t().contiguous()


@functools.cache
def ops() -> _Int8:
    return _Int8(_library())


@functools.cache
def mxfp4() -> _Mxfp4 | None:
    """C++ for gpt-oss's 4-bit weights on the CPU (Step 104). None where there is no library: ember/model/mxfp4.py then unpacks in
    PyTorch, slowly."""
    try:
        return _Mxfp4(_library())
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        print(f"warning: no C++ kernel for MXFP4 weights ({e}); using slow PyTorch", file=sys.stderr)
        return None


@functools.cache
def rust():
    if cpu_too_old():
        return None
    try:
        from .. import ember_rs                 # in the wheel
    except ImportError:
        try:
            import ember_rs                     # pip install ./rust
        except ImportError:
            return None
    # One worker per physical core: the second hyperthread of a P-core adds nothing to these
    # kernels and slowed 4-bit decode down (BUILD_LOG Step 40b: 12 threads 62 ms, 10 threads 54 ms).
    ember_rs.set_threads(physical_cores())
    return ember_rs


def physical_cores() -> int:
    """Number of physical cores (hyperthread siblings counted once)."""
    import glob
    sibling_sets = set()
    for f in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"):
        with open(f) as fh:
            sibling_sets.add(fh.read().strip())
    return len(sibling_sets) or os.cpu_count() or 1


def w8a8_available() -> str | None:
    """None if the W8A8 prefill kernel can run here, else the reason it can't."""
    mod = rust()
    if mod is None:
        return cpu_too_old() or "the Rust kernels aren't built (run: pip install ./rust)"
    if not mod.has_avx_vnni():
        return "this CPU has no AVX-VNNI"
    return None
