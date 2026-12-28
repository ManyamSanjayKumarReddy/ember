"""Memory that can be taken away and put back at the same address (BUILD_LOG Steps 90-91).

A CUDA graph replays kernels on the addresses it recorded. An `Arena` reserves a range of GPU addresses once and maps
memory behind it: unmapping gives the memory back to the GPU (for another model), mapping again puts new memory at the
same addresses. The contents are lost in between; whoever unmaps must be able to refill them.

On a CPU (Step 95) the same with ordinary RAM: unmapping gives the pages back to Linux, and the addresses stay. A file can
stand behind them (`back_with`): then the contents come back by themselves when they are read.
"""
from __future__ import annotations

import ctypes as C
import gc
import mmap
import weakref
from contextlib import contextmanager

import torch

ALIGN = 4096                      # tensors start on multiples of this
CHUNK = 256 * 2**20               # memory is mapped in pieces of this size, so that any arena can use any piece.
                                  # 64 MB pieces made a 1.5B's wake 13 ms slower and a 7B's 31 (Step 95b)
_spare: list[C.c_uint64] = []     # pieces one model has given up and another is about to take (Step 94)


class _Loc(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class _Prop(C.Structure):         # CUmemAllocationProp
    _fields_ = [("type", C.c_int), ("handles", C.c_int), ("loc", _Loc), ("win32", C.c_void_p),
                ("compression", C.c_ubyte), ("rdma", C.c_ubyte), ("usage", C.c_ushort), ("reserved", C.c_ubyte * 4)]


class _Access(C.Structure):       # CUmemAccessDesc
    _fields_ = [("loc", _Loc), ("flags", C.c_int)]


OUT_OF_MEMORY = 2                 # CUDA_ERROR_OUT_OF_MEMORY


class GPUMemoryFull(RuntimeError):
    """The GPU has no room for this mapping now (another model may have to sleep first)."""


def _cu(name: str, *args) -> None:
    rc = getattr(C.CDLL("libcuda.so.1"), name)(*args)
    if rc == OUT_OF_MEMORY:
        raise GPUMemoryFull(f"{name}: not enough free GPU memory")
    if rc:
        raise RuntimeError(f"{name} failed: CUDA error {rc}")


@contextmanager
def recording(graph, **how):
    """torch.cuda.graph with the garbage collector off (Step 120e): freeing an old model's GPU memory in the middle makes CUDA throw
    the recording away ("previous error during capture"). PyTorch 2.7 collected before each recording, newer versions do not. Not
    collected here: the 4-bit kernels are timed in hundreds of small recordings."""
    on = gc.isenabled()
    gc.disable()
    try:
        with torch.cuda.graph(graph, **how):
            yield
    finally:
        if on:
            gc.enable()


def spare_bytes() -> int:
    return len(_spare) * CHUNK


def release_spare() -> None:
    """Pieces nobody took go back to the GPU."""
    while _spare:
        _cu("cuMemRelease", _spare.pop())


def pinned(n: int) -> torch.Tensor:
    """n bytes of RAM the GPU copies from and to at full speed; freed with the last tensor that uses them. Exactly n:
    PyTorch's own pinned memory is rounded up to a power of two (16 GB for a 7B's 14.2) and kept when freed (Step 97)."""
    torch.cuda.synchronize()                            # makes the CUDA context current in this thread
    p = C.c_void_p()
    try:
        _cu("cuMemHostAlloc", C.byref(p), C.c_size_t(max(n, 1)), C.c_uint(0))
    except GPUMemoryFull:
        raise MemoryError(f"no {n / 2**20:.0f} MB of RAM to pin") from None
    buf = (C.c_ubyte * max(n, 1)).from_address(p.value)
    weakref.finalize(buf, _unpin, p.value).atexit = False       # at exit the system does it
    return torch.frombuffer(buf, dtype=torch.uint8)[:n]


def _unpin(p: int) -> None:
    torch.cuda.synchronize()                            # a copy may still be reading it
    _cu("cuMemFreeHost", C.c_void_p(p))


_side = None


def side_stream() -> "torch.cuda.Stream":
    """The one stream for work beside the main one: compiling and warming up kernels before a graph is recorded. Always the same
    (Step 99): the driver gives every stream that runs Triton's kernels ~20 MB of GPU memory for good, and PyTorch hands out 32
    different ones, so a new stream per recording cost up to 600 MB."""
    global _side
    if _side is None:
        _side = torch.cuda.Stream()
    return _side


class Arena:
    """Tensors placed one after another in one address range of at most `capacity` bytes (addresses cost nothing)."""

    def __init__(self, capacity: int, device: torch.device | str):
        self.device = torch.device(device)
        self.used = 0                                   # bytes handed out, from the start
        self.mapped = True
        self._pieces: list[tuple[int, int, C.c_uint64 | None]] = []     # (offset, bytes, memory handle)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)         # makes the CUDA context current in this thread
            self.gpu = self.device.index or 0
            self._prop = _Prop(type=1, handles=0, loc=_Loc(1, self.gpu))
            g = C.c_size_t()
            _cu("cuMemGetAllocationGranularity", C.byref(g), C.byref(self._prop), 0)
            assert CHUNK % max(g.value, 1) == 0
            self.capacity = -(-max(capacity, 1) // CHUNK) * CHUNK
            ptr = C.c_uint64()
            _cu("cuMemAddressReserve", C.byref(ptr), C.c_size_t(self.capacity), C.c_size_t(0), C.c_uint64(0),
                C.c_uint64(0))
            self.ptr = ptr.value
            storage = torch._C._construct_storage_from_data_pointer(self.ptr, torch.device("cuda", self.gpu),
                                                                    self.capacity)
            self.bytes = torch.empty(0, dtype=torch.uint8, device=self.device).set_(storage, 0, (self.capacity,), (1,))
        else:
            self.capacity = max(capacity, 1)
            self._ram = mmap.mmap(-1, self.capacity, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x4000)    # NORESERVE
            self.bytes = torch.frombuffer(self._ram, dtype=torch.uint8)
            self.image = None
            self._reading = None                        # stops the read-ahead of the last `map`

    @property
    def mapped_bytes(self) -> int:
        return sum(n for _, n, _ in self._pieces) if self.mapped else 0

    # ------------------------------------------------------------------ placing tensors
    def empty(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """An uninitialised tensor in the arena."""
        assert self.mapped, "placing a tensor in an unmapped arena"
        n = torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()
        start = -(-self.used // ALIGN) * ALIGN
        if start + n > self.capacity:
            raise RuntimeError(f"arena full: {start + n} of {self.capacity} bytes")
        self._grow(start + n)
        self.used = start + n
        return self.bytes[start:start + n].view(dtype).view(shape)

    def place(self, t: torch.Tensor) -> torch.Tensor:
        """A copy of `t` in the arena."""
        out = self.empty(tuple(t.shape), t.dtype)
        out.copy_(t)
        return out

    # ------------------------------------------------------------------ mapping
    def back_with(self, image) -> None:
        """CPU: from now on the file (host_memory.Image, holding exactly these bytes) stands behind the tensors."""
        from ..hosting.host_memory import map_over
        map_over(self.bytes.data_ptr(), self.used, image)
        self.image = image

    def _map_piece(self, off: int, n: int, access: bool = True):
        if self.device.type != "cuda":
            return None
        h, at = C.c_uint64(), C.c_uint64(self.ptr + off)
        if _spare:
            h = _spare.pop()
        else:
            _cu("cuMemCreate", C.byref(h), C.c_size_t(n), C.byref(self._prop), C.c_uint64(0))
        try:
            _cu("cuMemMap", at, C.c_size_t(n), C.c_size_t(0), h, C.c_uint64(0))
            if access:
                self._access(off, n)
        except Exception:
            _cu("cuMemRelease", h)
            raise
        return h

    def _access(self, off: int, n: int) -> None:
        _cu("cuMemSetAccess", C.c_uint64(self.ptr + off), C.c_size_t(n), C.byref(_Access(_Loc(1, self.gpu), 3)),
            C.c_size_t(1))

    def _unmap(self, keep: bool) -> None:
        if self.device.type == "cuda" and self._pieces:
            _cu("cuMemUnmap", C.c_uint64(self.ptr), C.c_size_t(sum(n for _, n, _ in self._pieces)))
            for _, _, h in self._pieces:
                if keep:
                    _spare.append(h)
                else:
                    _cu("cuMemRelease", h)
        self._pieces = [(off, n, None) for off, n, _ in self._pieces]

    def _grow(self, end: int) -> None:
        have = sum(n for _, n, _ in self._pieces)
        while end > have:
            n = min(CHUNK, self.capacity - have)
            self._pieces.append((have, n, self._map_piece(have, n)))
            have += n

    def unmap(self, keep: bool = False) -> None:
        """Give the memory back. The GPU must be done with it (the caller synchronises). keep: for another arena of
        this process that is mapped next (Step 94); `release_spare` gives back what it did not take."""
        if not self.mapped:
            return
        self.mapped = False
        if self.device.type != "cuda":
            if self._reading is not None:               # or it would bring pages back (Step 97)
                self._reading()
                self._reading = None
            self._ram.madvise(mmap.MADV_DONTNEED)       # reads as zeros from now on, or as the file
        self._unmap(keep)

    def close(self) -> None:
        """Give back the memory and, on a GPU, the addresses too (Step 99). Nothing may use the arena's tensors any more."""
        self.unmap()
        if self.device.type == "cuda" and self.ptr:
            torch.cuda.synchronize(self.device)
            _cu("cuMemAddressFree", C.c_uint64(self.ptr), C.c_size_t(self.capacity))
            self.ptr, self._pieces = 0, []

    def map(self) -> None:
        """Memory behind every address that had some, contents undefined. GPUMemoryFull: nothing was mapped."""
        if self.mapped:
            return
        if self.device.type != "cuda" and self.image is not None:
            from ..hosting.host_memory import read_ahead         # steps may start: they wait for the pages they need
            self._reading = read_ahead(self.bytes.data_ptr(), -(-self.used // mmap.PAGESIZE) * mmap.PAGESIZE)
        done = []
        try:
            for off, n, _ in self._pieces:
                done.append((off, n, self._map_piece(off, n, access=False)))
            if done and self.device.type == "cuda":
                self._access(0, sum(n for _, n, _ in done))
        except Exception:
            todo, self._pieces = self._pieces, done
            self._unmap(keep=False)
            self._pieces = todo
            raise
        self._pieces, self.mapped = done, True
