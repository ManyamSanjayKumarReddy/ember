"""Memory that can be taken away and put back at the same address (BUILD_LOG Steps 90-91).

A CUDA graph replays kernels on the addresses it recorded. An `Arena` reserves a range of GPU addresses once and maps
memory behind it: unmapping gives the memory back to the GPU (for another model), mapping again puts new memory at the
same addresses. The contents are lost in between; whoever unmaps must be able to refill them.

On a CPU an Arena is an ordinary buffer whose contents are overwritten when unmapped: enough to test the bookkeeping.
"""
from __future__ import annotations

import ctypes as C

import torch

ALIGN = 4096                      # tensors start on multiples of this
CHUNK = 64 * 2**20                # memory is mapped in pieces of this size, so that any arena can use any piece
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


def spare_bytes() -> int:
    return len(_spare) * CHUNK


def release_spare() -> None:
    """Pieces nobody took go back to the GPU."""
    while _spare:
        _cu("cuMemRelease", _spare.pop())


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
            self.bytes = torch.empty(self.capacity, dtype=torch.uint8)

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
            self.bytes.fill_(0xFF)                      # as good as gone
        self._unmap(keep)

    def map(self) -> None:
        """Memory behind every address that had some, contents undefined. GPUMemoryFull: nothing was mapped."""
        if self.mapped:
            return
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
