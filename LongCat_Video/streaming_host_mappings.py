"""Windows readback for the file mappings and commit used by streamed DiT weights."""

from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w
from dataclasses import dataclass
from mmap import PAGESIZE
import os
import sys


@dataclass(frozen=True)
class ShardMapping:
    base: int
    payload_bytes: int
    file_bytes: int


class _MemoryRegion(c.Structure):
    _fields_ = [
        ("base", c.c_void_p), ("allocation_base", c.c_void_p), ("allocation_protect", w.DWORD),
        ("partition_id", w.WORD), ("region_size", c.c_size_t), ("state", w.DWORD),
        ("protect", w.DWORD), ("type", w.DWORD),
    ]


class _PerformanceInfo(c.Structure):
    _fields_ = [
        ("size", w.DWORD),
        *((field, c.c_size_t) for field in (
            "commit_total", "commit_limit", "commit_peak", "physical_total", "physical_available",
            "system_cache", "kernel_total", "kernel_paged", "kernel_nonpaged", "page_size",
        )),
        ("handle_count", w.DWORD), ("process_count", w.DWORD), ("thread_count", w.DWORD),
    ]


class _WorkingSetPage(c.Structure):
    _fields_ = [("address", c.c_void_p), ("attributes", c.c_size_t)]


class WindowsHostMemory:
    def __init__(self) -> None:
        kernel = c.WinDLL("kernel32", use_last_error=True)
        self._query = kernel.VirtualQuery
        self._query.argtypes = (c.c_void_p, c.POINTER(_MemoryRegion), c.c_size_t)
        self._query.restype = c.c_size_t
        self._performance = kernel.K32GetPerformanceInfo
        self._performance.argtypes = (c.POINTER(_PerformanceInfo), w.DWORD)
        self._performance.restype = w.BOOL
        kernel.GetCurrentProcess.restype = w.HANDLE
        self._process = kernel.GetCurrentProcess()
        self._working_set = kernel.K32QueryWorkingSetEx
        self._working_set.argtypes = (w.HANDLE, c.c_void_p, w.DWORD)
        self._working_set.restype = w.BOOL

    def mapped_base(self, pointer: int) -> int | None:
        info = _MemoryRegion()
        if self._query(pointer, c.byref(info), c.sizeof(info)) != c.sizeof(info):
            raise c.WinError(c.get_last_error())
        return info.allocation_base if info.type == 0x40000 else None  # MEM_MAPPED

    def available(self) -> tuple[int, int]:
        info = _PerformanceInfo()
        info.size = c.sizeof(info)
        if not self._performance(c.byref(info), info.size):
            raise c.WinError(c.get_last_error())
        return info.physical_available * info.page_size, (info.commit_limit - info.commit_total) * info.page_size

    def mapped_resident_bytes(self, shard: ShardMapping) -> int:
        if self.mapped_base(shard.base) != shard.base:
            return 0
        resident_pages = 0
        end = shard.base + shard.file_bytes
        batch_size = 4096
        for start in range(shard.base, end, batch_size * PAGESIZE):
            addresses = range(start, min(end, start + batch_size * PAGESIZE), PAGESIZE)
            batch = (_WorkingSetPage * len(addresses))()
            for page, address in zip(batch, addresses, strict=True):
                page.address = address
            if not self._working_set(self._process, batch, c.sizeof(batch)):
                raise c.WinError(c.get_last_error())
            resident_pages += sum(bool(page.attributes & 1) for page in batch)
        return resident_pages * PAGESIZE


def windows_host_memory() -> WindowsHostMemory | None:
    if sys.platform == "win32" and c.sizeof(c.c_void_p) == 8:
        return WindowsHostMemory()
    return None


def describe_shard(memory: WindowsHostMemory, path: str | os.PathLike[str], loaded: dict) -> ShardMapping | None:
    """Capture only scalars while the loader still knows the shard boundaries."""
    bases = {
        memory.mapped_base(tensor.untyped_storage().data_ptr())
        for tensor in loaded.values()
        if tensor.numel()
    }
    if len(bases) != 1:
        return None
    (base,) = bases
    if base is None:
        return None
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        file_bytes = os.fstat(stream.fileno()).st_size
    header_bytes = int.from_bytes(prefix, "little")
    payload = file_bytes - len(prefix) - header_bytes
    if len(prefix) != 8 or header_bytes <= 0 or payload != sum(t.numel() * t.element_size() for t in loaded.values()):
        return None
    return ShardMapping(base, payload, file_bytes)
