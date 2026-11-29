"""Bounded DiT block placement and event-synchronized CUDA look-ahead."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import logging
from mmap import PAGESIZE
import os
import sys
from threading import Lock
from time import perf_counter
from typing import Any

import torch
from torch import nn

from .performance_contract import effective_prefetch_count, streamed_lora_modules


logger = logging.getLogger(__name__)
STREAMING_PINNED_RAM_FRACTION = 0.40
_PIN_LOCK = Lock()
_REGISTRATIONS: dict[int, _Registration] = {}
_CONVERSION_RSS_ALLOWANCE = 64 * 1024 * 1024


def _resolve_blocks(model: nn.Module, layers_attr: str | list[str]) -> list[nn.Module]:
    blocks = []
    for path in [layers_attr] if isinstance(layers_attr, str) else layers_attr:
        group: Any = model
        for part in path.split("."):
            group = getattr(group, part)
        if not isinstance(group, nn.ModuleList):
            raise TypeError(f"Expected nn.ModuleList at {path!r}")
        blocks.extend(group)
    if not blocks:
        raise ValueError("Layer streaming requires at least one block")
    return blocks


def _tensors(module: nn.Module) -> Iterator[torch.Tensor]:
    yield from module.parameters()
    yield from module.buffers()


def _pin_budget() -> int:
    try:
        import psutil
    except ImportError:
        return 0
    try:
        return max(0, int(psutil.virtual_memory().total * STREAMING_PINNED_RAM_FRACTION))
    except (psutil.Error, OSError, RuntimeError, AttributeError, TypeError, ValueError, OverflowError):
        return 0


def _round_up_to_page(value: int) -> int:
    return (value + PAGESIZE - 1) // PAGESIZE * PAGESIZE


def _storage_key(tensor: torch.Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.nbytes()


def _storage_bytes(storage: torch.UntypedStorage, offset: int, size: int) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, offset, (size,), (1,))


def _range_is_pinned(storage: torch.UntypedStorage, offset: int, size: int) -> bool:
    return _storage_bytes(storage, offset, 1).is_pinned() and _storage_bytes(storage, offset + size - 1, 1).is_pinned()


def _mapped_allocation_query() -> Callable[[int], int | None]:
    if sys.platform != "win32":
        return lambda pointer: None

    import ctypes
    from ctypes import wintypes

    class MemoryBasicInformation(ctypes.Structure):
        _fields_ = [
            ("base_address", ctypes.c_void_p),
            ("allocation_base", ctypes.c_void_p),
            ("allocation_protect", wintypes.DWORD),
            ("partition_id", wintypes.WORD),
            ("region_size", ctypes.c_size_t),
            ("state", wintypes.DWORD),
            ("protect", wintypes.DWORD),
            ("type", wintypes.DWORD),
        ]

    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return lambda pointer: None
    query = ctypes.WinDLL("kernel32", use_last_error=True).VirtualQuery
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(MemoryBasicInformation), ctypes.c_size_t)
    query.restype = ctypes.c_size_t
    info = MemoryBasicInformation()
    info_size = ctypes.sizeof(info)

    def mapped_base(pointer: int) -> int | None:
        if query(pointer, ctypes.byref(info), info_size) == info_size and info.type == 0x40000:  # MEM_MAPPED
            return info.allocation_base
        return None

    return mapped_base


@dataclass(frozen=True)
class _Arena:
    storage: torch.UntypedStorage
    offset: int
    size: int


@dataclass
class _HostConversion:
    rss_before_bytes: int | None = None
    rss_peak_bytes: int | None = None
    largest_arena_bytes: int = 0
    arena_count: int = 0
    seconds: float = 0.0
    file_backed_bytes: int = 0
    shared_storage_bytes: int = 0
    mapped_storage_bytes: int = 0
    shared_mapping_bytes: int = 0

    @property
    def within_bound(self) -> bool:
        return (
            self.rss_before_bytes is not None
            and self.rss_peak_bytes is not None
            and self.rss_peak_bytes <= self.rss_before_bytes + self.largest_arena_bytes + _CONVERSION_RSS_ALLOWANCE
        )


class HostStorePreparationError(RuntimeError):
    """Host sources could not be converted within the required layout or RSS bound."""


@dataclass
class _Registration:
    storage: torch.UntypedStorage
    pointer: int
    size: int
    page_start: int
    page_end: int
    device: torch.device
    api: Any
    arena: bool
    users: int = 1
    verified: bool = False

    @property
    def page_bytes(self) -> int:
        return self.page_end - self.page_start


@dataclass
class _HostTensor:
    tensor: torch.Tensor
    source: torch.Tensor
    pin_state: str = "unprepared"
    arena: _Arena | None = None

    def rebind(self, source: torch.Tensor) -> None:
        self.tensor.data = source
        self.source = source


@dataclass
class _Allocation:
    tensors: tuple[torch.Tensor, ...]
    copy_done: Any = None
    variants: dict[tuple[int, torch.dtype], torch.Tensor] = field(default_factory=dict)


class BlockStreamer:
    """Own hooks, host copies and at most the current block plus its look-ahead."""

    def __init__(self, model: nn.Module, layers_attr: str | list[str], target_device: torch.device, prefetch_count: int):
        self.model = model
        self.blocks = _resolve_blocks(model, layers_attr)
        self.depth = effective_prefetch_count(len(self.blocks), prefetch_count)
        self.capacity = 1 + self.depth
        self.cuda = target_device.type == "cuda" and torch.cuda.is_available()
        self.device = target_device if self.cuda else torch.device("cpu")
        self.copy_stream = None
        self.events_supported = self.cuda
        self.warned = False
        self.closed = False
        self.started = False
        self.host_layout_prepared = False
        self.host_prepared = False
        self.host_conversion = _HostConversion()
        self.executing: int | None = None
        self.hooks: list[Any] = []
        self.host: list[list[_HostTensor]] = []
        self.non_block: list[_HostTensor] = []
        self.ready: dict[int, _Allocation] = {}
        self.pending: deque[tuple[Any, _Allocation]] = deque()
        self.lora_indices: dict[int, int] = {}
        self.tensor_indices: list[dict[int, int]] = []
        self.registrations: dict[int, _Registration] = {}
        self.budget = 0
        self.host_api: Any = None
        self.host_fallback = "fallback_async_unavailable"

        if self.depth != prefetch_count:
            logger.info("block_num=%s effective prefetch=%s (%s blocks)", prefetch_count, self.depth, len(self.blocks))
        try:
            self._open()
        except BaseException:
            self.close()
            raise

    def _warn_once(self, reason: str) -> None:
        if not self.warned:
            logger.warning("DiT streaming uses synchronous placement: %s", reason)
            self.warned = True

    def _open(self) -> None:
        if getattr(self.model, "_longcat_block_streamer", None) is not None:
            raise RuntimeError("the DiT already has a block streamer")
        self.model._longcat_block_streamer = self
        if self.cuda:
            try:
                # CUDA events are initialized on record, not on construction.
                torch.cuda.Event().record(torch.cuda.current_stream(self.device))
            except RuntimeError:
                self.events_supported = False
                self._warn_once("CUDA event unavailable")
            if self.events_supported and os.environ.get("LONGCAT_STREAMING_ASYNC") != "0":
                try:
                    self.copy_stream = torch.cuda.Stream(device=self.device)
                    self.budget = _pin_budget()
                except RuntimeError:
                    self._warn_once("CUDA copy stream unavailable")
        if self.copy_stream is None:
            self._warn_once("async streaming is disabled or CUDA is unavailable")

        groups = [list(_tensors(block)) for block in self.blocks]
        for index, lora in streamed_lora_modules(self.model):
            if index is not None and index < len(groups):
                self.lora_indices[id(lora)] = index
                groups[index].extend(_tensors(lora.lora_down))
                groups[index].extend(_tensors(lora.lora_up))

        assigned: set[int] = set()
        for tensors in groups:
            unique = {id(tensor): tensor for tensor in tensors}
            if assigned.intersection(unique):
                raise ValueError("a streamed tensor cannot belong to multiple blocks")
            assigned.update(unique)
            self.tensor_indices.append({key: position for position, key in enumerate(unique)})
            block_host: list[_HostTensor] = []
            self.host.append(block_host)
            for tensor in unique.values():
                original = tensor.data
                if original.device.type != "cpu":
                    raise ValueError("streaming requires CPU-backed block weights")
                block_host.append(_HostTensor(tensor, original))

        for tensor in _tensors(self.model):
            if id(tensor) not in assigned:
                original = tensor.data
                self.non_block.append(_HostTensor(tensor, original))
                tensor.data = original.to(self.device)

        for index, block in enumerate(self.blocks):
            self.hooks.append(block.register_forward_pre_hook(lambda module, args, i=index: self._before(i)))
            self.hooks.append(
                block.register_forward_hook(lambda module, args, result, i=index: self._after(i, result), always_call=True)
            )

    @property
    def pinned_bytes(self) -> int:
        return sum(reg.size for reg in self.registrations.values())

    @property
    def pinned_page_bytes(self) -> int:
        return sum(reg.page_bytes for reg in self.registrations.values())

    def _unregister(self, reg: _Registration) -> None:
        # A failed unregister keeps the global owner and strong storage reference.
        if reg.users == 1:
            with torch.cuda.device(reg.device):
                result = reg.api.cudaHostUnregister(reg.pointer)
            if int(result) != 0:
                raise RuntimeError(f"cudaHostUnregister failed with CUDA error {int(result)}")
            del _REGISTRATIONS[reg.pointer]
        else:
            reg.users -= 1
        del self.registrations[reg.pointer]

    def _register(self, storage: torch.UntypedStorage, offset: int, size: int, api: Any, *, arena: bool) -> str:
        pointer = storage.data_ptr() + offset
        if not pointer or not size:
            return "ineligible_layout"
        page_start = pointer // PAGESIZE * PAGESIZE
        page_end = _round_up_to_page(pointer + size)
        with _PIN_LOCK:
            try:
                start_pinned = _storage_bytes(storage, offset, 1).is_pinned()
                end_pinned = _storage_bytes(storage, offset + size - 1, 1).is_pinned()
            except (RuntimeError, OSError):
                return "fallback_pin_verification"
            existing = _REGISTRATIONS.get(pointer)
            if existing is not None and existing.size == size and existing.verified:
                if not (start_pinned and end_pinned):
                    return "fallback_pin_verification"
                if pointer not in self.registrations:
                    existing.users += 1
                    self.registrations[pointer] = existing
                return "registered"
            if any(page_start < reg.page_end and reg.page_start < page_end for reg in _REGISTRATIONS.values()):
                return "ineligible_overlap"
            if start_pinned or end_pinned:
                # Borrow only a fully pinned direct span and leave external ownership alone.
                return "external" if start_pinned and end_pinned and not arena else "ineligible_overlap"
            if (
                size + sum(reg.size for reg in _REGISTRATIONS.values()) > self.budget
                or page_end - page_start + sum(reg.page_bytes for reg in _REGISTRATIONS.values()) > self.budget
            ):
                return "fallback_budget"
            try:
                result = int(api.cudaHostRegister(pointer, size, 0))
            except (RuntimeError, OSError, TypeError):
                return "fallback_registration"
            if result != 0:
                return f"fallback_registration_cuda_{result}"
            registration = _Registration(storage, pointer, size, page_start, page_end, self.device, api, arena)
            _REGISTRATIONS[pointer] = self.registrations[pointer] = registration
            try:
                registration.verified = _range_is_pinned(storage, offset, size)
            except (RuntimeError, OSError):
                registration.verified = False
            if not registration.verified:
                self._unregister(registration)
                return "fallback_pin_verification"
            return "registered"

    def _overlapping_sources(self, layout: dict[tuple[int, int], _Arena]) -> dict[int, list[list[_HostTensor]]]:
        sources: dict[tuple[int, int], list[_HostTensor]] = {}
        first_blocks: dict[tuple[int, int], int] = {}
        for index, group in enumerate(self.host):
            for entry in group:
                if entry.source.layout != torch.strided or not entry.source.numel():
                    continue
                key = _storage_key(entry.source)
                entry.arena = layout.get(key)
                if entry.arena is None:
                    first_blocks.setdefault(key, index)
                    sources.setdefault(key, []).append(entry)

        # Safetensors views can share a Windows mapping even when neither PyTorch storage flag identifies it.
        mapped_base = _mapped_allocation_query()
        mapped_ranges: dict[int, list[int]] = defaultdict(list)
        for (pointer, size), entries in sources.items():
            storage = entries[0].source.untyped_storage()
            if storage.filename is not None:
                self.host_conversion.file_backed_bytes += size
            if storage.is_shared():
                self.host_conversion.shared_storage_bytes += size
            base = mapped_base(pointer)
            if base is not None:
                mapped_ranges[base].append(size)
        self.host_conversion.mapped_storage_bytes = sum(sum(sizes) for sizes in mapped_ranges.values())
        self.host_conversion.shared_mapping_bytes = sum(sum(sizes) for sizes in mapped_ranges.values() if len(sizes) > 1)

        overlapping = set()
        previous_key = (0, 0)
        previous_end = 0
        for key in sorted(sources):
            pointer, size = key
            if pointer < previous_end:
                raise HostStorePreparationError("distinct host storages share backing bytes")
            if pointer // PAGESIZE * PAGESIZE < _round_up_to_page(previous_end):
                overlapping.update((previous_key, key))
            previous_key, previous_end = key, pointer + size

        non_block = {
            _storage_key(entry.source)
            for entry in self.non_block
            if entry.source.layout == torch.strided and entry.source.numel()
        }
        work: dict[int, list[list[_HostTensor]]] = defaultdict(list)
        for key in sorted(overlapping):
            entries = sources[key]
            storage = entries[0].source.untyped_storage()
            try:
                if _range_is_pinned(storage, 0, key[1]):
                    continue
            except (RuntimeError, OSError):
                # Leave the range in place when ownership could not be verified.
                continue
            if key in non_block:
                raise HostStorePreparationError("streamed storage is also held by a non-block tensor")
            work[first_blocks[key]].append(entries)
        return work

    def _pack_arena(
        self,
        sources: list[list[_HostTensor]],
        size: int,
        sample_rss: Callable[[], int],
    ) -> dict[tuple[int, int], _Arena]:
        backing = torch.empty(size + 2 * PAGESIZE, dtype=torch.uint8, device="cpu").untyped_storage()
        start = PAGESIZE + (-backing.data_ptr()) % PAGESIZE
        arena = _Arena(backing, start, size)
        offset = start
        staged = []
        regions = {}
        for entries in sources:
            old_storage = entries[0].source.untyped_storage()
            length = old_storage.nbytes()
            region = backing[offset : offset + length]
            _storage_bytes(region, 0, length).copy_(_storage_bytes(old_storage, 0, length))
            for entry in entries:
                old = entry.source
                view = torch.empty(0, dtype=old.dtype, device="cpu").set_(
                    region, old.storage_offset(), old.shape, old.stride(),
                )
                staged.append((entry, old, view))
            regions[(region.data_ptr(), length)] = arena
            offset += _round_up_to_page(length)
            sample_rss()

        rebound = 0
        try:
            for entry, _, view in staged:
                entry.rebind(view)
                rebound += 1
                sample_rss()
        except BaseException:
            # The staged references must survive until every binding can commit or roll back.
            for entry, old, _ in reversed(staged[:rebound]):
                entry.rebind(old)
            raise
        for entry, _, _ in staged:
            entry.arena = arena
        return regions

    def _convert_overlapping_sources(self) -> None:
        import psutil

        metrics = self.host_conversion
        process = psutil.Process()
        before = process.memory_info().rss
        metrics.rss_before_bytes = metrics.rss_peak_bytes = before

        layout = getattr(self.model, "_longcat_host_arenas", None)
        if layout is None:
            layout = self.model._longcat_host_arenas = {}
        work = self._overlapping_sources(layout)
        sizes = {
            index: sum(_round_up_to_page(_storage_key(entries[0].source)[1]) for entries in sources)
            for index, sources in work.items()
        }
        planned_max = max((size + 2 * PAGESIZE for size in sizes.values()), default=0)
        ceiling = before + planned_max + _CONVERSION_RSS_ALLOWANCE

        def sample_rss() -> int:
            current = process.memory_info().rss
            metrics.rss_peak_bytes = max(metrics.rss_peak_bytes or 0, current)
            if current > ceiling:
                raise HostStorePreparationError("host arena conversion exceeded the working-set bound")
            return current

        for index, sources in sorted(work.items()):
            allocation_size = sizes[index] + 2 * PAGESIZE
            if sample_rss() + allocation_size > ceiling:
                raise HostStorePreparationError("retained host backing leaves insufficient room for the next arena")
            metrics.largest_arena_bytes = max(metrics.largest_arena_bytes, allocation_size)
            # Only this block's transaction owns old storage references. Let them go before the next allocation.
            layout.update(self._pack_arena(sources, sizes[index], sample_rss))
            metrics.arena_count += 1
            sample_rss()
        if not metrics.within_bound:
            raise HostStorePreparationError("host arena conversion exceeded the working-set bound")

    def prepare_host_layout(self) -> None:
        """Commit any needed CPU arena conversions before acquiring CUDA registrations."""
        if self.host_layout_prepared:
            return
        if self.copy_stream is not None:
            self.host_fallback = "fallback_budget"
        if self.copy_stream is not None and self.budget > 0:
            self.host_fallback = "fallback_api"
            try:
                with torch.cuda.device(self.device):
                    runtime = torch.cuda.cudart()
                    if callable(runtime.cudaHostRegister) and callable(runtime.cudaHostUnregister):
                        self.host_api = runtime
            except (AttributeError, RuntimeError, OSError):
                pass
        if self.host_api is not None:
            start = perf_counter()
            try:
                with torch.cuda.device(self.device):
                    self._convert_overlapping_sources()
            finally:
                self.host_conversion.seconds = perf_counter() - start
        self.host_layout_prepared = True

    def prepare_host_store(self) -> None:
        """Prepare and register CPU block storage without running a block."""
        if self.host_prepared:
            return
        self.prepare_host_layout()
        api = self.host_api
        results: dict[tuple[int, int], str] = {}
        with torch.cuda.device(self.device) if api is not None else nullcontext():
            for group in self.host:
                for entry in group:
                    entry.pin_state = self.host_fallback
                    if api is not None:
                        source = entry.source
                        if source.layout != torch.strided or not source.numel():
                            entry.pin_state = "ineligible_layout"
                        else:
                            arena = entry.arena
                            storage = arena.storage if arena is not None else source.untyped_storage()
                            offset = arena.offset if arena is not None else 0
                            length = arena.size if arena is not None else storage.nbytes()
                            key = storage.data_ptr() + offset, length
                            if key not in results:
                                results[key] = self._register(storage, offset, length, api, arena=arena is not None)
                            entry.pin_state = results[key]
                    if entry.pin_state not in ("registered", "external"):
                        self._warn_once(entry.pin_state)
        self.host_prepared = True

    def _reclaim(self, *, wait: bool = False) -> None:
        while self.pending:
            event = self.pending[0][0]
            if not event.query():
                if not wait:
                    return
                event.synchronize()
                wait = False
            self.pending.popleft()

    def _full(self) -> bool:
        return len(self.ready) + len(self.pending) >= self.capacity

    def _load(self, index: int, *, force_sync: bool = False) -> None:
        if index in self.ready or self._full():
            raise RuntimeError("no free DiT block slot for placement")
        entries = self.host[index]
        async_copy = self.copy_stream is not None and not force_sync and all(
            entry.pin_state in ("registered", "external") for entry in entries
        )
        event = torch.cuda.Event() if async_copy else None
        # Keep every successful allocation owned even if a later tensor copy raises.
        allocation = _Allocation((), event)
        self.ready[index] = allocation
        copied = []
        with torch.cuda.stream(self.copy_stream) if async_copy else nullcontext():
            try:
                for entry in entries:
                    placed = entry.source.to(self.device, non_blocking=async_copy)
                    copied.append(placed)
                    entry.tensor.data = placed
            finally:
                allocation.tensors = tuple(copied)
            if event is not None:
                event.record(self.copy_stream)

    def _look_ahead(self, index: int, *, ensure_next: bool = False) -> None:
        for offset in range(1, self.depth + 1):
            future = (index + offset) % len(self.blocks)
            if future in self.ready:
                continue
            self._reclaim(wait=ensure_next and offset == 1 and self._full())
            if self._full():
                return
            self._load(future)

    def _before(self, index: int) -> None:
        self._reclaim()
        if not self.started:
            self.started = True
            self.prepare_host_store()
            for offset in range(self.capacity):
                self._load((index + offset) % len(self.blocks), force_sync=True)
        elif index not in self.ready:
            window = {(index + offset) % len(self.blocks) for offset in range(self.capacity)}
            for speculative in tuple(self.ready):
                if speculative not in window:
                    discarded = self.ready[speculative]
                    if discarded.copy_done is not None:
                        discarded.copy_done.synchronize()
                    for entry in self.host[speculative]:
                        entry.tensor.data = entry.source
                    del self.ready[speculative]
                    del discarded
            if self._full():
                self._reclaim(wait=True)
            self._load(index, force_sync=True)
        allocation = self.ready[index]
        if allocation.copy_done is not None:
            # The side-stream writes must finish before compute reads block weights.
            torch.cuda.current_stream(self.device).wait_event(allocation.copy_done)
        self._look_ahead(index)
        self.executing = index

    def _after(self, index: int, result: Any) -> None:
        if self.executing != index:
            return
        self.executing = None
        allocation = self.ready[index]
        event = None
        if self.cuda:
            stream = torch.cuda.current_stream(self.device)
            if self.events_supported:
                event = torch.cuda.Event()
                event.record(stream)
            else:
                stream.synchronize()
        for entry in self.host[index]:
            entry.tensor.data = entry.source
        # Hold the GPU tensors until the last compute reader finishes. Returning
        # them earlier can corrupt weights when the side stream reuses memory.
        if event is not None:
            self.pending.append((event, allocation))
        del self.ready[index]
        del allocation
        if result is not None:
            self._look_ahead(index, ensure_next=True)

    def prepare_lora(self, lora: Any, dtype: torch.dtype) -> bool:
        index = self.lora_indices.get(id(lora))
        if index is None or index != self.executing:
            return False
        allocation = self.ready[index]
        for module in (lora.lora_down, lora.lora_up):
            for tensor in _tensors(module):
                position = self.tensor_indices[index][id(tensor)]
                source = allocation.tensors[position]
                if source.dtype == dtype:
                    tensor.data = source
                    continue
                key = (position, dtype)
                if key not in allocation.variants:
                    allocation.variants[key] = source.to(dtype=dtype)
                tensor.data = allocation.variants[key]
        return True

    def owns_lora(self, lora: Any) -> bool:
        return id(lora) in self.lora_indices

    def close(self) -> None:
        if self.closed:
            return
        # Keep every asynchronous allocation owned if the barrier itself fails.
        if self.cuda and (self.ready or self.pending or self.non_block or self.registrations):
            torch.cuda.synchronize(self.device)
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        for entries in (*self.host, self.non_block):
            for entry in entries:
                entry.tensor.data = entry.source
        self.ready.clear()
        self.pending.clear()
        error = None
        with _PIN_LOCK:
            for registration in tuple(self.registrations.values()):
                try:
                    self._unregister(registration)
                except (RuntimeError, OSError) as exc:
                    if error is None:
                        error = exc
        if error is not None:
            raise error
        self.host.clear()
        self.non_block.clear()
        self.copy_stream = None
        if getattr(self.model, "_longcat_block_streamer", None) is self:
            del self.model._longcat_block_streamer
        self.closed = True


@contextmanager
def _streaming_model(
    model: nn.Module, layers_attr: str | list[str], target_device: torch.device, prefetch_count: int
) -> Iterator[nn.Module]:
    """Place blocks for the lifetime of this context and yield the original DiT."""
    streamer = BlockStreamer(model, layers_attr, target_device, prefetch_count)
    try:
        yield model
    finally:
        streamer.close()
