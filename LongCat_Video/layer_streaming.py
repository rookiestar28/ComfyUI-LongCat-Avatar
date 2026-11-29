"""Bounded DiT block placement and event-synchronized CUDA look-ahead."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import logging
from mmap import PAGESIZE
import os
from threading import Lock
from time import perf_counter
from typing import Any

import torch
from torch import nn

from .performance_contract import effective_prefetch_count, streamed_lora_modules
from .streaming_host_mappings import ShardMapping, WindowsHostMemory, windows_host_memory
from .streaming_host_pins import pin_span_endpoints


logger = logging.getLogger(__name__)
STREAMING_PINNED_RAM_FRACTION = 0.40
_COPY_STREAM_LOCK = Lock()
_COPY_STREAMS: dict[int, torch.cuda.Stream] = {}
_PIN_LOCK = Lock()
_REGISTRATIONS: dict[int, _Registration] = {}
_CONVERSION_PRIVATE_ALLOWANCE = 64 * 1024 * 1024
_CONVERSION_FREE_FLOOR = 32 * 1024**3


def _copy_stream_for(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _COPY_STREAM_LOCK:
        stream = _COPY_STREAMS.get(index)
        if stream is None:
            # Cached allocator blocks are stream-keyed. A new stream per streamer strands
            # cached blocks and grows reserved VRAM across generations until allocator retries.
            stream = torch.cuda.Stream(device=torch.device("cuda", index))
            _COPY_STREAMS[index] = stream
        return stream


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


def prune_host_arenas(model: nn.Module) -> None:
    layout = getattr(model, "_longcat_host_arenas", None)
    if not layout:
        return

    roots = [model]
    for index, lora in streamed_lora_modules(model):
        if index is not None:
            roots.extend((lora.lora_down, lora.lora_up))
    live = {
        _storage_key(tensor)
        for root in roots
        for tensor in _tensors(root)
        if tensor.device.type == "cpu" and tensor.layout == torch.strided
    }
    # Eager placement can replace CPU storages. Retaining orphaned regions
    # keeps a second copy of the DiT alive on the host.
    for key in layout.keys() - live:
        del layout[key]


def _storage_bytes(storage: torch.UntypedStorage, offset: int, size: int) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, offset, (size,), (1,))


def _range_is_pinned(storage: torch.UntypedStorage, offset: int, size: int) -> bool:
    return all(pin_span_endpoints(storage, offset, size))


def _retained_mappings(tensor: torch.Tensor, memory: WindowsHostMemory) -> set[int]:
    mappings = set()
    view: torch.Tensor | None = tensor
    while view is not None:
        if view.device.type == "cpu" and view.layout == torch.strided:
            pointer = view.untyped_storage().data_ptr()
            base = memory.mapped_base(pointer) if pointer else None
            if base is not None:
                mappings.add(base)
        view = view._base
    return mappings


@dataclass(frozen=True)
class _Arena:
    storage: torch.UntypedStorage
    offset: int
    size: int


@dataclass
class _HostConversion:
    rss_before_bytes: int | None = None
    rss_peak_bytes: int | None = None
    private_before_bytes: int | None = None
    private_peak_bytes: int | None = None
    largest_arena_bytes: int = 0
    largest_shard_payload_bytes: int = 0
    arena_count: int = 0
    seconds: float = 0.0
    available_physical_bytes: int | None = None
    available_commit_bytes: int | None = None
    projected_extra_bytes: int = 0
    skipped: str | None = None
    shards: list[_ShardRelease] = field(default_factory=list)
    straddling_blocks: dict[int, list[int]] = field(default_factory=dict)

    @property
    def within_bound(self) -> bool:
        return (
            self.skipped is None
            and self.private_before_bytes is not None
            and self.private_peak_bytes is not None
            and self.private_peak_bytes <= self.private_before_bytes
            + self.largest_shard_payload_bytes + self.largest_arena_bytes + _CONVERSION_PRIVATE_ALLOWANCE
        )


@dataclass
class _ShardRelease:
    ordinal: int
    payload_bytes: int
    private_before_bytes: int
    rss_before_bytes: int
    resident_before_bytes: int
    private_after_bytes: int
    rss_after_bytes: int
    resident_after_bytes: int
    released: bool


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
    bindings: list[tuple[dict[str, torch.Tensor | None], str]] = field(default_factory=list)
    mapping_bases: set[int] = field(default_factory=set)

    def rebind(self, source: torch.Tensor) -> None:
        self.tensor.data = source
        self.source = source

    def replace(self, tensor: torch.Tensor, source: torch.Tensor) -> None:
        for registry, name in self.bindings:
            registry[name] = tensor
        self.tensor, self.source = tensor, source


@dataclass
class _StorageWork:
    entries: list[_HostTensor] = field(default_factory=list)
    blocks: set[int] = field(default_factory=set)
    size: int = 0
    mapped: bool = False


@dataclass
class _ShardWork:
    arenas: dict[int, list[_StorageWork]] = field(default_factory=dict)
    private_copies: list[_StorageWork] = field(default_factory=list)
    detach: list[_HostTensor] = field(default_factory=list)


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
        self.non_block_placed = False
        self.host_conversion = _HostConversion()
        self.shard_mappings: tuple[ShardMapping, ...] = getattr(model, "_longcat_shard_mappings", ())
        self.windows_memory: WindowsHostMemory | None = None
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
                    self.copy_stream = _copy_stream_for(self.device)
                    self.budget = _pin_budget()
                except RuntimeError:
                    self._warn_once("CUDA copy stream unavailable")
        if self.copy_stream is None:
            self._warn_once("async streaming is disabled or CUDA is unavailable")

        groups = [list(_tensors(block)) for block in self.blocks]
        binding_roots = [self.model]
        for index, lora in streamed_lora_modules(self.model):
            if index is not None and index < len(groups):
                self.lora_indices[id(lora)] = index
                groups[index].extend(_tensors(lora.lora_down))
                groups[index].extend(_tensors(lora.lora_up))
                binding_roots.extend((lora.lora_down, lora.lora_up))

        bindings: dict[int, list[tuple[dict[str, torch.Tensor | None], str]]] = defaultdict(list)
        modules = {module for root in binding_roots for module in root.modules()}
        for module in modules:
            for registry in (module._parameters, module._buffers):
                for name, tensor in registry.items():
                    if tensor is not None:
                        bindings[id(tensor)].append((registry, name))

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
                block_host.append(_HostTensor(tensor, original, bindings=bindings[id(tensor)]))

        for tensor in _tensors(self.model):
            if id(tensor) not in assigned:
                original = tensor.data
                self.non_block.append(_HostTensor(tensor, original, bindings=bindings[id(tensor)]))

        prune_host_arenas(self.model)

        for index, block in enumerate(self.blocks):
            self.hooks.append(block.register_forward_pre_hook(lambda module, args, i=index: self._before(i)))
            self.hooks.append(
                block.register_forward_hook(lambda module, args, result, i=index: self._after(i, result), always_call=True)
            )

    def place_non_block(self) -> None:
        if not self.non_block_placed:
            self.prepare_host_layout()
            for entry in self.non_block:
                entry.tensor.data = entry.source.to(self.device)
            self.non_block_placed = True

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
                start_pinned, end_pinned = pin_span_endpoints(storage, offset, size)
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

    def _schedule_conversion(
        self, memory: WindowsHostMemory, layout: dict[tuple[int, int], _Arena],
    ) -> list[_ShardWork] | None:
        ordinals = {shard.base: index for index, shard in enumerate(self.shard_mappings)}
        private_phase = len(ordinals)
        groups = [_ShardWork() for _ in range(private_phase + 1)]
        first_phase = [private_phase] * len(self.blocks)
        sources: dict[tuple[int, int], _StorageWork] = {}

        for index, group in enumerate([*self.host, self.non_block]):
            for entry in group:
                source = entry.source
                if source.device.type != "cpu" or source.layout != torch.strided:
                    continue
                entry.mapping_bases = _retained_mappings(entry.tensor, memory)
                if entry.mapping_bases - ordinals.keys():
                    return None
                key = _storage_key(source)
                if not key[1]:
                    if entry.mapping_bases:
                        groups[min(ordinals[base] for base in entry.mapping_bases)].detach.append(entry)
                    continue
                entry.arena = layout.get(key)
                if entry.arena is not None and not entry.mapping_bases:
                    continue
                work = sources.setdefault(key, _StorageWork(size=key[1]))
                work.entries.append(entry)
                work.mapped = memory.mapped_base(key[0]) is not None
                if index < len(self.blocks):
                    work.blocks.add(index)
                    phases = {ordinals[base] for base in entry.mapping_bases}
                    if phases:
                        first_phase[index] = min(first_phase[index], min(phases))
                        self.host_conversion.straddling_blocks.setdefault(index, []).extend(phases)

        for work in sources.values():
            for base in {base for entry in work.entries for base in entry.mapping_bases}:
                phase = ordinals[base]
                for index in work.blocks:
                    first_phase[index] = min(first_phase[index], phase)
        self.host_conversion.straddling_blocks = {
            index: sorted({i + 1 for i in phases})
            for index, phases in self.host_conversion.straddling_blocks.items()
            if len(set(phases)) > 1
        }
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

        for key, work in sorted(sources.items()):
            phase = min(
                (ordinals[base] for entry in work.entries for base in entry.mapping_bases),
                default=private_phase,
            )
            pack = work.mapped
            if work.blocks and not pack and key in overlapping and work.entries[0].arena is None:
                try:
                    pack = not _range_is_pinned(work.entries[0].source.untyped_storage(), 0, work.size)
                except (RuntimeError, OSError):
                    pass  # A range whose pin state is unknown can still fall back at registration.
            if work.blocks and pack:
                owner = min(work.blocks, key=lambda index: (first_phase[index], index))
                group = groups[first_phase[owner]]
                group.arenas.setdefault(owner, []).append(work)
            elif work.mapped:
                groups[phase].private_copies.append(work)
            elif phase != private_phase:
                groups[phase].detach.extend(entry for entry in work.entries if entry.mapping_bases)
        return groups

    @staticmethod
    def _publish_storage(
        conversions: list[tuple[_HostTensor, torch.UntypedStorage]], sample: Callable[[], int],
    ) -> None:
        staged = []
        for entry, storage in conversions:
            old = entry.source
            tensor = entry.tensor
            with torch.inference_mode(tensor.is_inference()):
                view = torch.empty(0, dtype=old.dtype, device="cpu").set_(
                    storage, old.storage_offset(), old.shape, old.stride(),
                )
                replacement = view
                if entry.mapping_bases:
                    if isinstance(tensor, nn.Parameter):
                        replacement = nn.Parameter(view, requires_grad=tensor.requires_grad)
                    else:
                        # Device placement retargets the binding's .data. Its CPU
                        # source must be a separate object or eviction becomes a no-op.
                        replacement = view.detach().requires_grad_(tensor.requires_grad)
            staged.append((entry, tensor, old, replacement, view))
        rebound = 0
        try:
            for entry, _, _, replacement, view in staged:
                if entry.mapping_bases:
                    # A data swap leaves the old tensor's mapped view base alive.
                    entry.replace(replacement, view)
                else:
                    entry.rebind(view)
                rebound += 1
                sample()
        except BaseException:
            for entry, tensor, old, _, _ in reversed(staged[:rebound]):
                if entry.mapping_bases:
                    entry.replace(tensor, old)
                else:
                    entry.rebind(old)
            raise

    @staticmethod
    def _copy_into(work: _StorageWork, storage: torch.UntypedStorage, length: int) -> None:
        _storage_bytes(storage, 0, length).copy_(
            _storage_bytes(work.entries[0].source.untyped_storage(), 0, length)
        )

    def _pack_arena(
        self, sources: list[_StorageWork], size: int, sample: Callable[[], int],
    ) -> dict[tuple[int, int], _Arena]:
        backing = torch.empty(size + 2 * PAGESIZE, dtype=torch.uint8, device="cpu").untyped_storage()
        start = PAGESIZE + (-backing.data_ptr()) % PAGESIZE
        arena = _Arena(backing, start, size)
        offset = start
        conversions = []
        regions = {}
        for work in sources:
            region = backing[offset : offset + work.size]
            self._copy_into(work, region, work.size)
            conversions.extend((entry, region) for entry in work.entries)
            regions[(region.data_ptr(), work.size)] = arena
            offset += _round_up_to_page(work.size)
            sample()
        self._publish_storage(conversions, sample)
        for entry, _ in conversions:
            entry.arena = arena
        return regions

    def _skip_layout(self, reason: str) -> None:
        self.host_conversion.skipped = reason
        self.host_api = None
        self.host_fallback = reason
        self._warn_once(reason)

    def _convert_host_sources(self) -> None:
        import psutil

        metrics = self.host_conversion
        try:
            memory = windows_host_memory()
        except (AttributeError, OSError):
            memory = None
        if memory is None:
            self._skip_layout("fallback_mapping_readback_unavailable")
            return
        self.windows_memory = memory

        layout = getattr(self.model, "_longcat_host_arenas", None)
        if layout is None:
            layout = self.model._longcat_host_arenas = {}
        process = psutil.Process()
        try:
            groups = self._schedule_conversion(memory, layout)
            if groups is None:
                self._skip_layout("fallback_shard_mapping_unknown")
                return
            before = process.memory_info()
            metrics.rss_before_bytes = metrics.rss_peak_bytes = before.rss
            metrics.private_before_bytes = metrics.private_peak_bytes = before.private
            metrics.available_physical_bytes, metrics.available_commit_bytes = memory.available()
            live_shards = {
                index for index, shard in enumerate(self.shard_mappings)
                if memory.mapped_base(shard.base) == shard.base
            }
        except (psutil.Error, OSError, AttributeError):
            self._skip_layout("fallback_conversion_preflight_unavailable")
            return

        sizes = {
            index: sum(_round_up_to_page(work.size) for work in blocks)
            for group in groups for index, blocks in group.arenas.items()
        }
        largest_arena = max((size + 2 * PAGESIZE for size in sizes.values()), default=0)
        metrics.largest_shard_payload_bytes = max(
            (self.shard_mappings[index].payload_bytes for index in live_shards), default=0,
        )
        extra = metrics.largest_shard_payload_bytes + largest_arena + _CONVERSION_PRIVATE_ALLOWANCE
        metrics.projected_extra_bytes = extra
        headroom = min(metrics.available_physical_bytes, metrics.available_commit_bytes) - extra
        if (live_shards or sizes) and headroom < _CONVERSION_FREE_FLOOR:
            self._skip_layout("fallback_conversion_headroom")
            return
        ceiling = before.private + extra

        current_rss = before.rss

        def sample() -> int:
            nonlocal current_rss
            current = process.memory_info()
            current_rss = current.rss
            metrics.rss_peak_bytes = max(metrics.rss_peak_bytes, current.rss)
            metrics.private_peak_bytes = max(metrics.private_peak_bytes, current.private)
            if current.private > ceiling:
                raise HostStorePreparationError("host conversion exceeded the private-commit bound")
            return current.private

        def check_allocation(size: int) -> None:
            if sample() + size > ceiling:
                raise HostStorePreparationError("insufficient private-commit room for the next host allocation")

        for ordinal, group in enumerate(groups):
            shard = self.shard_mappings[ordinal] if ordinal in live_shards else None
            shard_private_before = sample()
            shard_rss_before = current_rss
            resident_before = memory.mapped_resident_bytes(shard) if shard is not None else 0
            for index, sources in sorted(group.arenas.items()):
                allocation_size = sizes[index] + 2 * PAGESIZE
                check_allocation(allocation_size)
                metrics.largest_arena_bytes = max(metrics.largest_arena_bytes, allocation_size)
                layout.update(self._pack_arena(sources, sizes[index], sample))
                metrics.arena_count += 1
                sample()
            for work in group.private_copies:
                check_allocation(work.size)
                storage = torch.empty(work.size, dtype=torch.uint8, device="cpu").untyped_storage()
                self._copy_into(work, storage, work.size)
                sample()
                self._publish_storage([(entry, storage) for entry in work.entries], sample)
            self._publish_storage(
                [(entry, entry.source.untyped_storage()) for entry in group.detach], sample,
            )
            shard_private_after = sample()
            if shard is not None:
                resident_after = memory.mapped_resident_bytes(shard)
                released = memory.mapped_base(shard.base) != shard.base
                metrics.shards.append(_ShardRelease(
                    ordinal + 1, shard.payload_bytes, shard_private_before, shard_rss_before, resident_before,
                    shard_private_after, current_rss, resident_after, released,
                ))
                if not released or resident_after:
                    raise HostStorePreparationError("original shard mapping retained after conversion")
        if not metrics.within_bound:
            raise HostStorePreparationError("host conversion exceeded the private-commit bound")
        if self.shard_mappings:
            # Keep the scalar addresses only on this streamer for the final readback. Windows can reuse them later.
            self.model._longcat_shard_mappings = ()

    def remaining_shard_mappings(self) -> int | None:
        if self.windows_memory is None:
            return None
        return sum(self.windows_memory.mapped_base(shard.base) == shard.base for shard in self.shard_mappings)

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
                    self._convert_host_sources()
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

    def _restore_host_bindings(self) -> None:
        for entries in (*self.host, self.non_block):
            for entry in entries:
                entry.tensor.data = entry.source
        self.ready.clear()
        self.pending.clear()
        self.executing = None
        self.started = False
        self.non_block_placed = False

    def release_device_weights(self) -> None:
        """Drain the device window while retaining the reusable host store."""
        if not (self.ready or self.pending or self.non_block_placed):
            return
        # VAE decode must not overlap the DiT window. Wait for both copy and
        # compute readers before dropping the owned allocations.
        if self.cuda:
            torch.cuda.synchronize(self.device)
        self._restore_host_bindings()

    def close(self) -> None:
        if self.closed:
            return
        # Keep every asynchronous allocation owned if the barrier itself fails.
        if self.cuda and (self.ready or self.pending or self.non_block or self.registrations):
            torch.cuda.synchronize(self.device)
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        self._restore_host_bindings()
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
        streamer.place_non_block()
        yield model
    finally:
        streamer.close()
