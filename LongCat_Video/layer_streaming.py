"""Bounded DiT block placement and event-synchronized CUDA look-ahead."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import logging
from mmap import PAGESIZE
import os
from threading import Lock
from typing import Any

import torch
from torch import nn

from .performance_contract import effective_prefetch_count, streamed_lora_modules


logger = logging.getLogger(__name__)
STREAMING_PINNED_RAM_FRACTION = 0.40
_PIN_LOCK = Lock()
_REGISTRATIONS: dict[int, _Registration] = {}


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


@dataclass
class _Registration:
    storage: torch.UntypedStorage
    pointer: int
    size: int
    page_start: int
    page_end: int
    device: torch.device
    api: Any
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
        self.host_prepared = False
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

    def _register(self, source: torch.Tensor, api: Any) -> str:
        if not source.is_contiguous() or not source.numel():
            return "ineligible_layout"
        storage = source.untyped_storage()
        pointer, size = storage.data_ptr(), storage.nbytes()
        if not pointer or not size:
            return "ineligible_layout"
        page_start = pointer // PAGESIZE * PAGESIZE
        page_end = (pointer + size + PAGESIZE - 1) // PAGESIZE * PAGESIZE
        with _PIN_LOCK:
            try:
                already_pinned = source.is_pinned()
            except (RuntimeError, OSError):
                return "fallback_pin_verification"
            existing = _REGISTRATIONS.get(pointer)
            if existing is not None and existing.size == size and existing.verified:
                if not already_pinned:
                    return "fallback_pin_verification"
                if pointer not in self.registrations:
                    existing.users += 1
                    self.registrations[pointer] = existing
                return "registered"
            if any(page_start < reg.page_end and reg.page_start < page_end for reg in _REGISTRATIONS.values()):
                return "ineligible_overlap"
            if already_pinned:
                # Only borrow a whole range whose original storage endpoints
                # are both CUDA-pinned. It never enters the ownership registry.
                end = torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, size - 1, (1,), (1,))
                start = end if size == 1 else torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, 0, (1,), (1,))
                try:
                    return "external" if start.is_pinned() and end.is_pinned() else "ineligible_overlap"
                except (RuntimeError, OSError):
                    return "fallback_pin_verification"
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
            registration = _Registration(storage, pointer, size, page_start, page_end, self.device, api)
            _REGISTRATIONS[pointer] = self.registrations[pointer] = registration
            try:
                registration.verified = source.is_pinned()
            except (RuntimeError, OSError):
                registration.verified = False
            if not registration.verified:
                self._unregister(registration)
                return "fallback_pin_verification"
            return "registered"

    def prepare_host_store(self) -> None:
        """Register the original block storage without copying weights or running a block."""
        if self.host_prepared:
            return
        api = None
        status = "fallback_async_unavailable"
        if self.copy_stream is not None:
            status = "fallback_budget"
        if self.copy_stream is not None and self.budget > 0:
            status = "fallback_api"
            try:
                with torch.cuda.device(self.device):
                    runtime = torch.cuda.cudart()
                    if callable(runtime.cudaHostRegister) and callable(runtime.cudaHostUnregister):
                        api = runtime
            except (AttributeError, RuntimeError, OSError):
                pass
        with torch.cuda.device(self.device) if api is not None else nullcontext():
            for group in self.host:
                for entry in group:
                    entry.pin_state = self._register(entry.source, api) if api is not None else status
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
