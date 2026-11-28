"""Bounded DiT block placement and event-synchronized CUDA look-ahead."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import logging
import os
from threading import Lock
from typing import Any

import torch
from torch import nn

from .performance_contract import effective_prefetch_count, streamed_lora_modules


logger = logging.getLogger(__name__)
STREAMING_PINNED_RAM_FRACTION = 0.40
_PIN_LOCK = Lock()
_PLUGIN_PINNED_BYTES = 0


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


def _reserve_pin(size: int, budget: int) -> bool:
    global _PLUGIN_PINNED_BYTES
    with _PIN_LOCK:
        if _PLUGIN_PINNED_BYTES + size > budget:
            return False
        _PLUGIN_PINNED_BYTES += size
        return True


def _release_pin(size: int) -> None:
    global _PLUGIN_PINNED_BYTES
    with _PIN_LOCK:
        _PLUGIN_PINNED_BYTES -= size


@dataclass
class _HostTensor:
    tensor: torch.Tensor
    source: torch.Tensor
    owns_pin: bool = False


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
        self.executing: int | None = None
        self.hooks: list[Any] = []
        self.host: list[list[_HostTensor]] = []
        self.non_block: list[_HostTensor] = []
        self.ready: dict[int, _Allocation] = {}
        self.pending: deque[tuple[Any, _Allocation]] = deque()
        self.lora_indices: dict[int, int] = {}
        self.tensor_indices: list[dict[int, int]] = []
        self.pinned_bytes = 0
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

    def _prepare_host_block(self, block_host: list[_HostTensor]) -> None:
        if self.copy_stream is None:
            return
        for entry in block_host:
            source = entry.source
            if source.is_pinned():
                continue
            size = source.numel() * source.element_size()
            if not _reserve_pin(size, self.budget):
                self._warn_once("the plugin pin budget is unavailable or exhausted")
                return
            try:
                pinned = source.pin_memory()
            except BaseException as exc:
                _release_pin(size)
                if not isinstance(exc, (RuntimeError, OSError)):
                    raise
                self._warn_once("unable to pin block weights")
                return
            entry.source = pinned
            entry.tensor.data = pinned
            entry.owns_pin = True
            self.pinned_bytes += size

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
        async_copy = self.copy_stream is not None and not force_sync and all(e.source.is_pinned() for e in entries)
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
            for entries in self.host:
                self._prepare_host_block(entries)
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
        if self.cuda and (self.ready or self.pending or self.non_block):
            torch.cuda.synchronize(self.device)
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        for entries in (*self.host, self.non_block):
            for entry in entries:
                source = entry.source
                if not entry.owns_pin:
                    entry.tensor.data = source
                    continue
                size = source.numel() * source.element_size()
                pageable = torch.empty_like(source, pin_memory=False).copy_(source)
                entry.tensor.data = pageable
                entry.source = pageable
                entry.owns_pin = False
                del source
                _release_pin(size)
                self.pinned_bytes -= size
        self.ready.clear()
        self.pending.clear()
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
