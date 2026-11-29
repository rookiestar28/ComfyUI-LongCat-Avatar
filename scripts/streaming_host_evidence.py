"""Host-memory readback shared by standalone DiT streaming checks."""

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from runpy import run_path


def range_bytes(ranges):
    total = end = 0
    for start, stop in sorted(ranges):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def block_sources(model):
    return [
        tensor.detach()
        for block in model.blocks
        for tensor in (*block.parameters(), *block.buffers())
        if tensor.numel()
    ]


def streamer_sources(streamer):
    return [entry.source for group in streamer.host for entry in group if entry.source.numel()]


def conversion_readback(streamer):
    if streamer is None:
        return None
    conversion = streamer.host_conversion
    return {**asdict(conversion), "within_bound": conversion.within_bound}


def _storage_range(tensor):
    storage = tensor.untyped_storage()
    pointer = storage.data_ptr()
    return pointer, pointer + storage.nbytes()


def _pin_readback():
    # The paired baseline imports the runtime from its detached checkout.
    # Load the evidence helper from beside the harness without changing that import.
    path = Path(__file__).resolve().parents[1] / "LongCat_Video" / "streaming_host_pins.py"
    return run_path(str(path))["pin_span_endpoints"]


class HostEvidence:
    def __init__(self, torch, sources):
        import psutil

        self.torch = torch
        self.process = psutil.Process()
        self.pin_span = _pin_readback()
        self.source_storages = {
            _storage_range(source): source.untyped_storage() for source in sources if source.numel()
        }
        self.peak_registrations = {}
        self.samples = {}
        self.initial = None

    def observe(self, phase, streamer=None):
        states = {
            span: self.pin_span(storage, 0, span[1] - span[0]) for span, storage in self.source_storages.items()
        }
        pinned_ranges = [span for span, endpoints in states.items() if all(endpoints)]
        registrations = streamer.registrations.values() if streamer is not None else ()
        owned = {
            (entry.pointer, entry.pointer + entry.size): (
                entry.storage, entry.pointer - entry.storage.data_ptr(), entry.size,
            )
            for entry in registrations
        }
        confirmed = [span for span, region in owned.items() if all(self.pin_span(*region))]
        if phase == "peak":
            self.peak_registrations = owned
        get_stats = getattr(self.torch.cuda.memory, "host_memory_stats", None)
        stats = get_stats() if callable(get_stats) else {}
        self.samples[phase] = {
            "working_set_bytes": self.process.memory_info().rss,
            "cuda_pinned_source_bytes": range_bytes(pinned_ranges),
            "owned_registered_bytes": streamer.pinned_bytes if streamer is not None else 0,
            "owned_page_bytes": streamer.pinned_page_bytes if streamer is not None else 0,
            "confirmed_owned_bytes": range_bytes(confirmed),
            "allocator_reserved_bytes": stats.get("reserved_bytes.current"),
            "allocator_allocated_bytes": stats.get("allocated_bytes.current"),
        }
        if phase == "before":
            self.initial = states
        if phase == "after":
            self.samples[phase]["restored_source_pin_state"] = states == self.initial and not any(
                any(self.pin_span(*region)) for region in self.peak_registrations.values()
            )
        return self.samples[phase]

    def passes(self, budget):
        peak, after = (self.samples[phase] for phase in ("peak", "after"))
        return (
            0 < peak["confirmed_owned_bytes"] == peak["owned_registered_bytes"] <= budget
            and 0 < peak["owned_page_bytes"] <= budget
            and after["owned_registered_bytes"] == after["owned_page_bytes"] == 0
            and after["restored_source_pin_state"]
        )

    def same_source_ranges(self, sources):
        return set(self.source_storages) == {_storage_range(source) for source in sources if source.numel()}


def coverage(streamer):
    ranges = defaultdict(set)
    owned = {"direct": set(), "arena": set()}
    for group in streamer.host:
        for entry in group:
            if entry.source.numel():
                span = _storage_range(entry.source)
                ranges[entry.pin_state].add(span)
                if entry.pin_state == "registered":
                    owned["arena" if entry.arena is not None else "direct"].add(span)
    return {
        "total_block_bytes": range_bytes(span for spans in ranges.values() for span in spans),
        "eligible_bytes": range_bytes(
            span for state, spans in ranges.items() if not state.startswith("ineligible_") for span in spans
        ),
        "fallback_bytes": range_bytes(
            span
            for state, spans in ranges.items()
            if state.startswith("fallback_") or state in ("external", "unprepared")
            for span in spans
        ),
        "ineligible_bytes": range_bytes(
            span for state, spans in ranges.items() if state.startswith("ineligible_") for span in spans
        ),
        "registered_by_path": {
            path: {"bytes": range_bytes(spans), "ranges": len(spans)} for path, spans in owned.items()
        },
        "by_reason": {
            reason: {"bytes": range_bytes(spans), "ranges": len(spans)} for reason, spans in sorted(ranges.items())
        },
    }
