"""Host-memory readback shared by standalone DiT streaming checks."""

from collections import defaultdict
from dataclasses import asdict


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


def _endpoints(torch, storage, offset, length):
    return tuple(
        torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, index, (1,), (1,))
        for index in (offset, offset + length - 1)
    )


class HostEvidence:
    def __init__(self, torch, sources):
        import psutil

        self.torch = torch
        self.process = psutil.Process()
        self.sources = [source for source in sources if source.numel()]
        self.endpoints = {}
        for source in self.sources:
            span = _storage_range(source)
            if span in self.endpoints:
                continue
            storage = source.untyped_storage()
            self.endpoints[span] = _endpoints(torch, storage, 0, storage.nbytes())
        self.samples = {}
        self.initial = None

    def observe(self, phase, streamer=None):
        endpoint_states = {
            span: (first.is_pinned(), last.is_pinned()) for span, (first, last) in self.endpoints.items()
        }
        states = (tuple(source.is_pinned() for source in self.sources), endpoint_states)
        pinned_ranges = [span for span, endpoints in endpoint_states.items() if all(endpoints)]
        registrations = streamer.registrations.values() if streamer is not None else ()
        confirmed = [
            (entry.pointer, entry.pointer + entry.size)
            for entry in registrations
            if all(
                endpoint.is_pinned()
                for endpoint in _endpoints(
                    self.torch, entry.storage, entry.pointer - entry.storage.data_ptr(), entry.size,
                )
            )
        ]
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
            self.samples[phase]["restored_source_pin_state"] = states == self.initial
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
        return set(self.endpoints) == {_storage_range(source) for source in sources if source.numel()}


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
