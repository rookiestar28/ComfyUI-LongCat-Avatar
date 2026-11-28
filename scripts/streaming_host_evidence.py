"""Host-memory readback shared by standalone DiT streaming checks."""

from collections import defaultdict


def _range(tensor):
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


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


def _storage_range(tensor):
    storage = tensor.untyped_storage()
    pointer = storage.data_ptr()
    return pointer, pointer + storage.nbytes()


class HostEvidence:
    def __init__(self, torch, sources):
        import psutil

        self.torch = torch
        self.process = psutil.Process()
        self.sources = [source for source in sources if source.numel()]
        self.endpoints = {}
        for source in self.sources:
            span = _storage_range(source)
            if span in self.endpoints or not source.is_contiguous():
                continue
            storage = source.untyped_storage()
            self.endpoints[span] = tuple(
                torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, offset, (1,), (1,))
                for offset in (0, storage.nbytes() - 1)
            )
        self.samples = {}
        self.initial = None

    def observe(self, phase, streamer=None):
        endpoint_states = {
            span: (first.is_pinned(), last.is_pinned()) for span, (first, last) in self.endpoints.items()
        }
        states = (tuple(source.is_pinned() for source in self.sources), endpoint_states)
        pinned_ranges = [span for span, endpoints in endpoint_states.items() if all(endpoints)]
        confirmed = set(pinned_ranges)
        registrations = streamer.registrations.values() if streamer is not None else ()
        owned = {(entry.pointer, entry.pointer + entry.size) for entry in registrations}
        get_stats = getattr(self.torch.cuda.memory, "host_memory_stats", None)
        stats = get_stats() if callable(get_stats) else {}
        self.samples[phase] = {
            "working_set_bytes": self.process.memory_info().rss,
            "cuda_pinned_source_bytes": range_bytes(pinned_ranges),
            "owned_registered_bytes": streamer.pinned_bytes if streamer is not None else 0,
            "owned_page_bytes": streamer.pinned_page_bytes if streamer is not None else 0,
            "confirmed_owned_bytes": range_bytes(owned.intersection(confirmed)),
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


def coverage(streamer):
    ranges = defaultdict(set)
    for group in streamer.host:
        for entry in group:
            if entry.source.numel():
                ranges[entry.pin_state].add(_range(entry.source))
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
        "by_reason": {
            reason: {"bytes": range_bytes(spans), "ranges": len(spans)} for reason, spans in sorted(ranges.items())
        },
    }
