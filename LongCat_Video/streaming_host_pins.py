"""Exact-address CUDA host-pin readback for CPU storage spans."""

from ctypes import c_ubyte

import torch


def pin_span_endpoints(storage: torch.UntypedStorage, offset: int, size: int) -> tuple[bool, bool]:
    """Read both endpoints while the caller's storage keeps their memory alive."""
    base = storage.data_ptr()
    if not base or offset < 0 or size <= 0 or offset + size > storage.nbytes():
        raise RuntimeError("pin readback is outside the backing storage")

    def is_address_pinned(address: int) -> bool:
        # Tensor.is_pinned checks the storage base. A strided or offset view
        # would query the allocation base outside an aligned registered interior.
        byte = (c_ubyte * 1).from_address(address)
        probe = torch.frombuffer(byte, dtype=torch.uint8, count=1)
        if probe.untyped_storage().data_ptr() != address:
            raise RuntimeError("pin readback did not preserve the requested address")
        return probe.is_pinned()

    return is_address_pinned(base + offset), is_address_pinned(base + offset + size - 1)
