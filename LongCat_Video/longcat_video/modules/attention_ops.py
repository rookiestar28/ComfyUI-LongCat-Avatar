import importlib
from functools import lru_cache
from threading import Lock

import torch
import torch.nn.functional as F

from ...attention_contract import ATTENTION_MODE_COMFY_KITCHEN_INT8

_WARNED_FALLBACKS = set()
_FALLBACK_WARNING_LOCK = Lock()
_CK_KERNEL_UNAVAILABLE = (
    "INT8 attention requires the comfy-kitchen CUDA extension on SM75 or newer, "
    "or the HIP extension on an AMD device with matrix cores (RDNA3 or newer)"
)


def callable_or_none(module_name, attr_name):
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    candidate = getattr(module, attr_name, None)
    return candidate if callable(candidate) else None


def warn_attention_fallback(backend, reason, fallback="SDPA"):
    key = (backend, reason, fallback)
    with _FALLBACK_WARNING_LOCK:
        if key in _WARNED_FALLBACKS:
            return
        _WARNED_FALLBACKS.add(key)
    print(f"[WARN] LongCat attention backend '{backend}' unavailable: {reason}; falling back to {fallback}.")


def sdpa_attention(q, k, v, attn_mask=None):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)


@lru_cache(maxsize=1)
def _resolve_ck_int8():
    try:
        module = importlib.import_module("comfy_kitchen")
    except ModuleNotFoundError as exc:
        if exc.name != "comfy_kitchen":
            raise
        return None
    return getattr(module, "int8_attention", None), getattr(module, "int8_attention_is_available", None)


def ck_int8_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    mode = ATTENTION_MODE_COMFY_KITCHEN_INT8
    if q.device.type != "cuda" or torch.version.hip is not None:
        warn_attention_fallback(mode, "unsupported device")
        return None

    backend = _resolve_ck_int8()
    if backend is None:
        warn_attention_fallback(mode, "missing package")
        return None
    kernel, is_available = backend
    if not callable(kernel) or not callable(is_available):
        warn_attention_fallback(mode, "missing API")
        return None
    if not is_available(q.device):
        warn_attention_fallback(mode, "unsupported device")
        return None

    try:
        return kernel(q, k.to(q.dtype), v.to(q.dtype))
    except RuntimeError as exc:
        # Only the operator's explicit availability error is recoverable. Guard hits and CUDA faults must escape.
        if type(exc) is not RuntimeError or str(exc) != _CK_KERNEL_UNAVAILABLE:
            raise
        warn_attention_fallback(mode, "recoverable dispatch error")
        return None


def sage_attention(q, k, v):
    sageattn = callable_or_none("sageattention", "sageattn")
    if sageattn is None:
        sageattn = callable_or_none("sageattn", "sageattn")
    if sageattn is None:
        warn_attention_fallback("sageattn", "missing sageattention.sageattn")
        return None
    if not (q.dtype == k.dtype == v.dtype):
        return sageattn(q, k.to(q.dtype), v.to(q.dtype), dropout_p=0.0, is_causal=False, tensor_layout="HND")
    if q.dtype == torch.float32:
        return sageattn(
            q.to(torch.float16),
            k.to(torch.float16),
            v.to(torch.float16),
            dropout_p=0.0,
            is_causal=False,
            tensor_layout="HND",
        ).to(torch.float32)
    return sageattn(q, k, v, dropout_p=0.0, is_causal=False, tensor_layout="HND")


def sage_attention_3(q, k, v):
    sageattn_blackwell = callable_or_none("sageattn3", "sageattn3_blackwell")
    if sageattn_blackwell is None:
        sageattn_blackwell = callable_or_none("sageattention", "sageattn_blackwell")
    if sageattn_blackwell is None:
        sageattn_blackwell = callable_or_none("sageattn", "sageattn_blackwell")
    if sageattn_blackwell is None:
        warn_attention_fallback("sageattn_3", "missing Blackwell SageAttention3 callable")
        return None
    return sageattn_blackwell(q, k, v, per_block_mean=False)


def sage_varlen_attention(q, k, v, query_seqlen, kv_seqlen):
    sageattn_varlen = callable_or_none("sageattention", "sageattn_varlen")
    if sageattn_varlen is None:
        sageattn_varlen = callable_or_none("sageattn", "sageattn_varlen")
    if sageattn_varlen is None:
        warn_attention_fallback("sageattn_varlen", "missing sageattention.sageattn_varlen")
        return None

    cu_seqlens_q = torch.tensor([0] + [query_seqlen] * len(kv_seqlen), device=q.device).cumsum(0).to(torch.int32)
    cu_seqlens_k = torch.tensor([0] + kv_seqlen, device=q.device).cumsum(0).to(torch.int32)
    max_seqlen_k = max(kv_seqlen)
    q_flat, k_flat, v_flat = q[0], k[0], v[0]
    compute_dtype = torch.float16 if q_flat.dtype == torch.float32 else q_flat.dtype
    q_run = q_flat.to(compute_dtype)
    k_run = k_flat.to(compute_dtype)
    v_run = v_flat.to(compute_dtype)
    restore_float32 = q_flat.dtype == torch.float32
    if not (q_flat.dtype == k_flat.dtype == v_flat.dtype):
        output = sageattn_varlen(
            q_run,
            k_run,
            v_run,
            cu_seqlens_q,
            cu_seqlens_k,
            query_seqlen,
            max_seqlen_k,
            dropout_p=0.0,
            is_causal=False,
        )
        return output.to(torch.float32) if restore_float32 else output
    output = sageattn_varlen(
        q_run,
        k_run,
        v_run,
        cu_seqlens_q,
        cu_seqlens_k,
        query_seqlen,
        max_seqlen_k,
        dropout_p=0.0,
        is_causal=False,
    )
    return output.to(torch.float32) if restore_float32 else output
