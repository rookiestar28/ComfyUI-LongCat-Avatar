from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from safetensors import safe_open
from torch import Tensor, nn

from .checkpoint_contract import read_safetensors_header
from .convrot_linear import CONVROT_GROUP_SIZE, ConvRotLinear
from .streaming_host_mappings import describe_shard, windows_host_memory

_BLOCK_COUNT = 48
_PRIMARY_KEY_COUNT = 1608
_DTYPE_COUNTS = {"I8": 768, "F32": 768, "BF16": 1128, "U8": 816}
_CONTROL_MAX_BYTES = 256
_PACKED_PROJECTIONS = {
    "attn.qkv": ("self_attn.q", "self_attn.k", "self_attn.v"),
    "attn.proj": ("self_attn.o",),
    "cross_attn.q_linear": ("cross_attn.q",),
    "cross_attn.kv_linear": ("cross_attn.k", "cross_attn.v"),
    "cross_attn.proj": ("cross_attn.o",),
    "audio_cross_attn.q_linear": ("audio_cross_attn.q_linear",),
    "audio_cross_attn.kv_linear": ("audio_cross_attn.kv_linear",),
    "audio_cross_attn.proj": ("audio_cross_attn.proj",),
    "ffn.w1": ("ffn.w1",),
    "ffn.w2": ("ffn.w2",),
    "ffn.w3": ("ffn.w3",),
    "adaLN_modulation.1": ("modulation.1",),
    "audio_adaLN_modulation.1": ("audio_modulation.1",),
}
_BLOCK_DENSE_PREFIXES = {
    "attn.q_norm": "self_attn.norm_q",
    "attn.k_norm": "self_attn.norm_k",
    "cross_attn.q_norm": "cross_attn.norm_q",
    "cross_attn.k_norm": "cross_attn.norm_k",
    "pre_crs_attn_norm": "norm3",
    "pre_video_crs_attn_norm": "norm_x",
}
_TOP_DENSE_PREFIXES = {
    "final_layer.linear": "head.head",
    "final_layer.adaLN_modulation.1": "head.modulation.1",
    "x_embedder.proj": "patch_embedding",
    "t_embedder.mlp": "time_embedding.mlp",
    "y_embedder.y_proj": "text_embedding",
    "audio_proj": "multitalk_audio_proj",
}

Header = Mapping[str, tuple[str, tuple[int, ...]]]


@dataclass(frozen=True)
class PackedProjection:
    target: str
    inputs: int
    outputs: int
    bias: bool


@dataclass(frozen=True)
class ConvRotLayout:
    tensors: dict[str, tuple[str, ...]]
    packed: tuple[PackedProjection, ...]


def _known_control_names(block_count: int) -> tuple[set[str], set[str]]:
    quant = {
        f"blocks.{index}.{source}.comfy_quant"
        for index in range(block_count)
        for sources in _PACKED_PROJECTIONS.values()
        for source in sources
    }
    attention = {f"blocks.{index}.self_attn.comfy_attention.config" for index in range(block_count)}
    return quant, attention


def _validate_controls_header(header: Header, block_count: int) -> tuple[set[str], set[str]]:
    quant, attention = _known_control_names(block_count)
    controls = {key for key, (dtype, _) in header.items() if dtype == "U8"}
    if controls != quant | attention:
        raise ValueError("ConvRot control keys do not match the required quantization and attention inventory.")
    for key in controls:
        _, shape = header[key]
        if len(shape) != 1 or not 0 < shape[0] <= _CONTROL_MAX_BYTES:
            raise ValueError("ConvRot control tensors must be bounded nonempty byte vectors.")
    return quant, attention


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate control field")
        result[key] = value
    return result


def _validate_control_tensor(tensor: Tensor, expected: Mapping[str, object]) -> None:
    try:
        decoded = json.loads(bytes(tensor.tolist()).decode("utf-8"), object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise ValueError("Invalid ConvRot control JSON.") from exc
    if (not isinstance(decoded, dict) or decoded.keys() != expected.keys()
            or any(type(decoded[key]) is not type(value) or decoded[key] != value for key, value in expected.items())):
        raise ValueError("Unsupported ConvRot quantization or attention control.")


def _map_dense_prefix(name: str, prefixes: Mapping[str, str]) -> str:
    for target, source in prefixes.items():
        if name.startswith(target + "."):
            return source + name[len(target):]
    return name


def _dense_source(name: str) -> str:
    if name.startswith("blocks."):
        _, index, suffix = name.split(".", 2)
        return f"blocks.{index}.{_map_dense_prefix(suffix, _BLOCK_DENSE_PREFIXES)}"
    return _map_dense_prefix(name, _TOP_DENSE_PREFIXES)


def _claim(header: Header, key: str, dtype: str, shape: tuple[int, ...], consumed: set[str]) -> str:
    if key in consumed or header.get(key) != (dtype, shape):
        raise ValueError(f"Missing, reused, or incompatible ConvRot tensor for {key}.")
    consumed.add(key)
    return key


def plan_convrot_layout(header: Header, model: nn.Module, block_count: int) -> ConvRotLayout:
    """Validate every data entry against the native DiT before any weight payload is loaded."""
    tensors: dict[str, tuple[str, ...]] = {}
    packed = []
    consumed: set[str] = set()
    for index in range(block_count):
        prefix = f"blocks.{index}."
        for target, sources in _PACKED_PROJECTIONS.items():
            target = prefix + target
            linear = model.get_submodule(target)
            if not isinstance(linear, nn.Linear) or linear.out_features % len(sources):
                raise ValueError(f"ConvRot target {target} is not a compatible native linear.")
            inputs = linear.in_features
            if inputs < CONVROT_GROUP_SIZE or inputs % CONVROT_GROUP_SIZE:
                raise ValueError(f"ConvRot target {target} has incompatible input groups.")
            rows = linear.out_features // len(sources)
            packed.append(PackedProjection(target, inputs, linear.out_features, linear.bias is not None))
            fields = [("weight", "I8", (rows, inputs)), ("weight_scale", "F32", (rows, 1))]
            if linear.bias is not None:
                fields.append(("bias", "BF16", (rows,)))
            for field, dtype, shape in fields:
                tensors[f"{target}.{field}"] = tuple(
                    _claim(header, f"{prefix}{source}.{field}", dtype, shape, consumed) for source in sources
                )

    for target, tensor in model.state_dict().items():
        if target not in tensors:
            tensors[target] = (_claim(header, _dense_source(target), "BF16", tuple(tensor.shape), consumed),)
    if consumed != {key for key, (dtype, _) in header.items() if dtype != "U8"}:
        raise ValueError("ConvRot contains unused data tensors.")
    return ConvRotLayout(tensors, tuple(packed))


def assign_convrot_state(model: nn.Module, layout: ConvRotLayout, loaded: Mapping[str, Tensor]) -> None:
    """Validate floating payloads, fuse packed lanes, and assign the exact native state."""
    for target, sources in layout.tensors.items():
        for source in sources:
            value = loaded[source]
            if value.is_floating_point() and not bool(value.isfinite().all()):
                raise ValueError(f"Nonfinite ConvRot tensor for {target}.")
            if target.endswith(".weight_scale") and not bool((value > 0).all()):
                raise ValueError(f"Nonpositive ConvRot scales for {target}.")

    state = {
        target: loaded[sources[0]] if len(sources) == 1 else torch.cat([loaded[key] for key in sources], dim=0)
        for target, sources in layout.tensors.items()
    }
    for item in layout.packed:
        model.set_submodule(item.target, ConvRotLinear(item.inputs, item.outputs, item.bias), strict=True)
    if state.keys() != model.state_dict().keys():
        raise ValueError("Converted ConvRot destination inventory differs from the native packed model.")
    model.load_state_dict(state, strict=True, assign=True)


def load_convrot_dit(path: str, build_model: Callable[[], nn.Module]) -> nn.Module:
    """Load the local Avatar 1.6 ConvRot artifact without any dense reconstruction or network access."""
    header = read_safetensors_header(path)
    if Counter(dtype for dtype, _ in header.values()) != _DTYPE_COUNTS:
        raise ValueError("ConvRot source tensor counts do not match the Avatar 1.6 format.")
    quant, attention = _validate_controls_header(header, _BLOCK_COUNT)
    # safe_open validates the exact byte extents and file size before any get_tensor call.
    with safe_open(path, framework="pt", device="cpu") as reader:
        if set(reader.keys()) != header.keys():
            raise ValueError("ConvRot safetensors inventory changed during preflight.")
        for key, spec in header.items():
            view = reader.get_slice(key)
            if (view.get_dtype(), tuple(view.get_shape())) != spec:
                raise ValueError("ConvRot safetensors geometry changed during preflight.")
        del view
        for key in sorted(quant):
            _validate_control_tensor(reader.get_tensor(key), {
                "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE,
            })
        for key in sorted(attention):
            _validate_control_tensor(reader.get_tensor(key), {"attention": "comfy_kitchen_int8"})
        with torch.device("meta"):
            model = build_model()
            if len(model.state_dict()) != _PRIMARY_KEY_COUNT:
                raise ValueError("Unexpected native Avatar 1.6 destination inventory.")
            layout = plan_convrot_layout(header, model, _BLOCK_COUNT)
        loaded = {key: reader.get_tensor(key) for key in header}
        memory = windows_host_memory()
        mapping = describe_shard(memory, path, loaded) if memory is not None else None
        if memory is not None and mapping is None:
            raise ValueError("Unable to identify the Windows ConvRot safetensors mapping.")
    with torch.device("meta"):
        assign_convrot_state(model, layout, loaded)
    del loaded
    if any(
        tensor.device.type != "cpu"
        for tensor in (*model.parameters(), *model.buffers())
    ):
        raise ValueError("ConvRot returned unmaterialized or non-CPU model weights.")
    if mapping is not None:
        # Keep scalar provenance only. The generation's streamer must be able to retire the original mapping.
        model._longcat_shard_mappings = (mapping,)
    return model.eval()
