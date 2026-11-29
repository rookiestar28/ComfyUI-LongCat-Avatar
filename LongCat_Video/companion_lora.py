from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .checkpoint_contract import read_safetensors_header, safe_display_path


if TYPE_CHECKING:
    from torch import Tensor


COMFYORG_LORA_RANK = 128
COMFYORG_LORA_ALPHA = 64
_PROJECTION_GROUPS = (
    ("attn.qkv", ("self_attn.q", "self_attn.k", "self_attn.v")),
    ("attn.proj", ("self_attn.o",)),
    ("cross_attn.q_linear", ("cross_attn.q",)),
    ("cross_attn.kv_linear", ("cross_attn.k", "cross_attn.v")),
    ("ffn.w1", ("ffn.w1",)),
    ("ffn.w2", ("ffn.w2",)),
    ("ffn.w3", ("ffn.w3",)),
)


@dataclass(frozen=True)
class AvatarLoraLayout:
    depth: int
    hidden_size: int
    ffn_size: int
    rank: int = COMFYORG_LORA_RANK

    def groups(self) -> Iterator[tuple[str, tuple[str, ...], int, int]]:
        for block in range(self.depth):
            for target, sources in _PROJECTION_GROUPS:
                in_features = self.ffn_size if target == "ffn.w2" else self.hidden_size
                out_features = self.ffn_size if target in ("ffn.w1", "ffn.w3") else self.hidden_size
                yield (
                    f"blocks.{block}.{target}",
                    tuple(f"diffusion_model.blocks.{block}.{source}" for source in sources),
                    in_features,
                    out_features,
                )


# Avatar 1.6 has 48 blocks at hidden width 4096, with the SwiGLU inner width
# reduced to 2/3 of 4x hidden width and rounded up to a multiple of 256.
AVATAR_V16_LORA_LAYOUT = AvatarLoraLayout(depth=48, hidden_size=4096, ffn_size=11008)


def _source_header(layout: AvatarLoraLayout) -> dict[str, tuple[str, tuple[int, ...]]]:
    header = {}
    for _, sources, in_features, out_features in layout.groups():
        for name in sources:
            header[f"{name}.lora_down.weight"] = ("BF16", (layout.rank, in_features))
            header[f"{name}.lora_up.weight"] = ("BF16", (out_features, layout.rank))
            header[f"{name}.alpha"] = ("BF16", ())
    return header


def validate_comfyorg_lora_headers(dmd_path: str, opsd_path: str) -> None:
    expected = _source_header(AVATAR_V16_LORA_LAYOUT)
    for path in (dmd_path, opsd_path):
        actual = read_safetensors_header(path)
        if actual != expected:
            missing = len(expected.keys() - actual.keys())
            extra = len(actual.keys() - expected.keys())
            mismatched = sum(actual[key] != expected[key] for key in actual.keys() & expected.keys())
            raise ValueError(
                f"Invalid Comfy-Org LoRA header in {safe_display_path(path)}: "
                f"{missing} missing, {extra} unexpected, {mismatched} wrong dtype or shape."
            )


def convert_comfyorg_lora(
    state: Mapping[str, Tensor],
    layout: AvatarLoraLayout = AVATAR_V16_LORA_LAYOUT,
) -> dict[str, Tensor]:
    import torch

    expected = _source_header(layout)
    if state.keys() != expected.keys():
        raise ValueError("Comfy-Org LoRA tensor keys do not match the required projection groups.")
    for key, (_, shape) in expected.items():
        tensor = state[key]
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
            raise ValueError(f"Invalid Comfy-Org LoRA tensor dtype or shape: {key}")
        if key.endswith(".alpha") and tensor.item() != COMFYORG_LORA_ALPHA:
            raise ValueError(f"Invalid Comfy-Org LoRA alpha: {key} must be 64.")

    converted = {}
    for target, sources, _, _ in layout.groups():
        escaped = "lora___lorahyphen___" + target.replace(".", "___lorahyphen___")
        downs = [state[f"{source}.lora_down.weight"] for source in sources]
        ups = [state[f"{source}.lora_up.weight"] for source in sources]
        converted[f"{escaped}.alpha_scale"] = torch.tensor(COMFYORG_LORA_ALPHA / layout.rank, dtype=torch.float32)
        if len(sources) == 1:
            converted[f"{escaped}.lora_down.weight"] = downs[0]
            converted[f"{escaped}.lora_up.weight"] = ups[0]
        else:
            converted[f"{escaped}.lora_down.weight"] = torch.cat(downs, dim=0)
            for index, up in enumerate(ups):
                converted[f"{escaped}.lora_up.blocks.{index}.weight"] = up
    return converted
