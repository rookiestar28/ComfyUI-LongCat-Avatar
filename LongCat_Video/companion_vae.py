from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


_RESIDUAL_KEYS = (
    ("residual.0.gamma", "norm1.gamma"),
    ("residual.2.weight", "conv1.weight"),
    ("residual.2.bias", "conv1.bias"),
    ("residual.3.gamma", "norm2.gamma"),
    ("residual.6.weight", "conv2.weight"),
    ("residual.6.bias", "conv2.bias"),
)
_ATTENTION_KEYS = ("norm.gamma", "to_qkv.weight", "to_qkv.bias", "proj.weight", "proj.bias")
_PARAMETERS = ("weight", "bias")


def _wan21_key_pairs() -> dict[str, str]:
    pairs = {}

    def parameters(source: str, destination: str) -> None:
        for parameter in _PARAMETERS:
            pairs[f"{source}.{parameter}"] = f"{destination}.{parameter}"

    def residual(source: str, destination: str, shortcut: bool = False) -> None:
        for original, converted in _RESIDUAL_KEYS:
            pairs[f"{source}.{original}"] = f"{destination}.{converted}"
        if shortcut:
            parameters(f"{source}.shortcut", f"{destination}.conv_shortcut")

    parameters("conv1", "quant_conv")
    parameters("conv2", "post_quant_conv")
    for side in ("encoder", "decoder"):
        parameters(f"{side}.conv1", f"{side}.conv_in")
        pairs[f"{side}.head.0.gamma"] = f"{side}.norm_out.gamma"
        parameters(f"{side}.head.2", f"{side}.conv_out")
        for source, target in ((0, 0), (2, 1)):
            residual(f"{side}.middle.{source}", f"{side}.mid_block.resnets.{target}")
        for parameter in _ATTENTION_KEYS:
            pairs[f"{side}.middle.1.{parameter}"] = f"{side}.mid_block.attentions.0.{parameter}"

    for step in (0, 1, 3, 4, 6, 7, 9, 10):
        residual(f"encoder.downsamples.{step}", f"encoder.down_blocks.{step}", shortcut=step in (3, 6))
    for step in (2, 5, 8):
        source, target = f"encoder.downsamples.{step}", f"encoder.down_blocks.{step}"
        parameters(f"{source}.resample.1", f"{target}.resample.1")
        if step != 2:
            parameters(f"{source}.time_conv", f"{target}.time_conv")

    for stage, start in enumerate((0, 4, 8, 12)):
        for block in range(3):
            residual(
                f"decoder.upsamples.{start + block}",
                f"decoder.up_blocks.{stage}.resnets.{block}",
                shortcut=(stage, block) == (1, 0),
            )
    for stage, step in enumerate((3, 7, 11)):
        source, target = f"decoder.upsamples.{step}", f"decoder.up_blocks.{stage}.upsamplers.0"
        parameters(f"{source}.resample.1", f"{target}.resample.1")
        if step != 11:
            parameters(f"{source}.time_conv", f"{target}.time_conv")
    return pairs


def convert_wan21_vae(
    state: Mapping[str, Tensor], expected: Mapping[str, Tensor]
) -> dict[str, Tensor]:
    pairs = _wan21_key_pairs()
    if state.keys() != pairs.keys():
        missing = len(pairs.keys() - state.keys())
        extra = len(state.keys() - pairs.keys())
        raise ValueError(f"Wan 2.1 VAE source keys do not match: {missing} missing, {extra} unexpected.")
    destinations = set(pairs.values())
    if len(destinations) != len(pairs):
        raise ValueError("Wan 2.1 VAE converter has colliding destinations.")
    if destinations != expected.keys():
        missing = len(expected.keys() - destinations)
        extra = len(destinations - expected.keys())
        raise ValueError(f"Wan 2.1 VAE destination keys do not match: {missing} missing, {extra} unexpected.")

    converted = {}
    for source, destination in pairs.items():
        tensor = state[source]
        # The pinned Wan 2.1 file keeps the same projection ranks as AutoencoderKLWan,
        # including the final 1x1 dimensions of the middle attention convolutions.
        if tensor.shape != expected[destination].shape:
            raise ValueError(f"Wan 2.1 VAE shape mismatch at {destination}.")
        converted[destination] = tensor
    return converted
