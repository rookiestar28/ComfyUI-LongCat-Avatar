"""Per-run DMD/OPSD LoRA mix selection for Avatar 1.6.

Avatar 1.6 ships two distillation LoRAs. The loader attaches both and enables only the DMD one (the Avatar 1.5
behavior). A sampling run can instead mix them: for the first ``steps`` denoising steps the DiT uses
``alpha * DMD + (1 - alpha) * OPSD``, and for the remaining steps OPSD only. This module holds the pure,
torch-free rules for that choice, so the Sampler node and the tests share one definition:

* the accepted ranges and defaults;
* which model types the mix applies to (Avatar 1.6 only; Avatar 1.5 ignores the values);
* how a run applies the mix to the DiT and how it puts the DiT back afterwards.

The embedded DiT owns the mechanism (``enable_lora_mix`` and ``set_lora_mix_step``); nothing here reimplements it.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .checkpoint_contract import AVATAR_V16
from .model_contract import require_supported_model_type

LORA_MIX_MIN_STEPS = 1
LORA_MIX_MAX_STEPS = 8
# The README of the upstream Avatar 1.6 release documents 4 and 1.0, while the demo scripts' argparse defaults are 3
# and 0.5 (and the README prose wrongly calls 4/1.0 "disable mixing"). The Sampler follows the documented values.
LORA_MIX_DEFAULT_STEPS = 4
LORA_MIX_MIN_ALPHA = 0.0
LORA_MIX_MAX_ALPHA = 1.0
LORA_MIX_DEFAULT_ALPHA = 1.0
DMD_LORA_KEY = "dmd"
OPSD_LORA_KEY = "opsd"


@dataclass(frozen=True)
class LoraMixSelection:
    """The validated LoRA mix values of one run and whether the loaded model type uses them."""

    model_type: str
    applicable: bool
    steps: int
    alpha: float


def _resolve_steps(steps: object) -> int:
    if isinstance(steps, bool) or steps is None:
        raise TypeError(f"lora_mix_steps must be an integer, not {steps!r}.")
    try:
        value = float(steps)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(f"lora_mix_steps must be an integer, not {steps!r}.") from None
    if not math.isfinite(value) or value != int(value):
        raise ValueError(f"lora_mix_steps must be a whole number from {LORA_MIX_MIN_STEPS} to {LORA_MIX_MAX_STEPS}, got {steps!r}.")
    resolved = int(value)
    if not LORA_MIX_MIN_STEPS <= resolved <= LORA_MIX_MAX_STEPS:
        raise ValueError(f"lora_mix_steps must be from {LORA_MIX_MIN_STEPS} to {LORA_MIX_MAX_STEPS}, got {resolved}.")
    return resolved


def _resolve_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or alpha is None:
        raise TypeError(f"lora_mix_alpha must be a number, not {alpha!r}.")
    try:
        resolved = float(alpha)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(f"lora_mix_alpha must be a number, not {alpha!r}.") from None
    if not math.isfinite(resolved) or not LORA_MIX_MIN_ALPHA <= resolved <= LORA_MIX_MAX_ALPHA:
        raise ValueError(f"lora_mix_alpha must be from {LORA_MIX_MIN_ALPHA} to {LORA_MIX_MAX_ALPHA}, got {alpha!r}.")
    return resolved


def resolve_lora_mix_selection(model_type: str, steps: object, alpha: object) -> LoraMixSelection:
    """Validate the mix values for any supported model type and mark whether they apply.

    The values are validated even for Avatar 1.5, where they are ignored, so a bad API prompt fails the same way
    on every model instead of silently passing on one of them.
    """
    resolved_type = require_supported_model_type(model_type)
    return LoraMixSelection(
        model_type=resolved_type,
        applicable=resolved_type == AVATAR_V16,
        steps=_resolve_steps(steps),
        alpha=_resolve_alpha(alpha),
    )


def apply_lora_mix(dit: Any, selection: LoraMixSelection) -> None:
    """Enable the DMD/OPSD mix on the DiT for one run; do nothing when the model type does not use it."""
    if not selection.applicable:
        return
    dit.enable_lora_mix(DMD_LORA_KEY, OPSD_LORA_KEY, selection.alpha, selection.steps)


def restore_lora_mix_baseline(dit: Any) -> None:
    """Put the DiT back into the state the loader leaves: no mix, DMD enabled at full strength, OPSD idle.

    CRITICAL: call this after every run that applied a mix, also when the run failed. ``enable_lora_mix`` stores the
    mix in ``dit.lora_mix_config``, and the DiT consults that config at every denoising step. Without this reset a
    later run (or the next workflow execution on the cached model) would still switch LoRAs step by step from a
    stale config, and ``set_lora_mix_step`` leaves the DMD/OPSD multipliers and ``use_lora`` flags at whatever the
    last step set, which is not the DMD-only state a run without a mix expects. Do not "simplify" this to
    ``dit.lora_mix_config = None``: that alone leaves the last step's multipliers in place.
    ``_lora_mix_active`` is left alone on purpose; ``set_lora_mix_step`` returns early while the config is ``None``
    and ``enable_lora_mix`` resets it.

    CRITICAL: this function must never raise for a network that is not loaded. It runs in the Sampler's ``finally``
    block, and the most likely failure of the run is ``enable_lora_mix`` itself raising
    ``KeyError("LoRA keys not loaded: ...")`` before it changes anything. A bare ``dit.lora_dict[key]`` here would
    raise a second ``KeyError`` that replaces the original error the user needs to see (the original survives only as
    its context) and would skip the DMD re-enable below. Skip the missing networks instead; do not index
    ``lora_dict`` directly.
    """
    dit.lora_mix_config = None
    loaded = dit.lora_dict
    for key in (DMD_LORA_KEY, OPSD_LORA_KEY):
        if key not in loaded:
            continue
        network = loaded[key]
        network.set_multiplier(1.0)
        network.set_use_lora(True)
    if DMD_LORA_KEY in loaded:
        dit.enable_loras([DMD_LORA_KEY])


def describe_lora_mix(selection: LoraMixSelection) -> str:
    """Return the one-line, public-safe run summary of the mix decision."""
    if selection.applicable:
        return (
            f"LongCat LoRA mix: model_type={selection.model_type}, steps={selection.steps}, "
            f"alpha={selection.alpha}, continuation KV cache off."
        )
    return (
        f"LongCat LoRA mix: not applicable for {selection.model_type} "
        "(lora_mix_steps and lora_mix_alpha are ignored); continuation KV cache on."
    )


__all__ = [
    "DMD_LORA_KEY",
    "LORA_MIX_DEFAULT_ALPHA",
    "LORA_MIX_DEFAULT_STEPS",
    "LORA_MIX_MAX_ALPHA",
    "LORA_MIX_MAX_STEPS",
    "LORA_MIX_MIN_ALPHA",
    "LORA_MIX_MIN_STEPS",
    "OPSD_LORA_KEY",
    "LoraMixSelection",
    "apply_lora_mix",
    "describe_lora_mix",
    "resolve_lora_mix_selection",
    "restore_lora_mix_baseline",
]
