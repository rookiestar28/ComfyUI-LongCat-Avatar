from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

CONVROT_GROUP_SIZE = 256


def reconstruct_convrot_weight(weight: Tensor, scale: Tensor) -> Tensor:
    """Restore each independent 256-column group in FP32."""
    values = weight.to(torch.float32, copy=True).mul_(scale).reshape(-1, 4, 4, 4, 4)
    # H4 = (all ones) / 2 - (anti-diagonal identity). Apply its four Kronecker factors
    # elementwise so ambient autocast or TF32 settings cannot reduce reconstruction precision.
    for axis in range(1, 5):
        values = values.sum(dim=axis, keepdim=True).mul_(0.5) - values.flip((axis,))
    return values.reshape(weight.shape)


class ConvRotLinear(nn.Module):
    """Packed ConvRot storage with a temporary compute weight per forward."""

    weight: Tensor
    weight_scale: Tensor
    bias: Tensor | None

    def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
        super().__init__()
        if in_features < CONVROT_GROUP_SIZE or in_features % CONVROT_GROUP_SIZE:
            raise ValueError("ConvRot linear input features must be a positive multiple of 256.")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32))
        self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16) if bias else None)

    def forward(self, x: Tensor) -> Tensor:
        weight = reconstruct_convrot_weight(self.weight, self.weight_scale).to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)
