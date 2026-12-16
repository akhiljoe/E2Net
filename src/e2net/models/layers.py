"""Layers shared by the E2Net encoder and decoder."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SamePadConv2d(nn.Conv2d):
    """Convolution with TensorFlow-style "same" padding fixed at construction.

    Padding is computed for ``image_size`` and reused for every input, as in the thesis.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        *,
        image_size: int,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride, groups=groups, bias=bias)
        out_size = math.ceil(image_size / stride)
        pad = max((out_size - 1) * stride + kernel_size - image_size, 0)
        self._same_pad = (pad // 2, pad - pad // 2, pad // 2, pad - pad // 2)

    def forward(self, x: Tensor) -> Tensor:
        if any(self._same_pad):
            x = F.pad(x, self._same_pad)
        return super().forward(x)


class SeparableConv2d(nn.Module):
    """Depthwise convolution followed by a pointwise convolution."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 1, padding: int = 0, dilation: int = 1
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, in_channels, kernel_size, 1, padding, dilation, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.pointwise(self.conv1(x))


class ASPPBranch(nn.Module):
    """One branch of the atrous spatial pyramid pooling module."""

    def __init__(self, in_channels: int, out_channels: int, rate: int) -> None:
        super().__init__()
        self.rate = rate
        if rate == 1:
            self.atrous_convolution = SeparableConv2d(in_channels, out_channels)
        else:
            self.conv1 = SeparableConv2d(out_channels, out_channels, 3, 1)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.atrous_convolution = SeparableConv2d(in_channels, out_channels, 3, rate, rate)
        self.bn = nn.BatchNorm2d(out_channels)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight)

    def forward(self, x: Tensor) -> Tensor:
        x = self.bn(self.atrous_convolution(x))
        if self.rate != 1:
            x = F.relu(self.bn1(self.conv1(x)))
        return x


def drop_connect(x: Tensor, rate: float, training: bool) -> Tensor:
    """Randomly drop whole residual branches during training."""
    if not training or rate == 0:
        return x
    keep = 1.0 - rate
    mask = torch.floor(keep + torch.rand(x.shape[0], 1, 1, 1, dtype=x.dtype, device=x.device))
    return x / keep * mask


def round_filters(filters: int, multiplier: float, divisor: int = 8) -> int:
    """Scale a channel count and round it to a multiple of ``divisor``."""
    scaled = filters * multiplier
    rounded = max(divisor, int(scaled + divisor / 2) // divisor * divisor)
    return int(rounded + divisor if rounded < 0.9 * scaled else rounded)


def round_repeats(repeats: int, multiplier: float) -> int:
    """Scale a block repeat count, rounding up."""
    return math.ceil(multiplier * repeats)
