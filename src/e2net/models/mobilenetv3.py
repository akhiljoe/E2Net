"""MobileNetV3-Small feature extractor.

The final convolution and classifier are unused but kept for checkpoint compatibility.
"""

from __future__ import annotations

import math

from torch import Tensor, nn

# kernel, expansion, output channels, squeeze-and-excitation, hard swish, stride
SMALL = (
    (3, 1, 16, True, False, 2),
    (3, 4.5, 24, False, False, 2),
    (3, 3.67, 24, False, False, 1),
    (5, 4, 40, True, True, 2),
    (5, 6, 40, True, True, 1),
    (5, 6, 40, True, True, 1),
    (5, 3, 48, True, True, 1),
    (5, 3, 48, True, True, 1),
    (5, 6, 96, True, True, 2),
    (5, 6, 96, True, True, 1),
    (5, 6, 96, True, True, 1),
)


def make_divisible(value: float, divisor: int = 8) -> int:
    """Round to a multiple of ``divisor`` without dropping more than 10%."""
    rounded = max(divisor, int(value + divisor / 2) // divisor * divisor)
    return rounded + divisor if rounded < 0.9 * value else rounded


class SqueezeExcite(nn.Module):
    """Channel attention with a hard sigmoid gate."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = make_divisible(channels // 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels), nn.Hardsigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, channels = x.shape[:2]
        return x * self.fc(self.avg_pool(x).view(batch, channels)).view(batch, channels, 1, 1)


class InvertedResidual(nn.Module):
    """MobileNetV3 block."""

    def __init__(
        self, cin: int, mid: int, cout: int, kernel: int, stride: int, use_se: bool, use_hs: bool
    ) -> None:
        super().__init__()
        self.identity = stride == 1 and cin == cout

        def act() -> nn.Module:
            return nn.Hardswish() if use_hs else nn.ReLU(inplace=True)

        se: nn.Module = SqueezeExcite(mid) if use_se else nn.Identity()
        depthwise = [
            nn.Conv2d(mid, mid, kernel, stride, (kernel - 1) // 2, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
        ]
        project = [nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout)]
        if cin == mid:
            self.conv = nn.Sequential(*depthwise, act(), se, *project)
        else:
            expand = [nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), act()]
            self.conv = nn.Sequential(*expand, *depthwise, se, act(), *project)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.conv(x) if self.identity else self.conv(x)


class MobileNetV3Small(nn.Module):
    """MobileNetV3-Small returning the last 96-channel feature map. Output stride 32."""

    out_channels = 96

    def __init__(self) -> None:
        super().__init__()
        channels = 16
        layers: list[nn.Module] = [
            nn.Sequential(
                nn.Conv2d(3, channels, 3, 2, 1, bias=False), nn.BatchNorm2d(channels), nn.Hardswish()
            )
        ]
        mid = channels
        for kernel, expand, cout, use_se, use_hs, stride in SMALL:
            mid = make_divisible(channels * expand)
            layers.append(InvertedResidual(channels, mid, cout, kernel, stride, use_se, use_hs))
            channels = cout
        self.features = nn.Sequential(*layers)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.Hardswish()
        )
        self.classifier = nn.Sequential(
            nn.Linear(mid, 1024), nn.Hardswish(), nn.Dropout(0.2), nn.Linear(1024, 1000)
        )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan))
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.features(x)
