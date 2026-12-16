"""EfficientNet and EfficientNet-Lite feature extractors.

The classifier layers are unused here. They are kept so that ImageNet weights and thesis
checkpoints load with an exact key match. EfficientNet follows the structure and parameter
names of EfficientNet-PyTorch by Luke Melas-Kyriazi (Apache-2.0).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import SamePadConv2d, drop_connect, round_filters, round_repeats

# repeats, kernel, stride, expansion, input channels, output channels
BLOCKS = (
    (1, 3, 1, 1, 32, 16),
    (2, 3, 2, 6, 16, 24),
    (2, 5, 2, 6, 24, 40),
    (3, 3, 2, 6, 40, 80),
    (3, 5, 1, 6, 80, 112),
    (4, 5, 2, 6, 112, 192),
    (1, 3, 1, 6, 192, 320),
)
# width multiplier, depth multiplier, reference image size
EFFICIENTNETS = {"efficientnet_b0": (1.0, 1.0, 224), "efficientnet_b1": (1.0, 1.1, 240)}
EFFICIENTNET_LITES = {"efficientnet_lite0": (1.0, 1.0), "efficientnet_lite1": (1.0, 1.1)}
IMAGENET_URLS = {
    "efficientnet_b0": "https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b0-355c32eb.pth",
    "efficientnet_b1": "https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b1-f1951068.pth",
}
DROP_CONNECT = 0.2


def batch_norm(channels: int) -> nn.BatchNorm2d:
    """Batch normalisation with the EfficientNet constants."""
    return nn.BatchNorm2d(channels, eps=1e-3, momentum=0.01)


class MBConv(nn.Module):
    """EfficientNet inverted residual block with squeeze-and-excitation."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int, expand: int, size: int) -> None:
        super().__init__()
        self.expand, self.skip = expand, stride == 1 and cin == cout
        mid, squeezed = cin * expand, max(1, cin // 4)
        if expand != 1:
            self._expand_conv = nn.Conv2d(cin, mid, 1, bias=False)
            self._bn0 = batch_norm(mid)
        self._depthwise_conv = SamePadConv2d(
            mid, mid, kernel, stride, image_size=size, groups=mid, bias=False
        )
        self._bn1 = batch_norm(mid)
        self._se_reduce = nn.Conv2d(mid, squeezed, 1)
        self._se_expand = nn.Conv2d(squeezed, mid, 1)
        self._project_conv = nn.Conv2d(mid, cout, 1, bias=False)
        self._bn2 = batch_norm(cout)

    def forward(self, inputs: Tensor, drop_rate: float = 0.0) -> Tensor:
        x = inputs
        if self.expand != 1:
            x = F.silu(self._bn0(self._expand_conv(x)))
        x = F.silu(self._bn1(self._depthwise_conv(x)))
        scale = self._se_expand(F.silu(self._se_reduce(F.adaptive_avg_pool2d(x, 1))))
        x = self._bn2(self._project_conv(torch.sigmoid(scale) * x))
        return drop_connect(x, drop_rate, self.training) + inputs if self.skip else x


class EfficientNet(nn.Module):
    """EfficientNet-b0 or b1 without pooling and classification. Output stride 32."""

    out_channels = 1280

    def __init__(self, name: str) -> None:
        super().__init__()
        width, depth, size = EFFICIENTNETS[name]
        self._conv_stem = SamePadConv2d(3, round_filters(32, width), 3, 2, image_size=size, bias=False)
        self._bn0 = batch_norm(round_filters(32, width))
        size = math.ceil(size / 2)
        self._blocks = nn.ModuleList()
        cout = 0
        for repeats, kernel, stride, expand, block_in, block_out in BLOCKS:
            cin, cout = round_filters(block_in, width), round_filters(block_out, width)
            for index in range(round_repeats(repeats, depth)):
                step = stride if index == 0 else 1
                self._blocks.append(MBConv(cin if index == 0 else cout, cout, kernel, step, expand, size))
                size = math.ceil(size / step)
        self._conv_head = nn.Conv2d(cout, self.out_channels, 1, bias=False)
        self._bn1 = batch_norm(self.out_channels)
        self._fc = nn.Linear(self.out_channels, 1000)

    def forward(self, x: Tensor) -> Tensor:
        x = F.silu(self._bn0(self._conv_stem(x)))
        for index, block in enumerate(self._blocks):
            x = block(x, DROP_CONNECT * index / len(self._blocks))
        return F.silu(self._bn1(self._conv_head(x)))


class LiteMBConv(nn.Module):
    """EfficientNet-Lite block: ReLU6, no squeeze-and-excitation."""

    def __init__(self, cin: int, cout: int, kernel: int, stride: int, expand: int) -> None:
        super().__init__()
        self.expand, self.skip = expand, stride == 1 and cin == cout
        mid = cin * expand
        if expand != 1:
            self._expand_conv = nn.Conv2d(cin, mid, 1, bias=False)
            self._bn0 = batch_norm(mid)
        self._depthwise_conv = nn.Conv2d(mid, mid, kernel, stride, (kernel - 1) // 2, groups=mid, bias=False)
        self._bn1 = batch_norm(mid)
        self._project_conv = nn.Conv2d(mid, cout, 1, bias=False)
        self._bn2 = batch_norm(cout)

    def forward(self, inputs: Tensor, drop_rate: float = 0.0) -> Tensor:
        x = inputs
        if self.expand != 1:
            x = F.relu6(self._bn0(self._expand_conv(x)))
        x = F.relu6(self._bn1(self._depthwise_conv(x)))
        x = self._bn2(self._project_conv(x))
        return drop_connect(x, drop_rate, self.training) + inputs if self.skip else x


class EfficientNetLite(nn.Module):
    """EfficientNet-Lite0 or Lite1 without pooling and classification. Output stride 32."""

    out_channels = 1280

    def __init__(self, name: str) -> None:
        super().__init__()
        width, depth = EFFICIENTNET_LITES[name]
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), batch_norm(32), nn.ReLU6(inplace=True)
        )
        self.blocks = nn.ModuleList()
        cout = 0
        for i, (repeats, kernel, stride, expand, block_in, block_out) in enumerate(BLOCKS):
            cin = block_in if i == 0 else round_filters(block_in, width)
            cout = round_filters(block_out, width)
            count = repeats if i in (0, len(BLOCKS) - 1) else round_repeats(repeats, depth)
            stage = nn.ModuleList([LiteMBConv(cin, cout, kernel, stride, expand)])
            stage.extend(LiteMBConv(cout, cout, kernel, 1, expand) for _ in range(count - 1))
            self.blocks.append(stage)
        self.head = nn.Sequential(
            nn.Conv2d(cout, self.out_channels, 1, bias=False),
            batch_norm(self.out_channels),
            nn.ReLU6(inplace=True),
        )
        self.fc = nn.Linear(self.out_channels, 19)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan))

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        index = 0
        for stage in self.blocks:
            assert isinstance(stage, nn.ModuleList)
            for block in stage:
                # The rate is divided by the number of stages, not blocks, as in the thesis code.
                x = block(x, DROP_CONNECT * index / len(self.blocks))
                index += 1
        return self.head(x)
