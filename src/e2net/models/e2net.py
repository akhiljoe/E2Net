"""E2Net: an efficient encoder-decoder for real-time semantic segmentation.

The ASPP and decoder design derives from LiteSeg by Taha Emara (CC BY-NC 4.0).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .efficientnet import EFFICIENTNET_LITES, EFFICIENTNETS, IMAGENET_URLS, EfficientNet, EfficientNetLite
from .layers import ASPPBranch, SamePadConv2d, SeparableConv2d
from .mobilenetv3 import MobileNetV3Small

BACKBONES = (*EFFICIENTNETS, *EFFICIENTNET_LITES, "mobilenetv3_small")
ASPP_RATES = (1, 3, 6, 9)
WIDTH = 96
LOW_LEVEL_CHANNELS = 24
_LEGACY_PREFIXES = ("eff_features.", "efflite_features.", "mobv3_features.")


def build_backbone(name: str) -> EfficientNet | EfficientNetLite | MobileNetV3Small:
    """Create a backbone by name."""
    if name in EFFICIENTNETS:
        return EfficientNet(name)
    if name in EFFICIENTNET_LITES:
        return EfficientNetLite(name)
    if name == "mobilenetv3_small":
        return MobileNetV3Small()
    raise ValueError(f"Unknown backbone {name!r}. Choose one of: {', '.join(BACKBONES)}")


class E2Net(nn.Module):
    """E2Net segmentation model.

    Args:
        backbone: One of ``BACKBONES``.
        num_classes: Number of output classes.
        initial_block: ``"enet"`` for the ENet-style initial block (thesis stages 3 to 5) or
            ``"strided"`` for two strided convolutions (stages 1 and 2).
        activation: ``"relu"`` with batch normalisation, or ``"elu"`` without it (stage 2).
        dropout: Spatial dropout probability (stages 4 and 5 use 0.25).
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        num_classes: int = 19,
        initial_block: str = "enet",
        activation: str = "relu",
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if initial_block not in ("enet", "strided"):
            raise ValueError(f"initial_block must be 'enet' or 'strided', got {initial_block!r}")
        if activation not in ("relu", "elu"):
            raise ValueError(f"activation must be 'relu' or 'elu', got {activation!r}")
        self.initial_block, self.activation = initial_block, activation

        # Used only by the "strided" variant, but present in every thesis checkpoint.
        self._conv_stem_low_1 = SamePadConv2d(3, 3, 3, 2, image_size=224, bias=False)
        self._conv_stem_low_2 = SamePadConv2d(3, LOW_LEVEL_CHANNELS, 3, 2, image_size=224, bias=False)
        self.backbone = build_backbone(backbone)
        features = self.backbone.out_channels
        if initial_block == "enet":
            self.initial_conv2d = nn.Conv2d(3, 13, 3, 2, 1, bias=False)
            self.initial_maxpool = nn.MaxPool2d(3, 2, 1)
            self.initial_batchnorm = nn.BatchNorm2d(16)
            self.initial_conv2d_2 = nn.Conv2d(16, LOW_LEVEL_CHANNELS, 3, 2, 1, bias=False)
        self.dropout = nn.Dropout2d(dropout)

        def norm_act() -> list[nn.Module]:
            return [nn.ELU()] if activation == "elu" else [nn.BatchNorm2d(WIDTH), nn.ReLU()]

        self.aspp1, self.aspp2, self.aspp3, self.aspp4 = (
            ASPPBranch(features, WIDTH, rate) for rate in ASPP_RATES
        )
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(features, WIDTH, 1, bias=False), *norm_act()
        )
        self.conv1 = SeparableConv2d(features + 5 * WIDTH, WIDTH)
        self.bn1 = nn.BatchNorm2d(WIDTH)  # Not applied by the "elu" variant.
        self.last_conv = nn.Sequential(
            SeparableConv2d(LOW_LEVEL_CHANNELS + WIDTH, WIDTH, 3, 1),
            *norm_act(),
            SeparableConv2d(WIDTH, WIDTH, 3, 1),
            *norm_act(),
            nn.Conv2d(WIDTH, num_classes, 1),
        )

    def _low_level(self, image: Tensor) -> Tensor:
        if self.initial_block == "strided":
            return self._conv_stem_low_2(self._conv_stem_low_1(image))
        x = torch.cat((self.initial_conv2d(image), self.initial_maxpool(image)), dim=1)
        return self.initial_conv2d_2(F.relu(self.initial_batchnorm(x)))

    def forward(self, image: Tensor) -> Tensor:
        """Return per-pixel logits with the spatial size of ``image``."""
        height, width = image.shape[-2:]
        low = self.dropout(self._low_level(image))
        x = self.backbone(image)
        pooled = F.interpolate(
            self.global_avg_pool(x), size=x.shape[-2:], mode="bilinear", align_corners=True
        )
        x = torch.cat((x, self.aspp1(x), self.aspp2(x), self.aspp3(x), self.aspp4(x), pooled), dim=1)
        x = self.conv1(self.dropout(x))
        x = F.elu(x) if self.activation == "elu" else F.relu(self.bn1(x))
        quarter = (math.ceil(height / 4), math.ceil(width / 4))
        x = F.interpolate(x, size=quarter, mode="bilinear", align_corners=True)
        x = self.last_conv(self.dropout(torch.cat((x, low), dim=1)))
        return F.interpolate(x, size=(height, width), mode="bilinear", align_corners=True)


def load_imagenet_weights(model: E2Net, backbone: str) -> bool:
    """Load ImageNet weights into the encoder. Returns False if none are available."""
    if backbone not in IMAGENET_URLS:
        return False
    state = torch.hub.load_state_dict_from_url(IMAGENET_URLS[backbone], map_location="cpu", weights_only=True)
    model.backbone.load_state_dict(state)
    return True


def read_weights(path: str | Path) -> dict[str, Tensor]:
    """Read model weights from a training checkpoint or an original thesis checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    renamed = {}
    for key, value in state.items():
        for prefix in _LEGACY_PREFIXES:
            if key.startswith(prefix):
                key = "backbone." + key[len(prefix) :]
                break
        renamed[key] = value
    return renamed
