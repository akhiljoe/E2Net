"""Prediction on arbitrary images."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .data import colourise, image_to_tensor


@torch.no_grad()
def predict(
    model: nn.Module, image: Image.Image, device: torch.device, size: tuple[int, int] | None = None
) -> np.ndarray:
    """Return a training-id mask with the original image size.

    Args:
        model: A trained model.
        image: Input image.
        device: Device that holds the model.
        size: Optional ``(height, width)`` to resize the network input to.
    """
    model.eval()
    resized = image if size is None else image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    logits = model(image_to_tensor(resized).unsqueeze(0).to(device))
    if logits.shape[-2:] != (image.height, image.width):
        logits = F.interpolate(logits, size=(image.height, image.width), mode="bilinear")
    return logits.argmax(1)[0].byte().cpu().numpy()


def overlay(image: Image.Image, mask: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """Blend a coloured mask over the image."""
    return Image.blend(image.convert("RGB"), Image.fromarray(colourise(mask)), alpha)
