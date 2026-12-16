"""E2Net model and backbones."""

from .e2net import BACKBONES, E2Net, load_imagenet_weights, read_weights

__all__ = ["BACKBONES", "E2Net", "load_imagenet_weights", "read_weights"]
