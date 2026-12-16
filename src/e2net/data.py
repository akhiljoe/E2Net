"""Cityscapes dataset, joint image/mask transforms and colour palette."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

IGNORE_INDEX = 255
CROP_SIZE = (512, 1024)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# name, Cityscapes label id, colour
CLASSES: tuple[tuple[str, int, tuple[int, int, int]], ...] = (
    ("road", 7, (128, 64, 128)),
    ("sidewalk", 8, (244, 35, 232)),
    ("building", 11, (70, 70, 70)),
    ("wall", 12, (102, 102, 156)),
    ("fence", 13, (190, 153, 153)),
    ("pole", 17, (153, 153, 153)),
    ("traffic light", 19, (250, 170, 30)),
    ("traffic sign", 20, (220, 220, 0)),
    ("vegetation", 21, (107, 142, 35)),
    ("terrain", 22, (152, 251, 152)),
    ("sky", 23, (70, 130, 180)),
    ("person", 24, (220, 20, 60)),
    ("rider", 25, (255, 0, 0)),
    ("car", 26, (0, 0, 142)),
    ("truck", 27, (0, 0, 70)),
    ("bus", 28, (0, 60, 100)),
    ("train", 31, (0, 80, 100)),
    ("motorcycle", 32, (0, 0, 230)),
    ("bicycle", 33, (119, 11, 32)),
)
CLASS_NAMES = tuple(name for name, _, _ in CLASSES)
NUM_CLASSES = len(CLASSES)
_TRAIN_IDS = np.full(256, IGNORE_INDEX, dtype=np.uint8)
_PALETTE = np.zeros((256, 3), dtype=np.uint8)
for _index, (_, _label, _colour) in enumerate(CLASSES):
    _TRAIN_IDS[_label] = _index
    _PALETTE[_index] = _colour

Pair = tuple[Image.Image, Image.Image]


def encode_labels(label_ids: np.ndarray) -> np.ndarray:
    """Map Cityscapes label ids to training ids 0-18, and everything else to 255."""
    return _TRAIN_IDS[label_ids]


def colourise(mask: np.ndarray) -> np.ndarray:
    """Convert a training-id mask to an RGB image. Ignored pixels are black."""
    return _PALETTE[mask.astype(np.uint8)]


def image_to_tensor(image: Image.Image) -> Tensor:
    """Convert an RGB image to a normalised CHW tensor."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    array = (array - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class TrainTransform:
    """Thesis augmentation: flip, scale by 0.2-0.8, crop to 512x1024, rotate by up to 5 degrees.

    An image that is smaller than the crop after scaling is stretched to the crop size.
    """

    def __init__(
        self,
        crop_size: Sequence[int] = CROP_SIZE,
        scale: tuple[float, float] = (0.2, 0.8),
        degrees: float = 5.0,
    ) -> None:
        self.crop_size, self.scale, self.degrees = tuple(crop_size), scale, degrees

    def __call__(self, image: Image.Image, mask: Image.Image) -> Pair:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        factor = random.uniform(*self.scale)
        size = (int(image.width * factor), int(image.height * factor))
        image = image.resize(size, Image.Resampling.BILINEAR)
        mask = mask.resize(size, Image.Resampling.NEAREST)

        height, width = self.crop_size
        if image.width < width or image.height < height:
            image = image.resize((width, height), Image.Resampling.BILINEAR)
            mask = mask.resize((width, height), Image.Resampling.NEAREST)
        else:
            left = random.randint(0, image.width - width)
            top = random.randint(0, image.height - height)
            box = (left, top, left + width, top + height)
            image, mask = image.crop(box), mask.crop(box)

        angle = random.uniform(-self.degrees, self.degrees)
        image = image.rotate(angle, Image.Resampling.BILINEAR)
        mask = mask.rotate(angle, Image.Resampling.NEAREST, fillcolor=IGNORE_INDEX)
        return image, mask


class CentreCrop:
    """Centre crop. This is the evaluation view used for the thesis scores."""

    def __init__(self, size: Sequence[int] = CROP_SIZE) -> None:
        self.size = tuple(size)

    def __call__(self, image: Image.Image, mask: Image.Image) -> Pair:
        height, width = self.size
        left, top = round((image.width - width) / 2), round((image.height - height) / 2)
        box = (left, top, left + width, top + height)
        return image.crop(box), mask.crop(box)


class Cityscapes(Dataset[tuple[Tensor, Tensor]]):
    """Cityscapes image and mask pairs.

    Expects the official layout: ``leftImg8bit/<split>/<city>`` with ``gtFine`` or ``gtCoarse``.

    Args:
        root: Dataset directory.
        split: ``"train"`` or ``"val"``.
        labels: ``"fine"`` or ``"coarse"``. Coarse labels cover the same images.
        transform: Joint image and mask transform.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        labels: str = "fine",
        transform: Callable[[Image.Image, Image.Image], Pair] | None = None,
    ) -> None:
        if labels not in ("fine", "coarse"):
            raise ValueError(f"labels must be 'fine' or 'coarse', got {labels!r}")
        root, kind = Path(root), "gtFine" if labels == "fine" else "gtCoarse"
        image_dir = root / "leftImg8bit" / split
        images = sorted(image_dir.glob("*/*_leftImg8bit.png"))
        if not images:
            raise FileNotFoundError(f"No images found in {image_dir}")
        self.pairs = []
        for image in images:
            stem = image.name.removesuffix("_leftImg8bit.png")
            mask = root / kind / split / image.parent.name / f"{stem}_{kind}_labelIds.png"
            self.pairs.append((image, mask))
        missing = [mask for _, mask in self.pairs if not mask.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} label files are missing, for example {missing[0]}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_path, mask_path = self.pairs[index]
        try:
            image = Image.open(image_path).convert("RGB")
            mask = Image.fromarray(encode_labels(np.array(Image.open(mask_path), dtype=np.uint8)))
        except OSError as error:
            raise OSError(f"Could not read {image_path} or {mask_path}: {error}") from error
        if image.size != mask.size:
            raise ValueError(f"{image_path} is {image.size} but its mask is {mask.size}")
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        return image_to_tensor(image), torch.from_numpy(np.array(mask, dtype=np.int64))
