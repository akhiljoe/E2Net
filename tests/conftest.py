"""Shared fixtures. All tests run on synthetic data unless marked otherwise."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from e2net.config import Config, DataConfig, ModelConfig, Phase

ROOT = Path(__file__).resolve().parents[1]


def write_sample(root: Path, split: str, name: str, rng: np.random.Generator) -> None:
    """Write a small image whose colour depends on its label: road below, sky above."""
    labels = np.full((128, 256), 7, np.uint8)
    labels[:64] = 23
    labels[:, :8] = 0  # void
    image = np.where(labels[..., None] == 23, 220, 60) + rng.integers(-20, 20, (128, 256, 3))
    for kind, array in (("leftImg8bit", image.astype(np.uint8)), ("gtFine", labels), ("gtCoarse", labels)):
        folder = root / kind / split / "testcity"
        folder.mkdir(parents=True, exist_ok=True)
        suffix = kind if kind == "leftImg8bit" else f"{kind}_labelIds"
        Image.fromarray(array).save(folder / f"{name}_{suffix}.png")


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    for split, count in (("train", 4), ("val", 2)):
        for index in range(count):
            write_sample(tmp_path / "cityscapes", split, f"{split}_{index:06d}", rng)
    return tmp_path / "cityscapes"


@pytest.fixture
def tiny_config() -> Config:
    return Config(
        name="tiny",
        model=ModelConfig(backbone="mobilenetv3_small", pretrained=False),
        data=DataConfig(crop_size=[64, 128], batch_size=2, val_batch_size=2, workers=0),
        phases=[Phase(epochs=1, lr=1e-3, labels="coarse"), Phase(epochs=2, lr=1e-3)],
    )


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)
