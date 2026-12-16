"""Dataset, label encoding and augmentation."""

import random

import numpy as np
import pytest
import torch
from PIL import Image

from e2net.data import (
    CLASSES,
    IGNORE_INDEX,
    MEAN,
    STD,
    CentreCrop,
    Cityscapes,
    TrainTransform,
    colourise,
    encode_labels,
    image_to_tensor,
)


def test_label_encoding_covers_every_id():
    encoded = encode_labels(np.arange(256, dtype=np.uint8))
    expected = {label: index for index, (_, label, _) in enumerate(CLASSES)}
    assert [encoded[i] for i in range(256)] == [expected.get(i, IGNORE_INDEX) for i in range(256)]
    assert len(CLASSES) == 19


def test_colourise_uses_class_colours_and_black_for_void():
    mask = np.array([[0, 10, IGNORE_INDEX]])
    assert colourise(mask).tolist() == [[[128, 64, 128], [70, 130, 180], [0, 0, 0]]]


def test_image_normalisation_and_channel_order():
    tensor = image_to_tensor(Image.new("RGB", (4, 2), (255, 0, 0)))
    assert tensor.shape == (3, 2, 4) and tensor.dtype == torch.float32
    expected = [(value - m) / s for value, m, s in zip((1, 0, 0), MEAN, STD, strict=True)]
    assert tensor[:, 0, 0].tolist() == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("labels", ["fine", "coarse"])
def test_dataset_pairs_and_types(dataset_root, labels):
    dataset = Cityscapes(dataset_root, "train", labels)
    image, target = dataset[0]
    assert len(dataset) == 4
    assert image.shape == (3, 128, 256) and target.shape == (128, 256)
    assert target.dtype == torch.int64
    assert set(target.unique().tolist()) == {0, 10, IGNORE_INDEX}
    for image_path, mask_path in dataset.pairs:
        assert mask_path.name.startswith(image_path.name.removesuffix("_leftImg8bit.png"))


def test_splits_do_not_overlap(dataset_root):
    names = [{p[0].name for p in Cityscapes(dataset_root, split).pairs} for split in ("train", "val")]
    assert not names[0] & names[1]


def test_missing_images_and_labels_raise(dataset_root):
    with pytest.raises(FileNotFoundError, match="No images"):
        Cityscapes(dataset_root, "test")
    next((dataset_root / "gtFine" / "val").rglob("*.png")).unlink()
    with pytest.raises(FileNotFoundError, match="1 label files are missing"):
        Cityscapes(dataset_root, "val")


def test_corrupt_image_error_names_the_file(dataset_root):
    path = next((dataset_root / "leftImg8bit" / "val").rglob("*.png"))
    path.write_bytes(b"not an image")
    with pytest.raises(OSError, match=path.stem):
        Cityscapes(dataset_root, "val")[0]


def test_size_mismatch_raises(dataset_root):
    path = next((dataset_root / "gtFine" / "val").rglob("*.png"))
    Image.new("L", (10, 10)).save(path)
    with pytest.raises(ValueError, match="mask is"):
        Cityscapes(dataset_root, "val")[0]


@pytest.mark.parametrize("seed", range(8))
def test_training_transform_keeps_image_and_mask_aligned(seed):
    random.seed(seed)
    # The mask holds class 1 exactly where the image is white.
    array = np.zeros((1024, 2048), np.uint8)
    array[300:700, 500:1500] = 1
    image = Image.fromarray(np.repeat(array[..., None] * 255, 3, axis=2))
    image, mask = TrainTransform()(image, Image.fromarray(array))
    pixels, target = np.asarray(image)[..., 0], np.asarray(mask)
    assert image.size == mask.size == (1024, 512)
    assert set(np.unique(target)) <= {0, 1, IGNORE_INDEX}
    valid = target != IGNORE_INDEX
    assert ((pixels > 127) == (target == 1))[valid].mean() > 0.99


def test_rotation_marks_new_corners_as_ignored():
    random.seed(1)
    transform = TrainTransform(crop_size=(64, 128), scale=(1.0, 1.0), degrees=5)
    _, mask = transform(Image.new("RGB", (128, 64)), Image.new("L", (128, 64), 3))
    assert IGNORE_INDEX in np.asarray(mask)


def test_centre_crop_location():
    array = np.zeros((1024, 2048), np.uint8)
    array[256:768, 512:1536] = 1
    _, mask = CentreCrop()(Image.new("RGB", (2048, 1024)), Image.fromarray(array))
    assert mask.size == (1024, 512) and np.asarray(mask).min() == 1
