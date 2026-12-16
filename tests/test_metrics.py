"""Metric correctness and edge cases."""

import pytest
import torch

from e2net.metrics import ConfusionMatrix


def score(prediction, target, num_classes=3):
    confusion = ConfusionMatrix(num_classes)
    confusion.update(torch.tensor(prediction), torch.tensor(target))
    return confusion.compute()


def test_hand_calculated_values():
    # Class 0: TP 2, FP 1, FN 0. Class 1: TP 1, FP 0, FN 1. Class 2: TP 1, FP 0, FN 0.
    result = score([0, 0, 0, 1, 2], [0, 0, 1, 1, 2])
    assert result["iou"] == pytest.approx([2 / 3, 1 / 2, 1])
    assert result["miou"] == pytest.approx((2 / 3 + 1 / 2 + 1) / 3)
    assert result["pixel_accuracy"] == pytest.approx(4 / 5)
    assert result["mean_precision"] == pytest.approx((2 / 3 + 1 + 1) / 3)
    assert result["mean_recall"] == pytest.approx((1 + 1 / 2 + 1) / 3)
    assert result["mean_dice"] == pytest.approx((4 / 5 + 2 / 3 + 1) / 3)


def test_perfect_and_completely_wrong_predictions():
    assert score([0, 1, 2], [0, 1, 2])["miou"] == 1
    assert score([1, 2, 0], [0, 1, 2])["miou"] == 0


def test_ignored_pixels_do_not_count():
    assert score([0, 1, 2, 1], [0, 1, 2, 255])["miou"] == 1


def test_fully_ignored_mask_gives_zero_without_error():
    result = score([0, 1], [255, 255])
    assert result["miou"] == 0 and result["pixel_accuracy"] == 0


def test_absent_class_scores_zero():
    assert score([0, 1], [0, 1])["iou"] == [1, 1, 0]


def test_batches_accumulate():
    torch.manual_seed(3)
    prediction, target = torch.randint(0, 5, (4, 8, 8)), torch.randint(0, 5, (4, 8, 8))
    whole, parts = ConfusionMatrix(5), ConfusionMatrix(5)
    whole.update(prediction, target)
    for p, t in zip(prediction, target, strict=True):
        parts.update(p, t)
    assert whole.compute() == parts.compute()
