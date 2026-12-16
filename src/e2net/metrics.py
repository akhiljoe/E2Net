"""Segmentation metrics computed from a confusion matrix over the whole dataset."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .data import IGNORE_INDEX


class ConfusionMatrix:
    """Accumulates a confusion matrix with rows as ground truth and columns as predictions."""

    def __init__(self, num_classes: int, device: torch.device | str = "cpu") -> None:
        self.num_classes = num_classes
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    def update(self, prediction: Tensor, target: Tensor) -> None:
        """Add a batch of predicted and true class ids. Ignored pixels are skipped."""
        valid = target != IGNORE_INDEX
        index = target[valid].long() * self.num_classes + prediction[valid].long()
        self.matrix += torch.bincount(index, minlength=self.num_classes**2).view_as(self.matrix)

    def compute(self) -> dict[str, Any]:
        """Return mean and per-class scores.

        A class absent from both prediction and ground truth scores 0, as in the thesis code.
        """
        matrix = self.matrix.double().cpu()
        true_positive = matrix.diag()
        predicted, actual = matrix.sum(0), matrix.sum(1)

        def ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
            return numerator / denominator.clamp(min=1)

        iou = ratio(true_positive, predicted + actual - true_positive)
        return {
            "miou": iou.mean().item(),
            "pixel_accuracy": ratio(true_positive.sum(), matrix.sum()).item(),
            "mean_precision": ratio(true_positive, predicted).mean().item(),
            "mean_recall": ratio(true_positive, actual).mean().item(),
            # Dice equals the F1 score for each class.
            "mean_dice": ratio(2 * true_positive, predicted + actual).mean().item(),
            "iou": iou.tolist(),
        }
