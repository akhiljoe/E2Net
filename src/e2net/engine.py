"""Training and evaluation loops."""

from __future__ import annotations

import csv
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .config import Config, Phase
from .data import IGNORE_INDEX, NUM_CLASSES, CentreCrop, Cityscapes, TrainTransform
from .metrics import ConfusionMatrix
from .models import E2Net, load_imagenet_weights

log = logging.getLogger(__name__)
Loader = DataLoader[tuple[Tensor, Tensor]]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch, and request deterministic convolutions."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(name: str = "auto") -> torch.device:
    """Resolve ``"auto"`` to CUDA when available, otherwise CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def segmentation_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Cross-entropy summed over pixels and divided by batch size."""
    return F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX, reduction="sum") / logits.shape[0]


def phase_lr(phase: Phase, step: int) -> float:
    """Learning rate at ``step`` epochs into a phase.

    The polynomial schedule only changes at optimizer restarts, as in the thesis code.
    """
    restart = (step + 1) // phase.restart_every * phase.restart_every - 1
    if phase.schedule == "constant" or restart < 0:
        return phase.lr
    return phase.lr * (1 - restart / phase.epochs) ** 0.9


def build_model(config: Config, *, pretrained: bool) -> E2Net:
    """Create the model described by ``config``."""
    settings = config.model
    model = E2Net(
        settings.backbone,
        initial_block=settings.initial_block,
        activation=settings.activation,
        dropout=settings.dropout,
    )
    if pretrained and not load_imagenet_weights(model, settings.backbone):
        raise ValueError(f"No ImageNet weights are available for {settings.backbone}")
    return model


def build_optimizer(model: nn.Module, phase: Phase, lr: float) -> torch.optim.Optimizer:
    """Create the optimizer for a training phase."""
    if phase.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=phase.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=phase.weight_decay)


@torch.no_grad()
def evaluate(model: nn.Module, loader: Loader, device: torch.device) -> dict[str, Any]:
    """Return the mean batch loss and segmentation metrics."""
    model.eval()
    confusion = ConfusionMatrix(NUM_CLASSES, device)
    total = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        total += segmentation_loss(logits, targets).item()
        confusion.update(logits.argmax(1), targets)
    return {"loss": total / len(loader), **confusion.compute()}


class Trainer:
    """Runs the training phases of a config and writes checkpoints and a CSV history."""

    def __init__(
        self, config: Config, data_root: str | Path, output: str | Path, device: str = "auto"
    ) -> None:
        self.config, self.data_root, self.output = config, Path(data_root), Path(output)
        self.device = select_device(device)
        self.output.mkdir(parents=True, exist_ok=True)
        seed_everything(config.seed)
        self.model = build_model(config, pretrained=config.model.pretrained).to(self.device)
        self.next_epoch, self.best_miou = 0, -1.0
        self.optimizer = build_optimizer(self.model, config.phases[0], config.phases[0].lr)
        self._resume_state: dict[str, Any] | None = None

    def _loader(self, split: str, labels: str) -> Loader:
        training, settings = split == "train", self.config.data
        transform = TrainTransform(settings.crop_size) if training else CentreCrop(settings.crop_size)
        return DataLoader(
            Cityscapes(self.data_root, split, labels, transform),
            batch_size=settings.batch_size if training else settings.val_batch_size,
            shuffle=training,
            num_workers=settings.workers,
            pin_memory=self.device.type == "cuda",
        )

    def resume(self, path: str | Path) -> None:
        """Continue from a checkpoint written by this class."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != self.config.to_dict():
            raise ValueError(f"{path} was created with a different configuration")
        self.model.load_state_dict(state["model"])
        self._resume_state = state["optimizer"]
        self.next_epoch, self.best_miou = state["epoch"] + 1, state["best_miou"]
        log.info("Resuming at epoch %d", self.next_epoch)

    def save(self, name: str, epoch: int) -> None:
        """Write a checkpoint."""
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "best_miou": self.best_miou,
            "config": self.config.to_dict(),
        }
        torch.save(state, self.output / name)

    def train_epoch(self, loader: Loader) -> float:
        """Train for one epoch and return the mean batch loss."""
        self.model.train()
        total = 0.0
        for images, targets in loader:
            images, targets = images.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            loss = segmentation_loss(self.model(images), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss is not finite")
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total / len(loader)

    def fit(self) -> float:
        """Run all remaining epochs and return the best validation mIoU on fine labels."""
        start = 0
        for phase in self.config.phases:
            if self.next_epoch < start + phase.epochs:
                self._fit_phase(phase, start)
            start += phase.epochs
        return self.best_miou

    def _prepare_optimizer(self, phase: Phase, step: int) -> None:
        """Rebuild the optimizer when a phase starts and at every restart, clearing its state."""
        restart = step == 0 or (step + 1) % phase.restart_every == 0
        if restart or self._resume_state is not None:
            self.optimizer = build_optimizer(self.model, phase, phase_lr(phase, step))
            if not restart and self._resume_state is not None:
                self.optimizer.load_state_dict(self._resume_state)
            self._resume_state = None

    def _fit_phase(self, phase: Phase, start: int) -> None:
        train_loader, val_loader = self._loader("train", phase.labels), self._loader("val", phase.labels)
        interval = self.config.val_interval
        for epoch in range(max(start, self.next_epoch), start + phase.epochs):
            step = epoch - start
            self._prepare_optimizer(phase, step)
            began = time.perf_counter()
            row: dict[str, Any] = {
                "epoch": epoch,
                "labels": phase.labels,
                "lr": self.optimizer.param_groups[0]["lr"],
                "train_loss": self.train_epoch(train_loader),
                "val_loss": "",
                "val_miou": "",
            }
            if step == 0 or (epoch + 1) % interval == 0 or step == phase.epochs - 1:
                scores = evaluate(self.model, val_loader, self.device)
                row |= {"val_loss": scores["loss"], "val_miou": scores["miou"]}
                # Scores on coarse labels are not comparable, so they never select the best model.
                if phase.labels == "fine" and scores["miou"] > self.best_miou:
                    self.best_miou = scores["miou"]
                    self.save("best.pth", epoch)
            self.save("last.pth", epoch)
            self._write_history(row)
            self.next_epoch = epoch + 1
            log.info("%s in %.0fs", row, time.perf_counter() - began)

    def _write_history(self, row: dict[str, Any]) -> None:
        path = self.output / "history.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
