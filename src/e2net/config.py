"""Typed experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Model settings. See :class:`e2net.models.E2Net`."""

    backbone: str = "efficientnet_b0"
    initial_block: str = "enet"
    activation: str = "relu"
    dropout: float = 0.25
    pretrained: bool = True


@dataclass
class DataConfig:
    """Data loading settings."""

    crop_size: list[int] = field(default_factory=lambda: [512, 1024])
    batch_size: int = 8
    val_batch_size: int = 2
    workers: int = 4


@dataclass
class Phase:
    """One training phase, such as coarse pre-training or fine training."""

    epochs: int
    lr: float
    labels: str = "fine"
    optimizer: str = "adam"
    weight_decay: float = 1e-4
    schedule: str = "constant"
    restart_every: int = 5

    def __post_init__(self) -> None:
        for name, allowed in (
            ("labels", ("fine", "coarse")),
            ("optimizer", ("adam", "sgd")),
            ("schedule", ("constant", "poly")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.epochs < 1 or self.lr <= 0 or self.restart_every < 1:
            raise ValueError("epochs, lr and restart_every must be positive")


@dataclass
class Config:
    """A complete experiment."""

    name: str
    phases: list[Phase]
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    seed: int = 125
    val_interval: int = 2

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as plain data."""
        return asdict(self)


def _build(cls: type, values: dict[str, Any], where: str) -> Any:
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown setting(s) in {where}: {', '.join(sorted(unknown))}")
    return cls(**values)


def parse_config(raw: dict[str, Any]) -> Config:
    """Build a config from plain data, rejecting unknown keys."""
    raw = dict(raw)
    raw["phases"] = [_build(Phase, phase, "phases") for phase in raw.get("phases", [])]
    if not raw["phases"]:
        raise ValueError("At least one training phase is required")
    raw["model"] = _build(ModelConfig, raw.get("model", {}), "model")
    raw["data"] = _build(DataConfig, raw.get("data", {}), "data")
    return _build(Config, raw, "config")


def load_config(path: str | Path) -> Config:
    """Read a YAML config file."""
    with Path(path).open(encoding="utf-8") as file:
        return parse_config(yaml.safe_load(file))
