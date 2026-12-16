"""Training, resuming, inference and the command-line scripts, end to end."""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml
from conftest import ROOT
from PIL import Image

from e2net.config import Phase, parse_config
from e2net.engine import Trainer, phase_lr, segmentation_loss, select_device
from e2net.inference import overlay, predict
from e2net.models import E2Net, read_weights


def history(path):
    with (path / "history.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_model_learns_a_simple_scene(dataset_root, tiny_config):
    tiny_config.model.dropout = 0.0
    tiny_config.phases = [Phase(epochs=15, lr=1e-3)]
    trainer = Trainer(tiny_config, dataset_root, dataset_root.parent / "run", "cpu")
    trainer.fit()
    losses = [float(row["train_loss"]) for row in history(trainer.output)]
    assert losses[-1] < losses[0] / 2


def test_phases_history_and_checkpoints(dataset_root, tiny_config, tmp_path):
    trainer = Trainer(tiny_config, dataset_root, tmp_path / "run", "cpu")
    best = trainer.fit()
    rows = history(tmp_path / "run")
    assert [row["labels"] for row in rows] == ["coarse", "fine", "fine"]
    assert best == max(float(row["val_miou"]) for row in rows if row["labels"] == "fine" and row["val_miou"])
    weights = read_weights(tmp_path / "run" / "last.pth")
    assert all(torch.equal(value, weights[key]) for key, value in trainer.model.state_dict().items())


def test_same_seed_gives_same_result(dataset_root, tiny_config, tmp_path):
    runs = [Trainer(tiny_config, dataset_root, tmp_path / name, "cpu") for name in ("a",)]
    runs[0].fit()
    runs.append(Trainer(tiny_config, dataset_root, tmp_path / "b", "cpu"))
    runs[1].fit()
    first, second = (history(run.output) for run in runs)
    assert first == second


def test_resume_continues_and_rejects_other_configs(dataset_root, tiny_config, tmp_path):
    trainer = Trainer(tiny_config, dataset_root, tmp_path / "run", "cpu")
    trainer.fit()
    tiny_config.phases[-1].epochs = 2
    resumed = Trainer(tiny_config, dataset_root, tmp_path / "resumed", "cpu")
    state = torch.load(tmp_path / "run" / "last.pth", weights_only=True)
    state["epoch"] = 1
    torch.save(state, tmp_path / "middle.pth")
    resumed.resume(tmp_path / "middle.pth")
    resumed.fit()
    assert [row["epoch"] for row in history(tmp_path / "resumed")] == ["2"]
    tiny_config.seed = 1
    with pytest.raises(ValueError, match="different configuration"):
        Trainer(tiny_config, dataset_root, tmp_path / "other", "cpu").resume(tmp_path / "middle.pth")


def test_learning_rate_schedules():
    constant, poly = Phase(epochs=50, lr=0.1), Phase(epochs=50, lr=0.1, schedule="poly")
    assert {phase_lr(constant, step) for step in range(50)} == {0.1}
    assert [phase_lr(poly, step) for step in range(4)] == [0.1] * 4
    assert phase_lr(poly, 4) == phase_lr(poly, 8) == pytest.approx(0.1 * (1 - 4 / 50) ** 0.9)
    assert phase_lr(poly, 9) == pytest.approx(0.1 * (1 - 9 / 50) ** 0.9)


def test_config_errors():
    with pytest.raises(ValueError, match="Unknown setting"):
        parse_config({"name": "x", "phases": [{"epochs": 1, "lr": 1, "typo": 2}]})
    with pytest.raises(ValueError, match="phase is required"):
        parse_config({"name": "x"})
    with pytest.raises(ValueError, match="optimizer"):
        Phase(epochs=1, lr=1, optimizer="lion")


@pytest.mark.parametrize("size", [None, (64, 128)])
def test_prediction_has_original_size(size):
    image = Image.new("RGB", (150, 90), (10, 20, 30))
    mask = predict(E2Net("mobilenetv3_small"), image, torch.device("cpu"), size)
    assert mask.shape == (90, 150) and mask.dtype == np.uint8 and mask.max() < 19
    assert overlay(image, mask).size == image.size


def test_scripts_run_end_to_end(dataset_root, tiny_config, tmp_path):
    config, run = tmp_path / "tiny.yaml", tmp_path / "run"
    config.write_text(yaml.safe_dump(tiny_config.to_dict()), encoding="utf-8")

    def call(script, *args):
        command = [sys.executable, str(ROOT / "scripts" / script), *map(str, args), "--device", "cpu"]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout

    assert "Best validation mIoU" in call(
        "train.py", "--config", config, "--data", dataset_root, "--output", run
    )
    common = ("--config", config, "--weights", run / "best.pth")
    for view in ("centre", "full"):
        scores = tmp_path / f"{view}.json"
        options = ("--view", view, "--workers", 0, "--json", scores)
        call("evaluate.py", *common, "--data", dataset_root, *options)
        assert 0 <= json.loads(scores.read_text())["miou"] <= 1
    image = next((dataset_root / "leftImg8bit" / "val").rglob("*.png"))
    call("predict.py", image, *common, "--output", tmp_path / "out")
    assert len(list((tmp_path / "out").glob("*.png"))) == 3
    assert "FPS" in call(
        "benchmark.py", "--backbones", "mobilenetv3_small", "--size", 64, 128, "--runs", 2, "--warmup", 1
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_gpu_training_step():
    device = select_device("auto")
    assert device.type == "cuda"
    model = E2Net("efficientnet_b0").to(device)
    optimizer = torch.optim.Adam(model.parameters(), 1e-4)
    before = model.conv1.pointwise.weight.detach().clone()
    target = torch.randint(0, 19, (2, 64, 128), device=device)
    segmentation_loss(model(torch.randn(2, 3, 64, 128, device=device)), target).backward()
    optimizer.step()
    assert not torch.equal(before, model.conv1.pointwise.weight)
