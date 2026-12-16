"""Model shapes, parameter counts, gradients and original checkpoints."""

import pytest
import torch
from conftest import ROOT

from e2net.config import load_config
from e2net.engine import build_model, segmentation_loss
from e2net.models import BACKBONES, E2Net, read_weights

# Counts recorded during the original experiments: final design, stage 1, stage 2.
PARAMETERS = {
    "efficientnet_b0": (6170951, 6167112, 6166536),
    "efficientnet_b1": (8676587, 8672748, 8672172),
    "efficientnet_lite0": (4277750, 4273911, 4273335),
    "efficientnet_lite1": (5042422, 5038583, 5038007),
    "mobilenetv3_small": (2708939, 2705100, 2704524),
}
WEIGHTS = {
    "efficientnet_b0": "e2net_b0.pth",
    "efficientnet_b1": "e2net_b1.pth",
    "efficientnet_lite0": "e2net_lite0.pth",
    "efficientnet_lite1": "e2net_lite1.pth",
    "mobilenetv3_small": "e2net_mobilenetv3.pth",
}


def count(model):
    return sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("backbone", BACKBONES)
def test_parameter_counts_match_the_thesis(backbone):
    final, baseline, elu = PARAMETERS[backbone]
    assert count(E2Net(backbone)) == final
    assert count(E2Net(backbone, initial_block="strided")) == baseline
    assert count(E2Net(backbone, initial_block="strided", activation="elu")) == elu


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("size", [(64, 128), (70, 130)])
def test_output_matches_input_size(backbone, size):
    model = E2Net(backbone).eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, *size))
    assert output.shape == (1, 19, *size)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("backbone", BACKBONES)
def test_encoder_output_stride_is_32(backbone):
    encoder = E2Net(backbone).backbone.eval()
    with torch.no_grad():
        features = encoder(torch.randn(1, 3, 128, 256))
    assert features.shape == (1, encoder.out_channels, 4, 8)


@pytest.mark.parametrize("variant", [("enet", "relu"), ("strided", "relu"), ("strided", "elu")])
@pytest.mark.parametrize("backbone", BACKBONES)
def test_gradients_reach_every_used_parameter(backbone, variant):
    initial_block, activation = variant
    model = E2Net(backbone, initial_block=initial_block, activation=activation, dropout=0.0)
    target = torch.randint(0, 19, (2, 64, 128))
    segmentation_loss(model(torch.randn(2, 3, 64, 128)), target).backward()
    unused = ("backbone._fc", "backbone.fc", "backbone.classifier", "backbone.conv.")
    unused += ("bn1.",) if activation == "elu" else ()
    unused += ("_conv_stem_low",) if initial_block == "enet" else ()
    # Drop-connect can remove a whole residual branch for a batch, so only its absence of a graph is an error.
    missing = [n for n, p in model.named_parameters() if p.grad is None and not n.startswith(unused)]
    assert not missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_invalid_options_raise():
    with pytest.raises(ValueError, match="Unknown backbone"):
        E2Net("resnet50")
    with pytest.raises(ValueError, match="initial_block"):
        E2Net(initial_block="other")
    with pytest.raises(ValueError, match="activation"):
        E2Net(activation="other")


def test_loss_is_pixel_sum_over_batch_size():
    logits = torch.zeros(2, 19, 4, 4)
    target = torch.zeros(2, 4, 4, dtype=torch.long)
    target[0] = 255
    assert segmentation_loss(logits, target).item() == pytest.approx(16 * torch.tensor(19.0).log().item() / 2)


@pytest.mark.parametrize(
    "path", sorted((ROOT / "configs").rglob("*.yaml")), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_every_config_builds(path):
    config = load_config(path)
    assert config.name == f"{path.parent.name}_{path.stem}"
    build_model(config, pretrained=False)


@pytest.mark.parametrize("backbone", BACKBONES)
def test_original_checkpoint_loads_exactly(backbone):
    path = ROOT / "checkpoints" / WEIGHTS[backbone]
    if not path.exists():
        pytest.skip("original checkpoint not available")
    E2Net(backbone).load_state_dict(read_weights(path), strict=True)
