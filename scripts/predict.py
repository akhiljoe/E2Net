"""Segment images and save label masks, coloured masks and overlays."""

import argparse
from pathlib import Path

from PIL import Image

from e2net.config import load_config
from e2net.data import colourise
from e2net.engine import build_model, select_device
from e2net.inference import overlay, predict
from e2net.models import read_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), help="Network input size")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device, output = select_device(args.device), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model = build_model(load_config(args.config), pretrained=False)
    model.load_state_dict(read_weights(args.weights))
    model.to(device)
    for path in map(Path, args.images):
        image = Image.open(path).convert("RGB")
        mask = predict(model, image, device, tuple(args.size) if args.size else None)
        Image.fromarray(mask).save(output / f"{path.stem}_mask.png")
        Image.fromarray(colourise(mask)).save(output / f"{path.stem}_colour.png")
        overlay(image, mask).save(output / f"{path.stem}_overlay.png")
        print(f"Saved predictions for {path.name}")


if __name__ == "__main__":
    main()
