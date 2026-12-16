"""Score a checkpoint on the Cityscapes validation set."""

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from e2net.config import load_config
from e2net.data import CLASS_NAMES, CentreCrop, Cityscapes
from e2net.engine import build_model, evaluate, select_device
from e2net.models import read_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True, help="Cityscapes directory")
    parser.add_argument(
        "--view",
        choices=("centre", "full"),
        default="centre",
        help="centre: 512x1024 centre crop, as in the thesis. full: whole image.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--json", help="Also write the scores to this file")
    args = parser.parse_args()

    config, device = load_config(args.config), select_device(args.device)
    model = build_model(config, pretrained=False)
    model.load_state_dict(read_weights(args.weights))
    centre = args.view == "centre"
    dataset = Cityscapes(args.data, "val", transform=CentreCrop(config.data.crop_size) if centre else None)
    loader = DataLoader(dataset, config.data.val_batch_size if centre else 1, num_workers=args.workers)
    scores = evaluate(model.to(device), loader, device)

    for name, iou in zip(CLASS_NAMES, scores["iou"], strict=True):
        print(f"{name:<15}{iou:.4f}")
    for key in ("miou", "pixel_accuracy", "mean_precision", "mean_recall", "mean_dice"):
        print(f"{key:<15}{scores[key]:.4f}")
    if args.json:
        Path(args.json).write_text(json.dumps({"view": args.view, **scores}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
