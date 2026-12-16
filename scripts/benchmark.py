"""Measure parameters and inference speed for each backbone."""

import argparse
import statistics
import time

import torch

from e2net.engine import select_device
from e2net.models import BACKBONES, E2Net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", default=BACKBONES, choices=BACKBONES)
    parser.add_argument("--size", type=int, nargs=2, default=(512, 1024), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"{name}, PyTorch {torch.__version__}, batch 1, {args.size[0]}x{args.size[1]}, FP32")
    torch.backends.cudnn.benchmark = True
    for backbone in args.backbones:
        model = E2Net(backbone).to(device).eval()
        image = torch.randn(1, 3, *args.size, device=device)
        times = []
        with torch.inference_mode():
            for step in range(args.warmup + args.runs):
                start = time.perf_counter()
                model(image)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if step >= args.warmup:
                    times.append(time.perf_counter() - start)
        median = statistics.median(times)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{backbone:<20}{params:6.2f} M params  {median * 1000:6.1f} ms  {1 / median:6.1f} FPS")


if __name__ == "__main__":
    main()
