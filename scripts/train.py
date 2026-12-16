"""Train E2Net from a config file."""

import argparse
import logging

from e2net.config import load_config
from e2net.engine import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="Cityscapes directory")
    parser.add_argument("--output", required=True, help="Directory for checkpoints and history")
    parser.add_argument("--batch-size", type=int, help="Override the configured batch size")
    parser.add_argument("--resume", help="Path to last.pth from an earlier run")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    config = load_config(args.config)
    if args.batch_size:
        config.data.batch_size = args.batch_size
    trainer = Trainer(config, args.data, args.output, args.device)
    if args.resume:
        trainer.resume(args.resume)
    print(f"Best validation mIoU: {trainer.fit():.4f}")


if __name__ == "__main__":
    main()
