"""Draw the validation curves in results/validation_miou.csv."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
STAGES = {
    "stage1_baseline": "1. Baseline",
    "stage2_elu": "2. ELU",
    "stage3_initial_block": "3. Initial block",
    "stage4_coarse": "4. Coarse pre-training",
    "stage5_tuned": "5. Tuned",
}
BACKBONES = {
    "efficientnet_b0": ("EfficientNet-b0", "#257de0"),
    "efficientnet_b1": ("EfficientNet-b1", "#f47230"),
    "efficientnet_lite0": ("EfficientNet-Lite0", "#00b894"),
    "efficientnet_lite1": ("EfficientNet-Lite1", "#f2a600"),
    "mobilenetv3_small": ("MobileNetV3-Small", "#ee7fac"),
}


def main() -> None:
    curves = defaultdict(list)
    with (RESULTS / "validation_miou.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            curves[row["stage"], row["backbone"]].append((int(row["epoch"]), float(row["val_miou"]) * 100))

    plt.rcParams.update({"font.size": 10, "text.color": "#191919", "axes.edgecolor": "#cccccc"})
    figure, axes = plt.subplots(1, 5, figsize=(15, 3.9), sharey=True, layout="constrained")
    for axis, (stage, title) in zip(axes, STAGES.items(), strict=True):
        for backbone, (label, colour) in BACKBONES.items():
            epochs, scores = zip(*curves[stage, backbone], strict=True)
            axis.plot(epochs, scores, color=colour, linewidth=2, label=label)
        axis.set_title(title, fontsize=11, loc="left")
        axis.set_xlabel("Epoch")
        axis.set_ylim(0, 75)
        axis.set_xlim(left=0)
        axis.grid(axis="y", color="#eeeeee")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors="#666666", length=0)
    axes[0].set_ylabel("Validation mIoU (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    (RESULTS / "figures").mkdir(exist_ok=True)
    figure.savefig(RESULTS / "figures" / "validation_miou.png", dpi=130)


if __name__ == "__main__":
    main()
