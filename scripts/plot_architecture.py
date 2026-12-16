"""Draw the E2Net architecture diagram. Sizes are for EfficientNet-b0 and a 512x1024 image."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "architecture.png"
INK, MUTED, LINE = "#191919", "#555555", "#444444"
GREY, BLUE, ORANGE, GREEN, VIOLET = "#f1f1f1", "#cce3fd", "#fde0cf", "#c9f0e7", "#e2dcfb"


def box(
    ax: Axes, x: float, y: float, w: float, h: float, text: str, size: str = "", colour: str = GREY
) -> None:
    """Draw a box with its top-left corner at (x, y), a label and an optional tensor size."""
    style = "round,pad=0,rounding_size=10"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=colour, edgecolor=LINE, lw=1.2))
    lines = text.count("\n") + 1
    centre = y + h / 2
    offset = 15 if size else 0
    ax.text(x + w / 2, centre - offset, text, ha="center", va="center", fontsize=13, color=INK)
    if size:
        below = centre + 4 + 14 * lines
        ax.text(x + w / 2, below, size, ha="center", va="center", fontsize=11.5, color=MUTED)


def panel(ax: Axes, x: float, y: float, w: float, h: float, title: str, colour: str) -> None:
    """Draw a titled background panel."""
    style = "round,pad=0,rounding_size=16"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=colour, edgecolor="none", alpha=0.45))
    ax.text(x + 20, y + 30, title, ha="left", va="center", fontsize=15, fontweight="bold", color=INK)


def arrow(ax: Axes, *points: tuple[float, float]) -> None:
    """Draw a line through the points with an arrowhead at the end."""
    xs, ys = zip(*points, strict=True)
    ax.plot(xs[:-1], ys[:-1], color=LINE, lw=1.6, solid_joinstyle="round")
    style = {"arrowstyle": "-|>", "color": LINE, "lw": 1.6, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 16}
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=style)


def main() -> None:
    figure = plt.figure(figsize=(12, 20.6))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1200)
    ax.set_ylim(2060, 0)
    ax.axis("off")

    box(ax, 430, 25, 340, 80, "Input image", "3 × 512 × 1024")
    ax.plot([500, 500, 210, 210], [105, 135, 135, 215], color=LINE, lw=1.6)
    arrow(ax, (700, 105), (700, 135), (800, 135), (800, 240))

    # Initial block
    panel(ax, 25, 165, 370, 620, "Initial block", ORANGE)
    ax.plot([120, 300], [215, 215], color=LINE, lw=1.6)
    arrow(ax, (120, 215), (120, 240))
    arrow(ax, (300, 215), (300, 240))
    box(ax, 40, 240, 160, 105, "3×3 conv\nstride 2", "13 × 256 × 512", ORANGE)
    box(ax, 220, 240, 160, 105, "3×3 max pool\nstride 2", "3 × 256 × 512", ORANGE)
    arrow(ax, (120, 345), (120, 385))
    arrow(ax, (300, 345), (300, 385))
    box(ax, 60, 385, 300, 80, "Concatenate", "16 × 256 × 512")
    arrow(ax, (210, 465), (210, 500))
    box(ax, 60, 500, 300, 60, "Batch norm, ReLU", colour=ORANGE)
    arrow(ax, (210, 560), (210, 595))
    box(ax, 60, 595, 300, 80, "3×3 conv, stride 2", "24 × 128 × 256", ORANGE)
    ax.text(
        210, 728, "Low-level detail\nat 1/4 resolution", ha="center", va="center", fontsize=13, color=MUTED
    )

    # Backbone
    panel(ax, 425, 165, 750, 620, "Backbone (EfficientNet-b0)", BLUE)
    stages = (
        ("3×3 conv, stride 2", "32 × 256 × 512"),
        ("MBConv1, 3×3   ×1", "16 × 256 × 512"),
        ("MBConv6, 3×3   ×2", "24 × 128 × 256"),
        ("MBConv6, 5×5   ×2", "40 × 64 × 128"),
        ("MBConv6, 3×3   ×3", "80 × 32 × 64"),
        ("MBConv6, 5×5   ×3", "112 × 32 × 64"),
        ("MBConv6, 5×5   ×4", "192 × 16 × 32"),
        ("MBConv6, 3×3   ×1", "320 × 16 × 32"),
        ("1×1 conv", "1280 × 16 × 32"),
    )
    for index, (name, size) in enumerate(stages):
        y = 240 + index * 59
        box(ax, 620, y, 360, 42, name, colour=BLUE)
        ax.text(1000, y + 21, size, ha="left", va="center", fontsize=12, color=MUTED)
        if index:
            arrow(ax, (800, y - 17), (800, y))
    ax.text(
        522,
        475,
        "Also available:\nEfficientNet-b1\nLite0, Lite1\nMobileNetV3\nSmall",
        ha="center",
        va="center",
        fontsize=12,
        color=MUTED,
    )

    # ASPP
    panel(ax, 25, 845, 1150, 505, "Atrous spatial pyramid pooling (ASPP)", GREEN)
    ax.plot([800, 800], [754, 905], color=LINE, lw=1.6)
    ax.plot([127, 1072], [905, 905], color=LINE, lw=1.6)
    branches = (
        ("Features\nunchanged", "1280 × 16 × 32", GREY),
        ("Separable\n1×1, rate 1", "96 × 16 × 32", GREEN),
        ("Separable\n3×3, rate 3", "96 × 16 × 32", GREEN),
        ("Separable\n3×3, rate 6", "96 × 16 × 32", GREEN),
        ("Separable\n3×3, rate 9", "96 × 16 × 32", GREEN),
        ("Global pool\n1×1 conv", "96 × 16 × 32", GREEN),
    )
    for index, (name, size, colour) in enumerate(branches):
        x = 40 + index * 189
        arrow(ax, (x + 87, 905), (x + 87, 935))
        box(ax, x, 935, 174, 105, name, size, colour)
        arrow(ax, (x + 87, 1040), (x + 87, 1085))
    box(ax, 40, 1085, 1119, 80, "Concatenate, dropout 0.25", "1760 × 16 × 32")
    arrow(ax, (600, 1165), (600, 1200))
    box(ax, 350, 1200, 500, 100, "Separable 1×1 conv\nBatch norm, ReLU", "96 × 16 × 32", GREEN)

    # Decoder
    panel(ax, 25, 1390, 1150, 530, "Decoder", VIOLET)
    arrow(ax, (800, 1300), (800, 1450))
    box(ax, 630, 1450, 340, 80, "Upsample ×8", "96 × 128 × 256", VIOLET)
    ax.plot([60, 10], [635, 635], color=LINE, lw=1.6)
    arrow(ax, (10, 635), (10, 1490), (230, 1490))
    box(ax, 230, 1450, 340, 80, "Low-level features, dropout", "24 × 128 × 256", ORANGE)
    arrow(ax, (400, 1530), (400, 1565))
    arrow(ax, (800, 1530), (800, 1565))
    box(ax, 230, 1565, 740, 80, "Concatenate, dropout 0.25", "120 × 128 × 256")
    arrow(ax, (600, 1645), (600, 1680))
    box(ax, 230, 1680, 740, 80, "2 × (separable 3×3 conv, batch norm, ReLU)", "96 × 128 × 256", VIOLET)
    arrow(ax, (600, 1760), (600, 1795))
    box(ax, 230, 1795, 740, 80, "1×1 conv classifier", "19 × 128 × 256", VIOLET)
    arrow(ax, (600, 1875), (600, 1955))
    box(ax, 380, 1955, 440, 80, "Upsample ×4: class scores", "19 × 512 × 1024")

    figure.savefig(OUTPUT, dpi=110, facecolor="white")


if __name__ == "__main__":
    main()
