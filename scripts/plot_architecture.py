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


def box(ax: Axes, x: float, y: float, w: float, h: float, text: str, colour: str = GREY) -> None:
    """Draw a labelled box centred vertically on y, with its left edge at x."""
    style = "round,pad=0,rounding_size=10"
    patch = FancyBboxPatch((x, y - h / 2), w, h, boxstyle=style, facecolor=colour, edgecolor=LINE, lw=1.3)
    ax.add_patch(patch)
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=13.5, color=INK, linespacing=1.4)


def panel(ax: Axes, x: float, y: float, w: float, h: float, title: str, colour: str) -> None:
    """Draw a titled background panel."""
    style = "round,pad=0,rounding_size=16"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=colour, edgecolor="none", alpha=0.45))
    ax.text(x + 20, y + 35, title, ha="left", va="center", fontsize=19, fontweight="bold", color=INK)


def arrow(ax: Axes, *points: tuple[float, float]) -> None:
    """Draw a line through the points with an arrowhead at the end."""
    xs, ys = zip(*points, strict=True)
    ax.plot(xs[:-1], ys[:-1], color=LINE, lw=1.8, solid_joinstyle="round")
    style = {"arrowstyle": "-|>", "color": LINE, "lw": 1.8, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 17}
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=style)


def main() -> None:
    figure = plt.figure(figsize=(28.6, 8.9))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 2860)
    ax.set_ylim(890, 0)
    ax.axis("off")

    box(ax, 20, 500, 140, 150, "Input\nimage\n3\n512×1024")
    ax.plot([160, 182], [500, 500], color=LINE, lw=1.8)
    arrow(ax, (182, 500), (182, 290), (225, 290))
    arrow(ax, (182, 500), (182, 710), (207, 710), (207, 650), (225, 650))
    arrow(ax, (207, 710), (207, 785), (225, 785))

    # Backbone: box heights shrink with the resolution
    panel(ax, 205, 25, 1165, 475, "Backbone (EfficientNet-b0)", BLUE)
    stages = (
        ("3×3 conv\nstride 2\n\n32\n256×512", 320),
        ("MBConv1\n3×3, ×1\n\n16\n256×512", 320),
        ("MBConv6\n3×3, ×2\n\n24\n128×256", 280),
        ("MBConv6\n5×5, ×2\n\n40\n64×128", 240),
        ("MBConv6\n3×3, ×3\n\n80\n32×64", 200),
        ("MBConv6\n5×5, ×3\n\n112\n32×64", 200),
        ("MBConv6\n5×5, ×4\n\n192\n16×32", 160),
        ("MBConv6\n3×3, ×1\n\n320\n16×32", 160),
        ("1×1 conv\n\n1280\n16×32", 160),
    )
    for index, (text, height) in enumerate(stages):
        x = 225 + index * 127
        box(ax, x, 290, 103, height, text, BLUE)
        if index:
            arrow(ax, (x - 24, 290), (x, 290))

    # Initial block
    panel(ax, 205, 530, 840, 335, "Initial block", ORANGE)
    box(ax, 225, 650, 190, 110, "3×3 conv\nstride 2\n13, 256×512", ORANGE)
    box(ax, 225, 785, 190, 110, "3×3 max pool\nstride 2\n3, 256×512", ORANGE)
    arrow(ax, (415, 650), (450, 650))
    arrow(ax, (415, 785), (450, 785))
    box(ax, 450, 717, 140, 245, "Concatenate\n16\n256×512")
    arrow(ax, (590, 717), (625, 717))
    box(ax, 625, 717, 150, 110, "Batch norm\nReLU", ORANGE)
    arrow(ax, (775, 717), (810, 717))
    box(ax, 810, 717, 190, 110, "3×3 conv, stride 2\n24\n128×256", ORANGE)

    # ASPP
    panel(ax, 1400, 25, 660, 665, "Atrous spatial pyramid pooling (ASPP)", GREEN)
    branches = (
        ("Features unchanged\n1280, 16×32", GREY),
        ("Separable 1×1, rate 1\n96, 16×32", GREEN),
        ("Separable 3×3, rate 3\n96, 16×32", GREEN),
        ("Separable 3×3, rate 6\n96, 16×32", GREEN),
        ("Separable 3×3, rate 9\n96, 16×32", GREEN),
        ("Global pool, 1×1 conv\n96, 16×32", GREEN),
    )
    ax.plot([1344, 1425], [290, 290], color=LINE, lw=1.8)
    ax.plot([1425, 1425], [125, 635], color=LINE, lw=1.8)
    for index, (text, colour) in enumerate(branches):
        y = 125 + index * 102
        arrow(ax, (1425, y), (1450, y))
        box(ax, 1450, y, 220, 78, text, colour)
        arrow(ax, (1670, y), (1700, y))
    box(ax, 1700, 380, 140, 590, "Concatenate\nDropout 0.25\n\n1760\n16×32")
    arrow(ax, (1840, 380), (1875, 380))
    box(ax, 1875, 380, 165, 180, "Separable 1×1\nBatch norm\nReLU\n96\n16×32", GREEN)

    # Decoder
    panel(ax, 2090, 25, 750, 665, "Decoder", VIOLET)
    arrow(ax, (2040, 380), (2110, 380))
    box(ax, 2110, 380, 110, 180, "Upsample\n×8\n\n96\n128×256", VIOLET)
    arrow(ax, (2220, 380), (2248, 380))
    box(ax, 2248, 380, 140, 400, "Concatenate\nDropout 0.25\n\n120\n128×256")
    arrow(ax, (2388, 380), (2416, 380))
    box(ax, 2416, 380, 150, 220, "2 × separable\n3×3 conv\nBatch norm\nReLU\n96\n128×256", VIOLET)
    arrow(ax, (2566, 380), (2594, 380))
    box(ax, 2594, 380, 100, 180, "1×1 conv\nclassifier\n\n19\n128×256", VIOLET)
    arrow(ax, (2694, 380), (2722, 380))
    box(ax, 2722, 380, 108, 180, "Upsample\n×4\n\n19\n512×1024")
    arrow(ax, (1000, 717), (2318, 717), (2318, 580))
    ax.text(
        1660, 748, "Low-level features with dropout 0.25: 24, 128×256",
        ha="center", va="center", fontsize=14, color=MUTED,
    )  # fmt: skip
    ax.text(
        1660, 825, "Each box shows the operation, the number of channels and the height×width of its output.",
        ha="center", va="center", fontsize=14, color=MUTED,
    )  # fmt: skip

    figure.savefig(OUTPUT, dpi=125, facecolor="white")


if __name__ == "__main__":
    main()
