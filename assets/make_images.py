"""Draw the README images: the cover (one real night) and the method diagram.

    python assets/make_images.py data/raw
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parents[1]))
from sleep_staging.data import RATE, STAGES, load_night
from sleep_staging.plot import draw_hypnogram

HERE = Path(__file__).parent
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"


def flow(path, steps, note):
    """Draw the method as a row of boxes. `steps` is a list of (title, detail)."""
    fig, ax = plt.subplots(figsize=(12, 2.9))
    n = len(steps)
    for i, (title, detail) in enumerate(steps):
        x = i * 1.0
        ax.add_patch(FancyBboxPatch((x, 0), 0.8, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="#f3f7fd", ec=BLUE, lw=1.4))
        ax.text(x + 0.4, 0.8, title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x + 0.4, 0.38, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.45)
        if i < n - 1:
            ax.annotate("", (x + 0.985, 0.5), (x + 0.815, 0.5), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.4})
    ax.text(0, -0.2, note, fontsize=10, color=MUTED, va="top")
    ax.set_xlim(-0.03, n - 0.17)
    ax.set_ylim(-0.38, 1.05)
    ax.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cover(folder):
    """Ten seconds of EEG from each stage, above the expert's labels for the whole night."""
    psg = next(Path(folder).rglob("SC4001E0-PSG.edf"))
    hypnogram = next(Path(folder).rglob("SC4001EC-Hypnogram.edf"))
    x, y = load_night(psg, hypnogram)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), height_ratios=[1.6, 1], layout="constrained")
    seconds = np.arange(10 * RATE) / RATE
    rows = [0, 4, 1, 2, 3]
    for i, stage in enumerate(rows):
        of_stage = np.flatnonzero(y == stage)
        piece = x[of_stage[len(of_stage) // 2], 0, : len(seconds)]  # the middle example, not a hand-picked one
        axes[0].plot(seconds, piece / 7 - i, color=BLUE, lw=1)
        axes[0].text(-0.15, -i, STAGES[stage], ha="right", va="center", fontsize=11, color=INK)
    axes[0].set_xlim(0, 10)
    axes[0].set_yticks([])
    axes[0].spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_xlabel("Seconds")
    axes[0].set_title("The brain signal in each sleep stage (same scale)", loc="left", fontsize=12)
    draw_hypnogram(axes[1], y, INK, "The same person's night, labelled by an expert")
    axes[1].set_xlabel("Hours")
    fig.savefig(HERE / "cover.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cover(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    flow(
        HERE / "method.png",
        [
            ("Night of EEG", "2 channels,\n100 samples\nper second"),
            ("Cut", "30-second pieces,\neach with an\nexpert label"),
            ("Split", "by person, and\nat random for\ncomparison"),
            ("Two models", "band power with\nlogistic regression,\nand a small CNN"),
            ("Score", "macro F1, kappa,\nand the full night"),
        ],
        "In the split by person, everyone in the test set is new to the model.",
    )
