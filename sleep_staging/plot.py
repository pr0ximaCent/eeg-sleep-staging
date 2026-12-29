"""Turn the saved predictions into the README figures and table.

    python -m sleep_staging.plot
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .data import STAGES

NAMES = {"bandpower": "Band power", "cnn": "Small CNN"}
SPLITS = {"person": "New people", "random": "Same people in training"}
COLORS = {"person": "#257de0", "random": "#f47230"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
ORDER = [3, 2, 1, 4, 0]  # deep sleep at the bottom, wake at the top


def draw_hypnogram(ax, stages, color, title):
    height = np.argsort(ORDER)[stages]
    hours = np.arange(len(stages)) / 120
    ax.step(hours, height, where="post", color=color, linewidth=1.2)
    ax.set_yticks(range(5), [STAGES[i] for i in ORDER])
    ax.set_ylim(-0.4, 4.4)
    ax.set_xlim(0, hours[-1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_title(title, loc="left", fontsize=11)


def make_all(results="results"):
    results = Path(results)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    saved = np.load(results / "predictions.npz")
    truth, person = saved["truth"], saved["person"]
    table = json.loads((results / "summary.json").read_text())["scores"]
    honest = [r for r in table if r["split"] == "person"]

    if honest:
        best = max(honest, key=lambda r: r["macro_f1"])["model"]
        guess = saved[f"{best}_person"]

        # Show the typical person, not the best one: the median agreement.
        people = np.unique(person)
        kappas = np.array([cohen_kappa_score(truth[person == p], guess[person == p]) for p in people])
        pick = people[np.argsort(kappas)[len(kappas) // 2]]
        mine = person == pick
        fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, layout="constrained")
        draw_hypnogram(axes[0], truth[mine], "#666666", f"Expert, person {pick}")
        draw_hypnogram(axes[1], guess[mine], COLORS["person"], f"{NAMES[best]}, never trained on this person")
        axes[1].set_xlabel("Hours")
        fig.savefig(figures / "hypnogram.png", dpi=160)
        plt.close(fig)

        matrix = confusion_matrix(truth, guess, labels=range(5), normalize="true") * 100
        fig, ax = plt.subplots(figsize=(5, 4.6), layout="constrained")
        ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=100)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", color="white" if matrix[i, j] > 50 else "#191919")
        ax.set_xticks(range(5), STAGES)
        ax.set_yticks(range(5), STAGES)
        ax.set_xlabel("Model says")
        ax.set_ylabel("Expert says")
        ax.set_title(f"{NAMES[best]} on new people (% of each expert stage)", loc="left", fontsize=10)
        ax.spines[:].set_visible(False)
        fig.savefig(figures / "confusion.png", dpi=160)
        plt.close(fig)

    models = [m for m in NAMES if any(r["model"] == m for r in table)]
    splits = [s for s in SPLITS if any(r["split"] == s for r in table)]
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for k, split in enumerate(splits):
        for i, model in enumerate(models):
            value = next(r["macro_f1"] for r in table if r["model"] == model and r["split"] == split) * 100
            x = i + (k - (len(splits) - 1) / 2) * 0.36
            ax.bar(x, value, 0.33, color=COLORS[split], label=SPLITS[split] if i == 0 else None)
            ax.text(x, value + 1, f"{value:.0f}", ha="center", color="#191919")
    ax.set_xticks(range(len(models)), [NAMES[m] for m in models])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Macro F1 (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    fig.savefig(figures / "leak.png", dpi=160)
    plt.close(fig)

    lines = ["| Model | Tested on | Accuracy | Macro F1 | Kappa |", "|---|---|---|---|---|"]
    for r in table:
        lines.append(
            f"| {NAMES[r['model']]} | {SPLITS[r['split']]} | {r['accuracy']:.1%} | {r['macro_f1']:.1%} | {r['kappa']:.2f} |"
        )
    (results / "table.md").write_text("\n".join(lines) + "\n")
    return figures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    print(f"saved figures in {make_all(p.parse_args().results)}")
