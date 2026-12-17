"""Plot measured accuracy loss and prediction instability for matched examples."""

import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODELS = {"q3": "Qwen 3B", "q7": "Qwen 7B", "mini": "Phi Mini", "medium": "Phi Medium"}
COLORS = ["#4078ac", "#0b3457", "#e78a3b", "#963a21"]
FAMILIES = {
    "zero": "Zero-width space",
    "space": "Nonbreaking space",
    "bidi": "Directional isolates",
    "lookalike": "Confusables",
}


def plot(folder):
    folder = Path(folder)
    data = pd.read_csv(folder / "metrics.csv")
    raw = data[(data.policy == "raw") & (data.k == 1)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex="col", sharey=True)
    for row, ds in enumerate(["sst2", "ag"]):
        for col, measure in enumerate(["drop", "flip"]):
            ax = axes[row, col]
            ax.axvline(0, color="#96a5b1", lw=1)
            for i, model in enumerate(MODELS):
                d = (
                    raw[(raw.dataset == ds) & (raw.model == model)]
                    .set_index("family")
                    .loc[list(FAMILIES)]
                )
                x = d[measure].values * 100
                y = [3 - j + (0.5 - i / 3) * 0.51 for j in range(4)]
                if col == 0:
                    ax.hlines(y, d.low * 100, d.high * 100, color=COLORS[i], lw=1.6)
                ax.scatter(x, y, color=COLORS[i], s=24, zorder=3)
            ax.set_yticks(range(4), list(FAMILIES.values())[::-1])
            ax.set_ylim(-0.5, 3.55)
            ax.grid(axis="x", alpha=0.22)
            ax.tick_params(length=0, pad=6)
            ax.spines[:].set_visible(False)
            if col == 0:
                ax.set_ylabel(["SST-2", "AG News"][row], fontweight="bold", labelpad=16)
            if row == 0:
                ax.set_title(
                    ["Accuracy loss (percentage points)", "Predictions changed (%)"][
                        col
                    ],
                    loc="left",
                    pad=12,
                    fontweight="bold",
                )
    fig.subplots_adjust(
        left=0.215, right=0.965, top=0.81, bottom=0.115, wspace=0.12, hspace=0.22
    )
    fig.text(
        0.035,
        0.941,
        "How often does one Unicode edit change the answer?",
        fontsize=18,
        fontweight="bold",
        color="#0b3457",
    )
    fig.legend(
        [Line2D([], [], color=c, marker="o", lw=0) for c in COLORS],
        MODELS.values(),
        loc="upper left",
        bbox_to_anchor=(0.025, 0.925),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.035,
        0.03,
        "Raw inputs, no defense. Bars show paired 95% bootstrap intervals for accuracy loss. Negative values indicate gains.",
        fontsize=10,
        color="#475765",
    )
    fig.savefig(folder / "one_edit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(sys.argv[1])
