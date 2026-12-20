"""Build portfolio figures directly from the saved validation tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "Reports"
NAVY = "#15344a"
TEAL = "#007568"


def compare(task, title, metric, limits, digits):
    higher = metric == "ROC_AUC"
    rows = pd.read_csv(REPORTS / f"{task}_validation.csv").sort_values(
        metric, ascending=not higher
    )
    fig, ax = plt.subplots(figsize=(9, 1.7 + 0.54 * len(rows)))
    fig.subplots_adjust(left=0.29, right=0.85, bottom=0.16, top=0.75)
    fig.text(0.035, 0.88, title, size=17, weight="bold", color=NAVY)
    direction = "higher" if higher else "lower"
    fig.text(
        0.035,
        0.795,
        f"Validation {metric.replace('_', '-')}  /  {direction} is better",
        color=NAVY,
        size=11,
    )
    for i, (_, row) in enumerate(rows.iterrows()):
        color = TEAL if i == 0 else "#526d82"
        ax.scatter(row[metric], i, color=color, s=95, zorder=3)
        ax.text(
            1.04,
            i,
            f"{row[metric]:.{digits}f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            weight="bold" if i == 0 else "normal",
            size=12,
        )
    ax.set_yticks(range(len(rows)), rows.Model, color=NAVY)
    ax.get_yticklabels()[0].set_color(TEAL)
    ax.get_yticklabels()[0].set_weight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(*limits)
    ax.grid(color="#dce6ec", linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=11)
    fig.savefig(REPORTS / "images" / f"{task}-validation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    (REPORTS / "images").mkdir(exist_ok=True)
    compare("reg", "Session demand", "RMSE", (12, 14.2), 4)
    compare("clf", "High-demand classification", "ROC_AUC", (0.73, 0.775), 4)
    compare("daily", "Next-day network demand", "RMSE", (470, 570), 2)
