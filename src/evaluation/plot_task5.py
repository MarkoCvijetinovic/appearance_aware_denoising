import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.pgd.loader import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results" / "task5" / "colour_weighted_pgd"
FIGURES = PROJECT_ROOT / "reports" / "task5" / "colour_weighted_pgd" / "figures"
VARIANTS = (("grayscale", "grayscale", "#2a78d6"), ("rgb_fusion", "RGB fusion", "#eb6834"), ("gated", "gated", "#1baf7a"))
CONDITIONS = (("constant", "constant"), ("shuffled", "shuffled"), ("gaussian_0.05", "Gaussian\n0.05"),
              ("gaussian_0.15", "Gaussian\n0.15"))
METRICS = (("p2surface_squared", "P2S"), ("sharp_p2surface_squared", "sharp P2S"))
DATASETS = (("task3_dataset", "Task 3 dataset"), ("extended_dataset", "extended dataset"))


def plot(results, out):
    fig, axes = plt.subplots(len(DATASETS), len(METRICS), figsize=(6.7, 2.3 * len(DATASETS) + 0.4), squeeze=False,
                             sharey=True)
    width = 0.26
    for row, (dataset, dataset_label) in enumerate(DATASETS):
        table = pd.read_csv(Path(results) / dataset / "summary" / "ablation_vs_original.csv")
        for col, (metric, metric_label) in enumerate(METRICS):
            ax = axes[row][col]
            for i, (variant, label, colour) in enumerate(VARIANTS):
                part = table[table["variant"] == variant].set_index("colour")
                values = [part.loc[c, f"{metric}_rel_change_%"] for c, _ in CONDITIONS]
                significant = [part.loc[c, f"{metric}_wilcoxon_p"] < 0.05 for c, _ in CONDITIONS]
                xs = [k + (i - 1) * width for k in range(len(CONDITIONS))]
                ax.bar(xs, values, width * 0.92, color=colour, label=label, zorder=2)
                for x, v, s in zip(xs, values, significant):
                    if s:
                        ax.text(x, v + 0.15, "*", ha="center", va="bottom", fontsize=8, color="#52514e")
            ax.axhline(0, color="#52514e", linewidth=0.8, zorder=3)
            ax.set_xticks(range(len(CONDITIONS)))
            ax.set_xticklabels([label for _, label in CONDITIONS], fontsize=7)
            ax.tick_params(axis="y", labelsize=7, length=2)
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#9a9994")
            ax.set_title(f"{metric_label}, {dataset_label}", fontsize=8.5, loc="left")
            if col == 0:
                ax.set_ylabel("change vs original colours (%)", fontsize=7.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--out", default=str(FIGURES / "colour_ablation.pdf"))
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
