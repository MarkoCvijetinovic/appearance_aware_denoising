import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.pgd.loader import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results" / "task4" / "colour_weighted_pgd"
FIGURES = PROJECT_ROOT / "reports" / "task4" / "figures"
VARIANTS = (("grayscale", "grayscale", "#2a78d6"), ("rgb_fusion", "RGB fusion", "#eb6834"), ("gated", "gated", "#1baf7a"))
SETTINGS = [(x, r) for x in (0.01, 0.02, 0.025) for r in (0.0, 0.05)]
METRICS = (("colour_vs_geometry.csv", "CD"), ("colour_vs_geometry_p2s.csv", "P2S"))
TRAIN_SETS = {"gso": "trained on 42 objects", "gso_scale": "trained on 126 objects"}


def setting_label(x, r):
    return f"{x * 100:g} %\n{'clean' if r == 0 else 'noisy'}"


def plot(results, train_sets, out):
    tables = {name: pd.read_csv(Path(results) / "summary" / name) for name, _ in METRICS}
    fig, axes = plt.subplots(len(train_sets), 2, figsize=(6.7, 2.3 * len(train_sets) + 0.4), squeeze=False,
                             sharey="col")
    width = 0.26
    for row, train_set in enumerate(train_sets):
        for col, (name, metric) in enumerate(METRICS):
            ax = axes[row][col]
            table = tables[name]
            for i, (variant, label, colour) in enumerate(VARIANTS):
                line = table[(table["variant"] == variant) & (table["train_set"] == train_set)].iloc[0]
                values = [line[f"rel_%_xyz{x:g}_rgb{r:g}"] for x, r in SETTINGS]
                ax.bar([k + (i - 1) * width for k in range(len(SETTINGS))], values, width * 0.92, color=colour,
                       label=label, zorder=2)
            ax.axhline(0, color="#52514e", linewidth=0.8, zorder=3)
            ax.set_xticks(range(len(SETTINGS)))
            ax.set_xticklabels([setting_label(x, r) for x, r in SETTINGS], fontsize=7)
            ax.tick_params(axis="y", labelsize=7, length=2)
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#9a9994")
            title = f"{metric}, {TRAIN_SETS[train_set]}" if len(train_sets) > 1 else metric
            ax.set_title(title, fontsize=8.5, loc="left")
            if col == 0:
                ax.set_ylabel("change vs geometry only (%)", fontsize=7.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--out", default=str(FIGURES))
    args = parser.parse_args()
    results, out = Path(args.results), Path(args.out)
    plot(results / "task3_dataset", ["gso"], out / "colour_effect_task3_dataset.pdf")
    plot(results / "extended_dataset", ["gso", "gso_scale"], out / "colour_effect_extended_dataset.pdf")


if __name__ == "__main__":
    main()
