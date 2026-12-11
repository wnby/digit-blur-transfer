"""Recreate the manuscript figures from the official test split and results.csv."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import SIGMAS, blur, load_split


ROOT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.linewidth": 0.55,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
    "pdf.compression": 9,
})
PDF_METADATA = {"CreationDate": None, "ModDate": None}


def draw_examples(data_dir, output):
    images, labels = load_split(data_dir, "optdigits.tes")
    examples = images[:2]
    levels = (0, 0.8, 1.2, 2.0)
    fig, axes = plt.subplots(2, len(levels), figsize=(3.25, 1.59))
    fig.subplots_adjust(left=0.10, right=0.998, top=0.84, bottom=0.01,
                        hspace=0.055, wspace=0.065)
    for col, sigma in enumerate(levels):
        grids = blur(examples, sigma).reshape(-1, 8, 8)
        for row, grid in enumerate(grids):
            ax = axes[row, col]
            # A mesh retains the 64 original cells as vector elements in the PDF.
            ax.pcolormesh(grid, cmap="gray_r", vmin=0, vmax=1,
                          edgecolors="face", linewidth=0.14, antialiased=False)
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#b4b4b4")
                spine.set_linewidth(0.50)
            if row == 0:
                header = "Clean" if sigma == 0 else rf"$\sigma$ = {sigma:.1f}"
                ax.set_title(header, fontsize=8, pad=3)
            if col == 0:
                ax.set_ylabel(str(labels[row]), rotation=0, labelpad=6, va="center")
    fig.savefig(output, metadata=PDF_METADATA)
    plt.close(fig)


def draw_accuracy(results_csv, output):
    with results_csv.open(encoding="utf-8", newline="") as file:
        results = list(csv.DictReader(file))
    fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.28), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.155, right=0.975, top=0.83, bottom=0.128, hspace=0.47)
    for ax, (key, title) in zip(axes, (("svm", "RBF SVM"),
                                       ("logistic", "Logistic regression"))):
        rows = sorted((r for r in results if r["model"] == key),
                      key=lambda r: float(r["sigma"]))
        levels = [float(r["sigma"]) for r in rows]
        if levels != list(SIGMAS):
            raise ValueError(f"Missing or duplicate blur conditions for {key}: {levels}")
        clean = [float(r["clean_accuracy_pct"]) for r in rows]
        mixed = [float(r["augmented_accuracy_pct"]) for r in rows]
        ax.plot(levels, clean, label="Clean training", color="#414957", linewidth=1.35,
                linestyle="--", marker="s", markersize=4.2,
                markerfacecolor="white", markeredgewidth=0.85)
        ax.plot(levels, mixed, label="Clean + blur training", color="#006f84",
                linewidth=1.6, marker="o", markersize=3.0)
        ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=3)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Accuracy (%)", labelpad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9dfe1", linewidth=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", width=0.55, length=2.4, pad=2)
    axes[-1].set_xticks(SIGMAS, ["0", "0.4", "0.8", "1.2", "1.6", "2.0"])
    axes[-1].set_xlabel(r"Test blur $\sigma$ (input cells)", labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False,
               ncol=2, bbox_to_anchor=(0.53, 0.995), fontsize=7.6,
               columnspacing=1.1, handlelength=2.0, handletextpad=0.45)
    fig.savefig(output, metadata=PDF_METADATA)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-csv", type=Path, default=ROOT / "results" / "results.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper" / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw_examples(args.data_dir, args.output_dir / "examples.pdf")
    draw_accuracy(args.results_csv, args.output_dir / "accuracy.pdf")


if __name__ == "__main__":
    main()
