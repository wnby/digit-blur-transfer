"""Summarize paired, image-level contrasts from the saved OptDigits predictions."""

import csv
from pathlib import Path
import argparse

import numpy as np


def summarize(directory):
    data = np.genfromtxt(directory / "predictions.csv", delimiter=",", names=True,
                         dtype=None, encoding="utf-8")
    contrasts = []
    for width in sorted(set(data["relative_width"])):
        correct = {}
        for stage in ("before_pool", "after_pool"):
            rows = data[(data["stage"] == stage) & (data["relative_width"] == width)]
            for method in ("raw", "dct_noise_compensated"):
                correct[stage, method] = (rows[method] == rows["label"]).astype(np.int8)
            if stage == "before_pool":
                ids = rows["row"]
            else:
                np.testing.assert_array_equal(ids, rows["row"])
            difference = correct[stage, "dct_noise_compensated"] - correct[stage, "raw"]
            contrasts.append((width, stage + "_corrected_minus_raw", difference))
        for method in ("raw", "dct_noise_compensated"):
            difference = correct["before_pool", method] - correct["after_pool", method]
            contrasts.append((width, method + "_before_minus_after", difference))

    differences = np.stack([x[2] for x in contrasts], axis=1)
    n, k = differences.shape
    rng = np.random.default_rng(5617)
    estimates = np.empty((10000, k), dtype=np.float64)
    for start in range(0, 10000, 100):
        indices = rng.integers(n, size=(100, n))
        estimates[start:start + 100] = 100*differences[indices].mean(axis=1)
    intervals = np.quantile(estimates, [0.025, 0.975], axis=0)
    with (directory / "paired_differences.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["relative_width", "contrast", "n_eval", "fixed", "lost",
                         "difference_pp", "lower95_pp", "upper95_pp"])
        for i,(width,contrast,diff) in enumerate(contrasts):
            writer.writerow([width,contrast,n,np.sum(diff == 1),np.sum(diff == -1),
                             f"{100*diff.mean():.6f}",f"{intervals[0,i]:.6f}",f"{intervals[1,i]:.6f}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    summarize(args.results)
