"""Training-only descriptive check of the quantization cross-moment assumption.

Use exactly the split in DESIGN.md: shuffle official training rows with seed 741,
then diagnose rows 512:1536 at reflected width 0.15. For every DCT mode report
the uncentered normalized cross-moment E[z e]/sqrt(E[z^2] E[e^2]), where z is
the original clean coefficient and e is rounded blur minus float32 blur.

The median and 90th percentile of its absolute value are summarized by the
original radial bands (low includes DC), all modes, and DC alone. One hundred
fixed row permutations of e provide descriptive finite-sample context. They
preserve each mode's mean and marginal moments, including DC. Their intervals
are permutation-reference ranges, not confidence intervals or p-values.
No classifier, labels, calibration method, or held-out test row is used.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_prep.benchmark_data import load_training_split
from spectral import forward, observe


def cross_moments(dataset, cache, permutations=100):
    training, _ = load_training_split(dataset, cache)
    ids = np.random.default_rng(741).permutation(len(training))[512:1536]
    clean = training[ids]
    del training
    z = forward(clean.astype(np.float64), "dct")
    blurred = observe(clean, 0.15, None)
    side = clean.shape[-1]
    k = np.arange(side)
    radius = np.hypot(k[:, None], k[None, :]) / (np.sqrt(2) * (side - 1))
    dc = np.zeros((side, side), bool)
    dc[0, 0] = True
    masks = {
        "low": radius < 1 / 3,
        "mid": (radius >= 1 / 3) & (radius < 2 / 3),
        "high": radius >= 2 / 3,
        "all": np.ones((side, side), bool),
        "dc": dc,
    }
    results = []
    for bits in (8, 4):
        quantized = observe(clean, 0.15, bits)
        error = forward(quantized.astype(np.float64) - blurred.astype(np.float64), "dct")
        denominator = np.sqrt(np.mean(z * z, axis=0) * np.mean(error * error, axis=0))
        assert np.all(denominator > 0), "A mode has zero empirical power"
        correlation = np.mean(z * error, axis=0) / denominator
        reference = {band: [] for band in masks}
        rng = np.random.default_rng(741203)
        for _ in range(permutations):
            permuted = np.mean(z * error[rng.permutation(len(error))], axis=0) / denominator
            for band, mask in masks.items():
                reference[band].append(np.percentile(np.abs(permuted[mask]), [50, 90]))
        for band, mask in masks.items():
            empirical = np.percentile(np.abs(correlation[mask]), [50, 90])
            null = np.asarray(reference[band])
            bounds = np.percentile(null, [2.5, 50, 97.5], axis=0)
            results.append(dict(
                dataset=dataset, bits=bits, band=band, n_images=len(clean), modes=int(mask.sum()),
                permutations=permutations, permutation_seed=741203,
                mean_signed_uncentered_corr=float(correlation[mask].mean()),
                median_abs_uncentered_corr=float(empirical[0]),
                p90_abs_uncentered_corr=float(empirical[1]),
                perm_median_abs_lower95=float(bounds[0, 0]),
                perm_median_abs_median=float(bounds[1, 0]),
                perm_median_abs_upper95=float(bounds[2, 0]),
                perm_p90_abs_lower95=float(bounds[0, 1]),
                perm_p90_abs_median=float(bounds[1, 1]),
                perm_p90_abs_upper95=float(bounds[2, 1]),
            ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("cross_moment.csv"))
    args = parser.parse_args()
    rows = [row for dataset in ("mnist", "usps") for row in cross_moments(dataset, args.cache)]
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output} ({len(rows)} rows)")
    for row in rows:
        print(row["dataset"], row["bits"], row["band"],
              "observed median/p90", f"{row['median_abs_uncentered_corr']:.5f}",
              f"{row['p90_abs_uncentered_corr']:.5f}",
              "permuted medians", f"{row['perm_median_abs_median']:.5f}",
              f"{row['perm_p90_abs_median']:.5f}")


if __name__ == "__main__":
    main()
