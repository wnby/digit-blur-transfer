"""Audit all paired results and the exploratory label counts from saved predictions."""

import csv
from collections import Counter, defaultdict

import numpy as np

from experiment import ROOT, SIGMAS, load_split, paired_intervals


def read_rows(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    _, labels = load_split(ROOT / "data", "optdigits.tes")
    grouped = defaultdict(list)
    for row in read_rows("predictions.csv"):
        grouped[float(row["sigma"])].append(row)
    if set(SIGMAS) != set(grouped):
        raise ValueError("Unexpected test widths in predictions.csv")
    for sigma, rows in grouped.items():
        if [int(r["test_row"]) for r in rows] != list(range(len(labels))):
            raise ValueError(f"Missing, duplicated, or reordered rows at sigma {sigma}")
        np.testing.assert_array_equal(labels, [int(r["label"]) for r in rows])

    results = read_rows("results.csv")
    expected_order = [(model, width) for model in ("svm", "logistic") for width in SIGMAS]
    if [(r["model"], float(r["sigma"])) for r in results] != expected_order:
        raise ValueError("Unexpected model or blur conditions in results.csv")

    differences = []
    for result in results:
        model, sigma = result["model"], float(result["sigma"])
        rows = grouped[sigma]
        clean = np.array([int(r[f"{model}_clean"]) for r in rows]) == labels
        augmented = np.array([int(r[f"{model}_augmented"]) for r in rows]) == labels
        difference = augmented.astype(int) - clean.astype(int)
        counts = {"n_test": len(labels), "clean_correct": clean.sum(),
                  "augmented_correct": augmented.sum(), "errors_corrected": (difference == 1).sum(),
                  "new_errors": (difference == -1).sum()}
        for key, calculated in counts.items():
            np.testing.assert_equal(int(result[key]), calculated, err_msg=f"{model} {sigma} {key}")
        observed = [float(result[k]) for k in ("clean_accuracy_pct", "augmented_accuracy_pct", "gain_pp")]
        calculated = 100 * np.array([clean.mean(), augmented.mean(), difference.mean()])
        np.testing.assert_allclose(observed, calculated, atol=5e-7, rtol=0)
        differences.append(difference)
    intervals = paired_intervals(np.array(differences))
    saved = [[float(row[k]) for row in results] for k in ("lower_95_pp", "upper_95_pp")]
    np.testing.assert_allclose(saved, intervals, atol=5e-7, rtol=0)

    print(f"Verified {len(results)} paired comparisons of {len(labels):,} test digits.")
    for key in ("svm_clean", "svm_augmented", "logistic_clean"):
        rows = grouped[2.0]
        label, count = Counter(row[key] for row in rows).most_common(1)[0]
        correct = sum(row[key] == label == row["label"] for row in rows)
        print(f"sigma 2.0, {key}: most frequent prediction {label}, "
              f"{count} times ({correct} correct).")


if __name__ == "__main__":
    main()
