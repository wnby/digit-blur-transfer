"""Run the four fixed classifiers and save all predictions and paired comparisons."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
DATA_URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
CHECKSUMS = {
    "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
}
SIGMAS = (0, 0.4, 0.8, 1.2, 1.6, 2.0)
BOOTSTRAP_REPLICATES = 10_000


def load_split(data_dir, filename):
    path = data_dir / filename
    if path.exists():
        contents = path.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=45) as response:
            with ZipFile(io.BytesIO(response.read())) as archive:
                contents = archive.read(filename)

    if hashlib.sha256(contents).hexdigest() != CHECKSUMS[filename]:
        raise ValueError(f"Checksum mismatch for {path}. Check the original file bytes.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    rows = np.loadtxt(io.BytesIO(contents), delimiter=",", dtype=np.uint8)
    return rows[:, :-1].astype(np.float64) / 16.0, rows[:, -1]


def blur(images, sigma):
    if sigma == 0:
        return images
    grids = images.reshape(-1, 8, 8)
    blurred = gaussian_filter(grids, sigma=sigma, axes=(1, 2), mode="reflect", truncate=4.0)
    return blurred.reshape(-1, 64)


def fit_and_predict(x_train, y_train, x_test):
    test_views = [blur(x_test, sigma) for sigma in SIGMAS]
    augmented = np.concatenate((x_train, blur(x_train, 0.8)))
    regimes = {
        "clean": (x_train, y_train, np.ones(len(y_train))),
        "augmented": (augmented, np.tile(y_train, 2), np.full(len(augmented), 0.5)),
    }
    predictions = {}
    for regime, (features, labels, weights) in regimes.items():
        models = {
            "svm": SVC(C=10, kernel="rbf", gamma=0.1, tol=0.001),
            "logistic": LogisticRegression(C=1, solver="lbfgs", penalty="l2",
                                           tol=0.0001, max_iter=3000),
        }
        for name, model in models.items():
            model.fit(features, labels, sample_weight=weights)
            predictions[name, regime] = np.stack([model.predict(view) for view in test_views])
    return predictions


def paired_intervals(differences):
    """Resample each image once per replicate, sharing indices across all contrasts."""
    rng = np.random.default_rng(2026)
    n_images = differences.shape[1]
    bootstrap_means = np.empty((BOOTSTRAP_REPLICATES, len(differences)))
    for start in range(0, BOOTSTRAP_REPLICATES, 100):
        stop = min(start + 100, BOOTSTRAP_REPLICATES)
        indices = rng.integers(n_images, size=(stop - start, n_images))
        bootstrap_means[start:stop] = differences[:, indices].mean(axis=2).T
    return np.percentile(bootstrap_means, [2.5, 97.5], axis=0) * 100


def save_results(directory, predictions, y_test):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sigma", "test_row", "label",
                         *[f"{model}_{regime}" for model, regime in predictions]])
        for level, sigma in enumerate(SIGMAS):
            for row, label in enumerate(y_test):
                writer.writerow([sigma, row, label, *[p[level, row] for p in predictions.values()]])

    correct = {key: (p == y_test).astype(np.int8) for key, p in predictions.items()}
    contrasts = []
    names = []
    for model in ("svm", "logistic"):
        for level, sigma in enumerate(SIGMAS):
            clean = correct[model, "clean"][level]
            augmented = correct[model, "augmented"][level]
            contrasts.append(augmented - clean)
            names.append((model, level, sigma))
    lower, upper = paired_intervals(np.stack(contrasts))

    with (directory / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "sigma", "n_test", "clean_correct", "augmented_correct",
                         "clean_accuracy_pct", "augmented_accuracy_pct", "gain_pp",
                         "lower_95_pp", "upper_95_pp", "errors_corrected", "new_errors"])
        for i, (model, level, sigma) in enumerate(names):
            clean = correct[model, "clean"][level]
            augmented = correct[model, "augmented"][level]
            difference = contrasts[i]
            percentages = (clean.mean() * 100, augmented.mean() * 100, difference.mean() * 100,
                           lower[i], upper[i])
            writer.writerow([model, sigma, len(y_test), clean.sum(), augmented.sum(),
                             *[f"{value:.6f}" for value in percentages],
                             np.sum(difference == 1), np.sum(difference == -1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    x_train, y_train = load_split(args.data_dir, "optdigits.tra")
    x_test, y_test = load_split(args.data_dir, "optdigits.tes")
    with threadpool_limits(limits=1):
        predictions = fit_and_predict(x_train, y_train, x_test)
    save_results(args.output_dir, predictions, y_test)
    print(f"Trained on {len(y_train):,} original digits; scored {len(y_test):,} test digits at each level.")
    print((args.output_dir / "results.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
