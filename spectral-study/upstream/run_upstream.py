"""Compare heat blur before and after the official 4-by-4 OptDigits readout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.fft import dctn, idctn
import sklearn
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from writers.raw_optdigits import ARCHIVE_SHA256, block_counts, load_original


WIDTHS = (0, 0.05, 0.10, 0.15, 0.20)
METHODS = ("raw", "pixel_rms", "dct_rms", "dct_noise_compensated")
STAGES = ("before_pool", "after_pool")
SPLIT_SEED = 20261212
CALIBRATION_SIZE = 512
EPS = 1e-12
GAIN_CAP = 64


def cosine(images):
    return dctn(images, axes=(-2, -1), type=2, norm="ortho")


def inverse_cosine(coeff):
    return idctn(coeff, axes=(-2, -1), type=2, norm="ortho")


def heat(images, relative_width):
    if relative_width == 0:
        return images
    length = images.shape[-1]
    eigen = np.sin(np.pi * np.arange(length, dtype=np.float64) / (2 * length)) ** 2
    response = np.exp(-2 * (relative_width * length) ** 2 * (eigen[:, None] + eigen))
    result = inverse_cosine(cosine(images) * response.astype(np.float32))
    return np.clip(result, 0, 1)


def pool(images):
    return images.reshape(-1, 8, 4, 8, 4).mean(axis=(2, 4))


def power(images):
    return np.mean(np.square(images, dtype=np.float64), axis=0)


def recognize(model, images):
    return model.predict(images.reshape(len(images), 64))


def predict_methods(model, observed, cal, test, source_spatial, source_cosine):
    # Only unlabeled, disjoint calibration rows determine the target moments.
    target_spatial = power(observed[cal])
    gain = np.minimum(GAIN_CAP, np.sqrt(source_spatial / np.maximum(target_spatial, EPS)))
    test_images = observed[test]
    outputs = {
        "raw": recognize(model, test_images),
        "pixel_rms": recognize(model, np.clip(test_images * gain.astype(np.float32), 0, 1)),
    }

    coeff_cal = cosine(observed[cal])
    coeff_test = cosine(test_images)
    target_power = power(coeff_cal)
    denominator = np.maximum(target_power, EPS)
    noise_variance = 1 / (12 * 255 ** 2)
    gains = {
        "dct_rms": np.sqrt(source_cosine / denominator),
        "dct_noise_compensated": np.sqrt(source_cosine * np.maximum(target_power - noise_variance, 0)) / denominator,
    }
    for name, gain in gains.items():
        gain = np.minimum(GAIN_CAP, gain).astype(np.float32)
        corrected = np.clip(inverse_cosine(coeff_test * gain), 0, 1)
        outputs[name] = recognize(model, corrected)
    return outputs


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(archive, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    train32, train_labels, test32, test_labels = load_original(archive)
    train8, test8 = (pool(x.astype(np.float32)) for x in (train32, test32))
    np.testing.assert_array_equal(train8 * 16, block_counts(train32))
    np.testing.assert_array_equal(test8 * 16, block_counts(test32))
    source_spatial = power(train8)
    source_cosine = power(cosine(train8))
    split = np.random.default_rng(SPLIT_SEED).permutation(len(test8))
    cal, test = split[:CALIBRATION_SIZE], split[CALIBRATION_SIZE:]
    y = test_labels[test]
    model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000, tol=1e-4)
    model.fit(train8.reshape(-1, 64), train_labels)
    if model.n_iter_.max() >= 1000:
        raise RuntimeError("L-BFGS reached its iteration cap")

    predictions = []
    scores = []
    float_test32 = test32.astype(np.float32)
    for width in WIDTHS:
        for stage in STAGES:
            observed = (pool(heat(float_test32, width)) if stage == "before_pool" else heat(test8, width))
            if width == 0:
                np.testing.assert_array_equal(observed, test8)
            observed = np.rint(np.clip(observed, 0, 1) * 255) / 255
            pred = predict_methods(model, observed, cal, test, source_spatial, source_cosine)
            for i, row in enumerate(test):
                predictions.append({"stage": stage, "relative_width": width, "row": row, "label": y[i],
                                    **{method: pred[method][i] for method in METHODS}})
            for method in METHODS:
                correct = int((pred[method] == y).sum())
                scores.append({"stage": stage, "relative_width": width, "method": method,
                               "n_eval": len(test), "correct": correct, "accuracy_pct": f"{100*correct/len(test):.6f}"})

    write_csv(out_dir / "predictions.csv", ["stage", "relative_width", "row", "label", *METHODS], predictions)
    write_csv(out_dir / "summary.csv", ["stage", "relative_width", "method", "n_eval", "correct", "accuracy_pct"], scores)
    metadata = {
        "protocol_commit": "ac01f832ba48b98970aa2fcae6c04174ff4e226a",
        "archive_sha256": ARCHIVE_SHA256, "train_n": len(train8), "test_n": len(test8),
        "calibration_n": len(cal), "evaluation_n": len(test), "split_seed": SPLIT_SEED,
        "model": {"solver": "lbfgs", "C": 1, "tolerance": 1e-4, "max_iter": 1000,
                  "actual_iterations": int(model.n_iter_.max())},
        "calibration_rows_sha256_int64_le": hashlib.sha256(cal.astype("<i8").tobytes()).hexdigest(),
        "evaluation_rows_sha256_int64_le": hashlib.sha256(test.astype("<i8").tobytes()).hexdigest(),
        "predictions_csv_sha256": sha256_file(out_dir / "predictions.csv"),
        "summary_csv_sha256": sha256_file(out_dir / "summary.csv"),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "threads": 1,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Unmodified UCI optdigits ZIP download")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.archive, args.out)
