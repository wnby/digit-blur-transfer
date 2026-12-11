"""Check scores, split, file hashes, and independently reconstruct predictions."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.linalg import expm
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from writers.raw_optdigits import load_original


def explicit_blur(x, width):
    """Separable matrix exponential of the reflecting path-graph Laplacian."""
    n = x.shape[-1]
    forward_difference = np.diff(np.eye(n), axis=0)
    kernel = expm(-0.5 * (width * n) ** 2 * forward_difference.T @ forward_difference)
    return kernel @ x @ kernel.T


def verify(archive, results):
    metadata = json.loads((results / "metadata.json").read_text(encoding="utf-8"))
    for name in ("summary", "predictions"):
        assert sha256((results / (name + ".csv")).read_bytes()).hexdigest() == metadata[name + "_csv_sha256"]
    assert sha256(archive.read_bytes()).hexdigest() == metadata["archive_sha256"]
    with ZipFile(archive) as zip_file:
        train = np.loadtxt(BytesIO(zip_file.read("optdigits.tra")), delimiter=",")
        test = np.loadtxt(BytesIO(zip_file.read("optdigits.tes")), delimiter=",")
    x = train[:, :-1].reshape(-1,8,8).astype(np.float32) / 16
    y = train[:, -1]
    xt = test[:, :-1].reshape(-1,8,8) / 16
    yt = test[:, -1].astype(int)
    _, _, original, original_y = load_original(archive)
    np.testing.assert_equal(yt, original_y)
    np.testing.assert_equal(xt, original.reshape(-1,8,4,8,4).mean(axis=(2,4)))
    idx = np.random.default_rng(20261212).permutation(len(xt))
    cal, ev = idx[:512], idx[512:]
    assert not set(cal) & set(ev)
    assert sha256(ev.astype("<i8").tobytes()).hexdigest() == metadata["evaluation_rows_sha256_int64_le"]
    assert sha256(cal.astype("<i8").tobytes()).hexdigest() == metadata["calibration_rows_sha256_int64_le"]

    with (results / "summary.csv").open(encoding="utf-8", newline="") as f:
        scores = {(r["stage"], float(r["relative_width"]), r["method"]): r for r in csv.DictReader(f)}
    predictions = np.genfromtxt(results / "predictions.csv", delimiter=",", names=True,
                                dtype=None, encoding="utf-8")
    clf = LogisticRegression(C=1, max_iter=1000, tol=1e-4, solver="lbfgs").fit(x.reshape(-1,64), y)
    # Explicit orthonormal DCT-II matrix, independent of SciPy's FFT backend.
    k, n = np.indices((8, 8))
    u = np.cos(np.pi * (n + 0.5) * k / 8) * 0.5
    u[0] /= np.sqrt(2)
    ps = np.mean(x.astype(np.float64) ** 2, axis=0)
    pd = np.mean((u @ x @ u.T) ** 2, axis=0)
    methods = ("raw", "pixel_rms", "dct_rms", "dct_noise_compensated")
    stages = ("before_pool", "after_pool")
    r_values = (0, .05, .10, .15, .20)
    assert len(scores) == len(methods) * len(r_values) * len(stages)
    assert len(predictions) == len(ev) * len(r_values) * len(stages)
    for r in r_values:
        for stage in stages:
            if stage == "before_pool":
                view = explicit_blur(original, r).reshape(-1,8,4,8,4).mean(axis=(2,4))
            else:
                view = explicit_blur(xt, r)
            q = np.rint(np.clip(view, 0, 1) * 255) / 255
            pix = np.sqrt(ps / np.maximum(np.mean(q[cal]**2, axis=0), 1e-12))
            d = u @ q @ u.T
            t = np.mean(d[cal]**2, axis=0)
            rms = np.sqrt(pd / np.maximum(t, 1e-12))
            nc = np.sqrt(pd * np.maximum(t - 1/(12*255**2), 0)) / np.maximum(t, 1e-12)
            views = (q[ev], q[ev]*np.minimum(pix,64),
                     u.T @ (d[ev]*np.minimum(rms,64)) @ u, u.T @ (d[ev]*np.minimum(nc,64)) @ u)
            saved = predictions[(predictions["relative_width"] == r) & (predictions["stage"] == stage)]
            np.testing.assert_equal(saved["row"], ev)
            np.testing.assert_equal(saved["label"], yt[ev])
            for name, estimated in zip(methods, views):
                numeric = clf.predict(np.clip(estimated, 0, 1).reshape(-1,64))
                np.testing.assert_equal(numeric, saved[name], err_msg=f"{stage} r={r} {name}")
                correct = int(np.count_nonzero(saved[name] == yt[ev]))
                summary = scores[stage, r, name]
                assert correct == int(summary["correct"]) and len(ev) == int(summary["n_eval"])
                np.testing.assert_allclose(float(summary["accuracy_pct"]), 100 * correct/len(ev), atol=5e-7, rtol=0)
    print(f"Verified all {len(scores)} cells and {len(predictions)*len(methods):,} predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        verify(args.archive, args.results)
