"""Rebuild the two frozen primary conditions using dense operators and CPU CNN inference."""

import argparse
import bz2
import gzip
import hashlib
import json
from pathlib import Path
import platform
import struct

import numpy as np
import scipy
from scipy.linalg import expm
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F


SEEDS = [17, 29, 43]
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(name, cache, training):
    if name == "mnist":
        stem, n = ("train", 60000) if training else ("t10k", 10000)
        with gzip.open(cache / (stem + "-images-idx3-ubyte.gz"), "rb") as f:
            assert struct.unpack(">IIII", f.read(16)) == (2051, n, 28, 28)
            x = np.frombuffer(f.read(), np.uint8).reshape(n, 28, 28).astype(np.float32)
            x /= 255
        with gzip.open(cache / (stem + "-labels-idx1-ubyte.gz"), "rb") as f:
            assert struct.unpack(">II", f.read(8)) == (2049, n)
            y = np.frombuffer(f.read(), np.uint8).copy()
    else:
        filename, n = ("usps.bz2", 7291) if training else ("usps.t.bz2", 2007)
        x, y = np.empty((n, 256), np.float32), np.empty(n, np.uint8)
        with bz2.open(cache / filename, "rt", encoding="ascii") as f:
            for i, line in enumerate(f):
                fields = line.split()
                y[i] = int(fields[0]) - 1
                assert len(fields) == 257
                x[i] = [float(pair.split(":")[1]) for pair in fields[1:]]
            assert i+1 == n
        x = ((x+1) / 2).reshape(n,16,16)
    return x, y


def rebuild_views(train, test_images, calibration_ids, evaluation_ids):
    side = train.shape[1]
    # The path graph has unit edge weights and a single neighbour at each endpoint.
    diff = np.diff(np.eye(side), axis=0)
    diffusion = expm(-0.5 * (.15*side)**2 * diff.T @ diff)
    blurred = diffusion @ test_images @ diffusion.T
    observed = (np.rint(np.clip(blurred,0,1) * 255) / 255).astype(np.float32)
    k, n = np.indices((side, side))
    u = np.cos(np.pi * (n+.5)*k/side) * np.sqrt(2/side)
    u[0] /= np.sqrt(2)
    np.testing.assert_allclose(u.T @ u, np.eye(side), rtol=0, atol=2e-14)
    reference = np.zeros((side, side))
    for chunk in np.array_split(train, (len(train)+511)//512):
        reference += np.square(u @ chunk @ u.T).sum(axis=0)
    reference /= len(train)
    t_power = np.square(u @ observed[calibration_ids] @ u.T).mean(axis=0)
    gain = np.minimum(64, np.sqrt(reference*np.maximum(t_power - 1/(12*255**2), 0)) /
                      np.maximum(t_power, 1e-12))
    raw = observed[evaluation_ids]
    restored = u.T @ ((u @ raw @ u.T) * gain) @ u
    restored = np.clip(restored, 0, 1).astype(np.float32)
    return {"raw":raw, "dct_noise":restored}


@torch.inference_mode()
def infer_cpu(images, weights):
    # Rebuild the head with native adaptive averaging, independent of the training
    # module's separable 7-by-7 to 4-by-4 reduction.
    preds, margins = [], []
    for a in range(0, len(images), 128):
        z = torch.from_numpy(images[a:a+128,None])
        for key in ("features.0", "features.3"):
            z = F.max_pool2d(F.relu(F.conv2d(z, weights[key+".weight"], weights[key+".bias"], padding=1)),2)
        z = F.adaptive_avg_pool2d(z, (4,4)).flatten(1)
        z = F.relu(F.linear(z, weights["classifier.1.weight"], weights["classifier.1.bias"]))
        values = F.linear(z, weights["classifier.3.weight"], weights["classifier.3.bias"])
        first_two, indices = values.topk(2, dim=1)
        preds.append(indices[:,0].numpy())
        margins.append((first_two[:,0] - first_two[:,1]).numpy())
    return np.concatenate(preds), np.concatenate(margins)


def paired_ci(raw, calibrated):
    per_image = (calibrated.astype(np.int32)-raw.astype(np.int32)).mean(axis=0)
    rng = np.random.default_rng(5617)
    values = np.empty(10000)
    for start in range(0, 10000, 40):
        ix = rng.integers(len(per_image), size=(40, len(per_image)))
        values[start:start+40] = 100*per_image[ix].mean(axis=1)
    return np.percentile(values, [2.5,97.5]).tolist()


def audit(name, cache, runs):
    train, _ = read_split(name, cache, True)
    test, labels = read_split(name, cache, False)
    order = np.random.default_rng(20261212).permutation(len(test))
    cal, ids = order[:512], order[512:]
    assert len(np.intersect1d(cal, ids)) == 0 and len(np.unique(order)) == len(test)
    # Compare normalized source arrays, before corruption or quantization.
    seen = {hashlib.sha256(x).digest() for x in train}
    target_hashes = [hashlib.sha256(x).digest() for x in test]
    reference_hashes = {target_hashes[i] for i in cal}
    exact_overlap = {
        "evaluation_images_equal_to_any_train": sum(target_hashes[i] in seen for i in ids),
        "calibration_images_equal_to_any_train": sum(target_hashes[i] in seen for i in cal),
        "evaluation_images_equal_to_any_calibration": sum(target_hashes[i] in reference_hashes for i in ids),
    }
    views = rebuild_views(train, test, cal, ids)
    truth = labels[ids]
    path = runs / (name + ".npz")
    out = {"evaluation_n":len(ids), "calibration_n":len(cal), "train_n":len(train),
           "overlapping_ids":0, "exact_image_overlap":exact_overlap, "predictions_file_sha256":digest(path), "seeds":[]}
    hits = {key:[] for key in views}
    with np.load(path, allow_pickle=False) as archived:
        np.testing.assert_array_equal(archived["test_id"], ids)
        np.testing.assert_array_equal(archived["calibration_id"], cal)
        np.testing.assert_array_equal(archived["seeds"], SEEDS)
        np.testing.assert_array_equal(archived["label"], truth)
        for i, seed in enumerate(SEEDS):
            ckpt_path = runs / "checkpoints" / f"{name}_clean_s{seed}.pt"
            ckpt = torch.load(ckpt_path,weights_only=True,map_location="cpu")
            cfg = ckpt["config"]
            assert (cfg["seed"],cfg["arm"],cfg["dataset"]) == (seed,"clean",name)
            item = {"seed":seed, "clean_checkpoint_sha256":digest(ckpt_path)}
            for key, view in views.items():
                pred, margin = infer_cpu(view, ckpt["state_dict"])
                saved = archived[f"pred__reflect__r15__q8__{key}"][i]
                mismatch = np.flatnonzero(pred != saved)
                is_correct = pred == truth
                hits[key].append(is_correct)
                item[key] = {"correct":int(is_correct.sum()), "disagreements":int(len(mismatch)),
                             "min_top2_logit_margin":float(margin.min()),
                             "mismatches":[{"test_id":int(ids[j]),"margin":float(margin[j]),
                                            "independent":int(pred[j]), "archived":int(saved[j])} for j in mismatch]}
            out["seeds"].append(item)
    raw, nc = (np.array(hits[key]) for key in ("raw","dct_noise"))
    out.update({"raw_accuracy_pct":100*raw.mean(), "corrected_accuracy_pct":100*nc.mean(),
                "gain_pp":100*(nc.mean()-raw.mean()), "paired_ci95_pp":paired_ci(raw,nc)})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"cache")
    parser.add_argument("--runs",type=Path,default=ROOT/"runs")
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("primary_audit.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    report = {"python":platform.python_version(),"numpy":np.__version__,
              "scipy":scipy.__version__,"torch":str(torch.__version__), "device":"cpu", "threads":2}
    with threadpool_limits(limits=2):
        for dataset in ("usps","mnist"):
            report[dataset] = audit(dataset, args.cache, args.runs)
            print(dataset, report[dataset]["gain_pp"], report[dataset]["paired_ci95_pp"], flush=True)
    report["scope"] = {
        "treatment": "Reflective heat at 0.15 times native side length, Q8 output, known bit depth, hidden width.",
        "source_reference": "Uncentered cosine power from all official training images, ignoring labels.",
        "target_reference": "Uncentered cosine power from exactly 512 held-out unlabeled calibration images.",
        "test": "Each frozen clean CNN receives both observed and restored versions of each remaining test ID.",
        "interval": "Paired evaluation-image bootstrap, 10000 samples, RNG 5617, three seeds averaged per image.",
        "interpretation": "Estimates condition on these three checkpoints and this calibration sample. Comparison is against the uncorrected clean CNN.",
    }
    args.out.write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    if any(r[m]["disagreements"] for d in ("usps","mnist") for r in report[d]["seeds"] for m in ("raw","dct_noise")):
        raise SystemExit("One or more predictions differ. Inspect the audit report.")
