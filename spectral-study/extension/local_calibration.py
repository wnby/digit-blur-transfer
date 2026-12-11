"""Evaluate focus-conditioned spectral calibration and summarize saved predictions."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spectral import EPS, calibrated_gain, correct, forward, noise_variance, observe, power


WIDTHS = np.array([0, 5, 10, 15, 20], dtype=np.uint8)
DATA = ("mnist", "usps", "kmnist")
SEEDS = (17, 29, 43)
NEIGHBORS = 64
CALIBRATION = 512


def focus(images):
    result = np.empty(len(images), dtype=np.float64)
    for start in range(0, len(images), 128):
        batch = images[start:start+128].astype(np.float64)
        vertical = np.diff(batch, axis=1)
        horizontal = np.diff(batch, axis=2)
        numerator = (vertical**2).sum(axis=(1,2)) + (horizontal**2).sum(axis=(1,2))
        centered = batch - batch.mean(axis=(1,2), keepdims=True)
        denominator = (centered**2).sum(axis=(1,2))
        result[start:start+len(batch)] = np.log((numerator+EPS)/(denominator+EPS))
    return result


def nearest_indices(calibration_scores, evaluation_scores, neighbors):
    if neighbors <= 0 or neighbors > len(calibration_scores):
        raise ValueError("Neighbor count outside calibration pool")
    selected = np.empty((len(evaluation_scores), neighbors), dtype=np.int32)
    for start in range(0, len(selected), 128):
        distances = np.abs(evaluation_scores[start:start+128,None] - calibration_scores[None,:])
        # Stable sorting preserves the seeded calibration row rank for exact distance ties.
        selected[start:start+len(distances)] = np.argsort(distances, axis=1, kind="stable")[:,:neighbors]
    return selected


def local_correct(source, calibration, evaluation, rows):
    """Reuse the same gain for queries with the same set of nearest calibration ranks."""
    subsets, which = np.unique(np.sort(rows, axis=1), axis=0, return_inverse=True)
    which = which.reshape(-1)
    ref_square = forward(calibration.astype(np.float64), "dct")**2
    all_gains = np.empty((len(subsets), *calibration.shape[1:]), dtype=np.float64)
    for start in range(0, len(subsets), 32):
        chosen = subsets[start:start+32]
        moments = ref_square[chosen].mean(axis=1)
        all_gains[start:start+len(chosen)] = calibrated_gain(source, moments, noise_variance(8))
    out = np.empty_like(evaluation)
    for start in range(0, len(evaluation), 128):
        batch = evaluation[start:start+128]
        gains = all_gains[which[start:start+len(batch)]]
        out[start:start+len(batch)] = correct(batch, "dct", gains)
    return out


def views(clean, severity):
    observed = np.empty_like(clean, dtype=np.float32)
    for width in np.unique(severity):
        choose = severity == width
        observed[choose] = observe(clean[choose], float(width)/100, 8, "reflect")
    return observed


def run_condition(source, calibration, evaluation, cal_width, eval_width, classify, condition):
    # Digit/character labels are never an input to the retrieval or restoration procedures.
    cal_score, eval_score = focus(calibration), focus(evaluation)
    rows = nearest_indices(cal_score, eval_score, NEIGHBORS)
    counts = np.column_stack([(cal_width[rows] == w).sum(axis=1) for w in WIDTHS]).astype(np.uint8)
    output = {"calibration_focus": cal_score, "evaluation_focus": eval_score,
              "neighbor_calibration_rank": rows.astype(np.uint16), "neighbor_width_counts": counts,
              "calibration_width": cal_width, "evaluation_width": eval_width}

    def restore(refs, digits):
        return correct(digits, "dct", calibrated_gain(source, power(refs, "dct"), noise_variance(8)))

    if condition == "mixed":
        output["pred_raw"] = classify(evaluation)
        output["pred_fixed64"] = classify(restore(calibration[:NEIGHBORS], evaluation))
        oracle = np.empty_like(evaluation)
        for width in WIDTHS:
            subset = eval_width == width
            oracle[subset] = restore(calibration[cal_width == width], evaluation[subset])
        output["pred_oracle"] = classify(oracle)
    output["pred_global512"] = classify(restore(calibration, evaluation))
    output["pred_local64"] = classify(local_correct(source, calibration, evaluation, rows))
    return {condition+"__"+key: value for key, value in output.items()}


def split(n):
    perm = np.random.default_rng(20261212).permutation(n)
    return perm[:CALIBRATION], perm[CALIBRATION:]


def predict_all(train, test, classify):
    refs, ids = split(len(test))
    archive = {"test_id":ids, "calibration_id":refs, "seeds":np.array(SEEDS)}
    source = power(train, "dct")
    for condition in ("mixed","homogeneous"):
        if condition == "mixed":
            cw = WIDTHS[np.arange(len(refs)) % len(WIDTHS)]
            ew = WIDTHS[np.arange(len(ids)) % len(WIDTHS)]
        else:
            cw = np.full(len(refs), 15, dtype=np.uint8)
            ew = np.full(len(ids), 15, dtype=np.uint8)
        cal = views(test[refs], cw)
        evaluation = views(test[ids], ew)
        archive.update(run_condition(source, cal, evaluation, cw, ew, classify, condition))
    return archive


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_dataset(dataset, args):
    import torch
    from evaluate import classify as torch_classify
    from neural_training import load_checkpoint
    if dataset == "kmnist":
        from kmnist_data import SOURCE, load_dataset
        train, _, test, test_labels = load_dataset(args.kmnist_cache)
        kmcache = (args.kmnist_cache or Path(__file__).resolve().parent/"cache") / "kmnist"
        files = [kmcache/name for name in sorted(SOURCE)]
    else:
        from benchmark_data import load_dataset
        train, _, test, test_labels = load_dataset(dataset, args.cache)
        filenames = ("usps.bz2","usps.t.bz2") if dataset == "usps" else (
            "train-images-idx3-ubyte.gz","train-labels-idx1-ubyte.gz",
            "t10k-images-idx3-ubyte.gz","t10k-labels-idx1-ubyte.gz")
        files = [args.cache/name for name in filenames]
    if not files:
        raise FileNotFoundError(f"No original dataset files available to checksum for {dataset}")
    cdir = (args.kmnist_checkpoints or args.checkpoints) if dataset == "kmnist" else args.checkpoints
    ckpts = [cdir / f"{dataset}_clean_s{seed}.pt" for seed in SEEDS]
    models = [load_checkpoint(p,device=args.device) for p in ckpts]
    def classify(x):
        return torch_classify(x, models, args.device)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(limits=3):
        archive = predict_all(train, test, classify)
    archive["label"] = test_labels[archive["test_id"]].astype(np.uint8)
    hashes = {p.name:digest(p) for p in files + ckpts}
    archive["sha256_json"] = np.array(json.dumps(hashes, sort_keys=True))
    dest = args.output / f"stage2_{dataset}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **archive)
    os.replace(tmp, dest)
    print(f"Saved {dest} ({len(archive['test_id'])} evaluated images)")


def self_test():
    # Deliberate ties check both the original rank and the use of absolute distance.
    np.testing.assert_array_equal(nearest_indices(np.array([1.,-1.,1.,2.]), np.array([0.]), 2), [[0,1]])
    np.testing.assert_allclose(focus(np.full((2,8,8),0.5)), 0)
    rng = np.random.default_rng(777)
    train = rng.random((130,8,8),dtype=np.float32)
    test = rng.random((528,8,8),dtype=np.float32)
    def classifier(x):
        preds = (10*x[:,:2,:5].mean(axis=(1,2))).astype(np.uint8)
        return np.stack([preds, (preds+1)%10, (preds+2)%10])
    result = predict_all(train,test,classifier)
    for condition in ("mixed","homogeneous"):
        cw=result[f"{condition}__calibration_width"]
        ew=result[f"{condition}__evaluation_width"]
        refs=views(test[result["calibration_id"]],cw)
        evaluated=views(test[result["test_id"]],ew)
        s=power(train,"dct")
        near=result[f"{condition}__neighbor_calibration_rank"]
        slow=np.concatenate([correct(x[None],"dct",calibrated_gain(s,power(refs[idx],"dct"),noise_variance(8)))
                             for x,idx in zip(evaluated,near)])
        np.testing.assert_array_equal(result[f"{condition}__pred_local64"],classifier(slow))
        np.testing.assert_allclose(local_correct(s,refs,evaluated,near), slow, atol=2e-6, rtol=0)
        np.testing.assert_array_equal(result[f"{condition}__neighbor_width_counts"].sum(axis=1), NEIGHBORS)
    print("Toy split, balanced assignment, neighbor ties and direct per-query refits passed.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("self-test","evaluate","report","gallery"))
    parser.add_argument("--datasets", nargs="+", choices=DATA, default=DATA)
    parser.add_argument("--cache", type=Path, default=ROOT/"cache")
    parser.add_argument("--kmnist-cache", type=Path, help="Parent directory of kmnist/ cache")
    parser.add_argument("--checkpoints", type=Path, default=ROOT/"runs"/"checkpoints")
    parser.add_argument("--kmnist-checkpoints", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"results")
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    args=parser.parse_args()
    if args.action=="self-test":
        self_test()
        return
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action=="evaluate":
        for dataset in args.datasets:
            run_dataset(dataset,args)
    elif args.action=="report":
        from local_report import report
        report(args.output,args.datasets)
    else:
        from local_gallery import gallery
        with threadpool_limits(limits=3):
            gallery(args.output,args.kmnist_cache)


if __name__ == "__main__":
    main()
