"""Evaluate frozen models with disjoint unlabeled calibration and evaluation rows."""
import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data_prep"))
sys.path.insert(0, str(ROOT / "train_component"))
from benchmark_data import load_dataset
from neural_training import load_checkpoint
from spectral import observe, power, response, noise_variance, plain_gain, calibrated_gain, known_gain, correct

WIDTHS = (0, 5, 10, 15, 20)
PRECISIONS = {"f32": None, "q8": 8, "q4": 4}
SEEDS = (17, 29, 43)


@torch.inference_mode()
def classify(images, models, device):
    predicted = [[] for model in models]
    for start in range(0, len(images), 256):
        batch = torch.from_numpy(images[start:start+256, None]).to(device)
        for output, model in zip(predicted, models):
            output.append(model(batch).argmax(1).cpu().numpy().astype(np.uint8))
    return np.stack([np.concatenate(output) for output in predicted])


def evaluate(dataset, cache, checkpoints, output, device):
    train, train_labels, test, labels = load_dataset(dataset, cache)
    rng = np.random.default_rng(20261212)
    order = rng.permutation(len(test))
    cal, ids = order[:512], order[512:]
    archive = dict(test_id=ids, calibration_id=cal, label=labels[ids].astype(np.uint8), seeds=np.array(SEEDS))
    source = {b: power(train, b) for b in ("dct", "fft", "pixel")}
    with threadpool_limits(limits=3):
        logistic = LogisticRegression(C=1, solver="lbfgs", max_iter=1000, tol=1e-4)
        logistic.fit(train.reshape(len(train), -1), train_labels)
    del train, train_labels
    models = {arm: [load_checkpoint(checkpoints/f"{dataset}_{arm}_s{seed}.pt", device=device)
                    for seed in SEEDS] for arm in ("clean", "pooled", "matched")}
    cases = [("reflect", w, p) for w, p in itertools.product(WIDTHS, PRECISIONS)]
    cases.append(("periodic", 15, "q8"))
    for boundary, width, precision in cases:
        bits = PRECISIONS[precision]
        rho = width / 100
        basis = "dct" if boundary == "reflect" else "fft"
        primary = (boundary, width, precision) == ("reflect", 15, "q8")
        cn = f"pred__{boundary}__r{width:02d}__{precision}__"
        blurred = observe(test, rho, bits, boundary)
        calibration, target = blurred[cal], blurred[ids]
        del blurred
        moments = {b: power(calibration, b) for b in source}
        variance = noise_variance(bits)
        archive[cn+"raw"] = classify(target, models["clean"], device)
        archive[cn+"pooled"] = classify(target, models["pooled"], device)
        archive[cn+"matched"] = classify(target, models["matched"], device)
        transforms = {}
        for b in source:
            transforms[b] = (b, plain_gain(source[b], moments[b]))
            if b != "pixel":
                transforms[b+"_noise"] = (b, calibrated_gain(source[b], moments[b], variance))
        h = response(test.shape[-1], rho, boundary)
        transforms["known"] = (basis, known_gain(source[basis], h, variance))
        if primary:
            archive[cn+"log_raw"] = logistic.predict(target.reshape(len(target),-1))[None].astype(np.uint8)
            for n in (32, 128):
                transforms[f"dct_n{n}"] = ("dct", calibrated_gain(source["dct"], power(calibration[:n], "dct"), variance))
            mixed = np.empty_like(calibration)
            for i, r in enumerate(WIDTHS):
                mixed[i::len(WIDTHS)] = observe(test[cal[i::len(WIDTHS)]], r/100, bits)
            transforms["dct_mixed"] = ("dct", calibrated_gain(source["dct"], power(mixed, "dct"), variance))
        for method, (b, gain) in transforms.items():
            restored = correct(target, b, gain)
            archive[cn+method] = classify(restored, models["clean"], device)
            if primary and method == "dct_noise":
                archive[cn+"log_dct_noise"] = logistic.predict(restored.reshape(len(target),-1))[None].astype(np.uint8)
        print(dataset, boundary, width, precision, "complete", flush=True)
    output.mkdir(exist_ok=True, parents=True)
    tmp = output/(dataset+".tmp.npz")
    np.savez_compressed(tmp, **archive)
    os.replace(tmp, output/(dataset+".npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", choices=["usps","mnist"], nargs="+", default=["usps","mnist"])
    parser.add_argument("--cache", type=Path, default=ROOT/"cache")
    parser.add_argument("--checkpoints", type=Path, default=ROOT/"runs"/"checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT/"runs")
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in args.datasets:
        evaluate(name,args.cache,args.checkpoints,args.output,args.device)


if __name__ == "__main__":
    main()
