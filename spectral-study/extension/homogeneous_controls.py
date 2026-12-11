"""Exploratory matched-size controls for homogeneous reflected 15%-width, 8-bit blur.

The first 64 calibration ranks are the designated fixed-subset comparator. Report
all eight consecutive, nonoverlapping 64-row blocks of the frozen 512-image pool.
The block range is descriptive and conditions on this partition.
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import classify
from local_calibration import DATA, SEEDS, split
from neural_training import load_checkpoint
from spectral import calibrated_gain, correct, noise_variance, observe, power


def evaluate(dataset, args):
    if dataset == "kmnist":
        from kmnist_data import load_dataset
        train, _, test, labels = load_dataset(args.kmnist_cache)
    else:
        from benchmark_data import load_dataset
        train, _, test, labels = load_dataset(dataset,args.cache)
    ref_file = args.references / f"stage2_{dataset}.npz"
    with np.load(ref_file,allow_pickle=False) as ref:
        cal, ids = split(len(test))
        np.testing.assert_array_equal(cal,ref["calibration_id"])
        np.testing.assert_array_equal(ids,ref["test_id"])
        np.testing.assert_array_equal(labels[ids],ref["label"])
        np.testing.assert_array_equal(SEEDS,ref["seeds"])
        known_global = ref["homogeneous__pred_global512"]
        known_local = ref["homogeneous__pred_local64"]
    source = power(train,"dct")
    del train
    calibration = observe(test[cal],.15,8,"reflect")
    queries = observe(test[ids],.15,8,"reflect")
    del test
    models = [load_checkpoint(args.checkpoints/f"{dataset}_clean_s{seed}.pt",device=args.device)
              for seed in SEEDS]

    def predict(images):
        g = calibrated_gain(source,power(images,"dct"),noise_variance(8))
        return classify(correct(queries,"dct",g),models,args.device)

    # Reproduce the frozen 512-image result to check corruption and model identity.
    np.testing.assert_array_equal(predict(calibration),known_global)
    ranks = np.arange(len(cal)).reshape(8,64)
    preds = np.stack([predict(calibration[block]) for block in ranks])
    dest = args.output / f"homogeneous_blocks_{dataset}.npz"
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(temp, test_id=ids, calibration_id=cal, seeds=np.array(SEEDS),
                        block_calibration_ranks=ranks, label=labels[ids].astype(np.uint8),
                        pred_blocks=preds, pred_global512=known_global, pred_local64=known_local,
                        stage2_sha256=np.array(hashlib.sha256(ref_file.read_bytes()).hexdigest()))
    os.replace(temp,dest)
    return summarize(dataset,dest)


def summarize(dataset,path):
    with np.load(path,allow_pickle=False) as archive:
        y = archive["label"]
        preds = archive["pred_blocks"]
        np.testing.assert_equal(preds.shape,(8,3,len(y)))
        block_accuracies = 100 * (preds == y).mean(axis=(1,2))
        global_acc = 100 * (archive["pred_global512"] == y).mean()
        local_acc = 100 * (archive["pred_local64"] == y).mean()
        details = []
        for i, pred in enumerate(preds):
            for seed, row in zip(SEEDS,pred):
                n_correct = int((row==y).sum())
                details.append(dict(dataset=dataset,block=i+1,first_calibration_rank=64*i,
                                    last_calibration_rank=64*i+63,seed=seed,n_test=len(y),
                                    n_correct=n_correct,accuracy_pct=100*n_correct/len(y)))
        summary = dict(dataset=dataset,n_test=len(y),first64_pct=block_accuracies[0],
                       block_mean_pct=block_accuracies.mean(),block_min_pct=block_accuracies.min(),
                       block_max_pct=block_accuracies.max(),local64_pct=local_acc,global512_pct=global_acc,
                       local_minus_block_mean_pp=local_acc-block_accuracies.mean(),
                       local_minus_block_min_pp=local_acc-block_accuracies.min())
    return details,summary


def save_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0].keys())
        out.writeheader()
        for row in rows:
            out.writerow({k:f"{v:.8f}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=ROOT/"cache")
    p.add_argument("--kmnist-cache",type=Path)
    p.add_argument("--checkpoints",type=Path,default=ROOT/"runs"/"checkpoints")
    results = Path(__file__).resolve().parent/"results"
    p.add_argument("--references",type=Path,default=results)
    p.add_argument("--output",type=Path,default=results)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--summary-only",action="store_true")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    details, summaries = [], []
    with threadpool_limits(limits=3):
        for ds in DATA:
            if args.summary_only:
                rows, summary = summarize(ds,args.output/f"homogeneous_blocks_{ds}.npz")
            else:
                rows, summary = evaluate(ds,args)
            details.extend(rows)
            summaries.append(summary)
            print(ds, {k:round(float(v),3) for k,v in summary.items() if k not in ("dataset","n_test")},flush=True)
    save_csv(args.output/"homogeneous_blocks_seeds.csv",details)
    save_csv(args.output/"homogeneous_blocks_summary.csv",summaries)


if __name__=="__main__":
    main()
