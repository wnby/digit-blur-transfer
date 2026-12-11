"""Audit the fourfold budget logs and reduce both budgets' saved predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


SEEDS = (17,29,43)
METHODS = ("raw","dct_noise","pooled","matched")


def compare(root):
    out = root / "long_budget/results"
    original = root / "runs"
    extended = original / "long_checkpoints"
    with (out/"scores.csv").open(newline="") as f:
        saved = {(r["dataset"],int(r["seed"]),r["method"]):r for r in csv.DictReader(f)}
    assert len(saved) == 24
    summaries, audit = [], {}
    for name, n_train, n_test, epochs in (("mnist",60000,10000,32),("usps",7291,2007,64)):
        perm = np.random.default_rng(20261212).permutation(n_test)
        digests = {}
        with np.load(original/(name+".npz"),allow_pickle=False) as old, np.load(out/(name+".npz"),allow_pickle=False) as new:
            for key, expected in (("calibration_id",perm[:512]),("test_id",perm[512:]),("seeds",SEEDS)):
                np.testing.assert_equal(old[key], expected)
                np.testing.assert_equal(new[key], expected)
            np.testing.assert_equal(old["label"],new["label"])
            truth = new["label"]
            for method in METHODS:
                before = old["pred__reflect__r15__q8__"+method] == truth
                after = new[method] == truth
                np.testing.assert_equal(before.shape, (3,len(truth)))
                np.testing.assert_equal(after.shape, before.shape)
                for i, seed in enumerate(SEEDS):
                    line = saved[name,seed,method]
                    assert int(line["correct"]) == int(after[i].sum())
                    np.testing.assert_allclose(100*after[i].mean(), float(line["accuracy_pct"]),rtol=0,atol=1e-10)
                    assert int(line["optimizer_updates"]) == ((n_train+255)//256)*epochs
                summaries.append([name,method,len(truth),100*before.mean(),100*after.mean(),100*(after.mean()-before.mean())])
        for seed in SEEDS:
            starts = set()
            for arm in ("clean","pooled","matched"):
                basename = f"{name}_{arm}_s{seed}"
                path = extended/(basename+".pt")
                old = torch.load(original/"checkpoints"/(basename+".pt"),weights_only=True,map_location="cpu")["config"]
                new = torch.load(path,weights_only=True,map_location="cpu")["config"]
                assert (old["seed"], old["dataset"], old["arm"]) == (new["seed"],new["dataset"],new["arm"]) == (seed,name,arm)
                assert (old["epochs"]*4,old["batch_size"]) == (new["epochs"],new["batch_size"]) == (epochs,256)
                assert old["initial_weights_sha256"] == new["initial_weights_sha256"]
                starts.add(new["initial_weights_sha256"])
                digests[basename] = hashlib.sha256(path.read_bytes()).hexdigest()
                with (out/"epochs"/(basename+".csv")).open(newline="") as f:
                    rows = list(csv.DictReader(f))
                np.testing.assert_equal([int(row["epoch"]) for row in rows],np.arange(1,epochs+1))
                desired = .0001+(.001-.0001)*(1+np.cos(np.pi*np.arange(epochs)/(epochs-1)))/2
                np.testing.assert_allclose([float(row["learning_rate"]) for row in rows],desired,rtol=1e-10)
            assert len(starts) == 1
        audit[name] = {"new_checkpoints_sha256":digests,
                       "new_predictions_sha256":hashlib.sha256((out/(name+".npz")).read_bytes()).hexdigest()}
    with (out/"budget_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["dataset","method","n_test","original_accuracy_pct","extended_accuracy_pct","change_pp"])
        w.writerows(summaries)
    (out/"checksums.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print("Verified initial weights, all 18 learning-rate schedules, 24 extended accuracies, and official evaluation IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    compare(parser.parse_args().root)
