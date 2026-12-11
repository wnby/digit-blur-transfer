"""Repeat all three training arms with four times the original epoch budget."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train_component"))
sys.path.insert(0, str(ROOT / "data_prep"))
import neural_training as training
from benchmark_data import load_dataset
from spectral import observe, power, calibrated_gain, correct, noise_variance

EXTENDED = {"mnist":32, "usps":64}
ARMS = ("clean","pooled","matched")
SEEDS = (17,29,43)
KEYS = ("raw","dct_noise","pooled","matched")


def train(cache, checkpoints, device):
    original = training.EPOCHS
    original_argv = sys.argv
    try:
        assert all(EXTENDED[d] == 4*original[d] for d in EXTENDED)
        training.EPOCHS = EXTENDED.copy()
        sys.argv = ["neural_training.py","--cache",str(cache),"--checkpoint-dir",str(checkpoints),
                    "--device",device,"--datasets","usps","mnist"]
        training.main()
    finally:
        training.EPOCHS = original
        sys.argv = original_argv


@torch.inference_mode()
def predict(net, x, device):
    chunks = []
    for start in range(0, len(x), 256):
        data = torch.from_numpy(x[start:start+256,None]).to(device)
        chunks.append(net(data).argmax(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(chunks)


def score(name, cache, checkpoints, out, device):
    train_images, _, test_images, labels = load_dataset(name, cache)
    n_train = len(train_images)
    order = np.random.default_rng(20261212).permutation(len(test_images))
    cal, ids = order[:512], order[512:]
    obs = observe(test_images, .15, 8, "reflect")
    p = power(train_images,"dct")
    t = power(obs[cal],"dct")
    restored = correct(obs[ids],"dct",calibrated_gain(p,t,noise_variance(8)))
    del train_images, test_images
    stored = {k:[] for k in KEYS}
    stats = []
    for seed in SEEDS:
        init_hashes = set()
        for arm in ARMS:
            model_path = checkpoints / f"{name}_{arm}_s{seed}.pt"
            state = torch.load(model_path,map_location="cpu",weights_only=True)
            cfg = state["config"]
            assert (cfg["dataset"],cfg["seed"],cfg["arm"],cfg["epochs"],cfg["batch_size"]) == (
                name,seed,arm,EXTENDED[name],256)
            init_hashes.add(cfg["initial_weights_sha256"])
            model = training.DigitCNN()
            model.load_state_dict(state["state_dict"])
            model = model.to(device).eval()
            log_path = model_path.with_suffix(".csv")
            with log_path.open(newline="") as f:
                logs = list(csv.DictReader(f))
            assert len(logs) == EXTENDED[name] and float(logs[-1]["learning_rate"]) == .0001
            shutil.copyfile(log_path, out / "epochs" / log_path.name)
            for key in (("raw","dct_noise") if arm == "clean" else (arm,)):
                images = restored if key=="dct_noise" else obs[ids]
                pred = predict(model,images,device)
                stored[key].append(pred)
                hits = int(np.count_nonzero(pred == labels[ids]))
                stats.append({"dataset":name,"seed":seed,"training_arm":arm,"method":key,
                              "epochs":EXTENDED[name],"optimizer_updates":((n_train+255)//256)*EXTENDED[name],
                              "n_eval":len(ids),"correct":hits,"accuracy_pct":100*hits/len(ids)})
        assert len(init_hashes) == 1
    np.savez_compressed(out / (name+".npz"),test_id=ids,calibration_id=cal,label=labels[ids],
                        seeds=np.asarray(SEEDS), **{k:np.stack(v) for k,v in stored.items()})
    return stats


def run(args):
    if args.checkpoints.resolve() == (ROOT/"runs/checkpoints").resolve():
        raise ValueError("Use a separate checkpoint directory for the extended runs.")
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out / "epochs").mkdir(exist_ok=True)
    if not args.score_only:
        train(args.cache,args.checkpoints,args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    rows = []
    with threadpool_limits(limits=2):
        for name in EXTENDED:
            rows.extend(score(name,args.cache,args.checkpoints,args.out,args.device))
    with (args.out/"scores.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copyfile(args.checkpoints/"training_environment.json",args.out/"training_environment.json")
    for name in EXTENDED:
        summary = {k:np.mean([r["accuracy_pct"] for r in rows if r["dataset"]==name and r["method"]==k]) for k in KEYS}
        print(name, json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"cache")
    parser.add_argument("--checkpoints",type=Path,default=ROOT/"runs/long_checkpoints")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"results")
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.add_argument("--score-only", action="store_true",help="Use existing extended checkpoints.")
    run(parser.parse_args())
