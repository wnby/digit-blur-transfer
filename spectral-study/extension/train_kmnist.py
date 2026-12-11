"""Fit exactly the clean fixed-budget CNN on the official KMNIST training split."""
import argparse
import os
import sys
from pathlib import Path

import torch

from kmnist_data import DEFAULT_CACHE, load_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train_component"))
from neural_training import EPOCHS, SEEDS, _one_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "runs" / "checkpoints")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    x, labels = load_split(args.cache, "train")
    device = torch.device(args.device)
    views = {"clean": torch.from_numpy(x).to(device)}
    y = torch.from_numpy(labels).to(device)
    EPOCHS["kmnist"] = EPOCHS["mnist"]
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        _one_run(views, y, "kmnist", "clean", seed, args.checkpoint_dir, device)


if __name__ == "__main__":
    main()
