"""Train the three fixed convolutional baselines on official training data only."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.fft import dctn, idctn
import torch
from torch import nn
from torch.nn import functional as F


LEVELS = (0.0, 0.05, 0.10, 0.15, 0.20)
SEEDS = (17, 29, 43)
EPOCHS = {"mnist": 8, "usps": 16}
BATCH_SIZE = 256


def heat_views(x, rho, *, quantize=True):
    """Apply Neumann heat blur to [N,H,W] arrays; optionally round to an 8-bit grid."""
    if x.ndim != 3 or x.shape[1] != x.shape[2] or rho < 0:
        raise ValueError("Expected square NHW images and a nonnegative relative blur")
    output = np.empty_like(x, dtype=np.float32)
    side = x.shape[1]
    frequency = np.sin(np.pi * np.arange(side) / (2 * side)) ** 2
    response = np.exp(-2 * (rho * side) ** 2 * (frequency[:, None] + frequency[None, :]))
    for start in range(0, len(x), 512):
        end = min(start + 512, len(x))
        chunk = np.asarray(x[start:end], dtype=np.float64)
        if rho:
            spectral = dctn(chunk, axes=(-2, -1), type=2, norm="ortho")
            chunk = idctn(spectral * response, axes=(-2, -1), type=2, norm="ortho")
        chunk = np.clip(chunk, 0, 1)
        if quantize:
            chunk = np.rint(255 * chunk) / 255
        output[start:end] = chunk
    return output


class DigitCNN(nn.Module):
    """Two convolution/max-pool blocks and a shared four-by-four spatial head."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(48 * 4 * 4, 96), nn.ReLU(),
                                        nn.Linear(96, 10))
        # Native adaptive_avg_pool2d has a nondeterministic CUDA backward.
        # A linear map along each axis implements the identical bin boundaries.
        reduction = torch.zeros(4, 7)
        for i in range(4):
            start = i * 7 // 4
            end = ((i + 1) * 7 + 3) // 4
            reduction[i, start:end] = 1 / (end - start)
        self.register_buffer("pool7", reduction, persistent=False)

    def forward(self, images):
        features = self.features(images)
        if features.shape[-2:] == (7, 7):
            features = F.linear(features, self.pool7)
            features = F.linear(features.transpose(-2, -1), self.pool7).transpose(-2, -1)
        elif features.shape[-2:] != (4, 4):
            raise ValueError("This classifier supports 16-by-16 and 28-by-28 inputs.")
        return self.classifier(features)


def load_checkpoint(path, device="cpu"):
    """Load a fixed DigitCNN in evaluation mode; takes float32 NCHW images."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DigitCNN()
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def _one_run(views, y, dataset, arm, seed, checkpoint_dir, device):
    ckpt = checkpoint_dir / f"{dataset}_{arm}_s{seed}.pt"
    log_path = ckpt.with_suffix(".csv")
    if ckpt.exists() and log_path.exists():
        print(f"Already complete: {ckpt.name}", flush=True)
        return
    torch.manual_seed(seed)
    model = DigitCNN().to(device)
    initial = hashlib.sha256()
    for tensor in model.state_dict().values():
        initial.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = EPOCHS[dataset]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - 1, eta_min=1e-4)
    # Separate streams ensure uniform severity draws cannot change minibatch order.
    order_generator = torch.Generator(device="cpu").manual_seed(seed)
    level_generator = torch.Generator(device="cpu").manual_seed(seed + 100_000)
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        lr = optimizer.param_groups[0]["lr"]
        order = torch.randperm(len(y), generator=order_generator).to(device)
        if arm == "pooled":
            levels = torch.randint(len(LEVELS), (len(y),), generator=level_generator).to(device)
        total_loss = torch.zeros((), device=device)
        total_correct = torch.zeros((), dtype=torch.long, device=device)
        model.train()
        for indices in order.split(BATCH_SIZE):
            if arm == "clean":
                x_batch = views["clean"][indices]
            elif arm == "matched":
                x_batch = views["matched"][indices].float().div_(255)
            else:
                x_batch = views["pooled"][levels[indices], indices].float().div_(255)
            logits = model(x_batch.unsqueeze(1))
            targets = y[indices]
            loss = F.cross_entropy(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(indices)
            total_correct += (logits.detach().argmax(1) == targets).sum()
        if epoch + 1 < epochs:
            scheduler.step()
        history.append((epoch + 1, lr, total_loss.item() / len(y), total_correct.item() / len(y)))
        print(f"{dataset} {arm} s{seed} epoch {epoch+1}/{epochs}: loss={history[-1][2]:.5f}",
              flush=True)
    metadata = {"dataset": dataset, "arm": arm, "seed": seed, "epochs": epochs, "batch_size": BATCH_SIZE,
                "initial_weights_sha256": initial.hexdigest(), "elapsed_seconds": time.perf_counter() - started}
    tmp = ckpt.with_suffix(".tmp")
    torch.save({"state_dict": model.cpu().state_dict(), "config": metadata}, tmp)
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "learning_rate", "train_loss", "train_accuracy"))
        writer.writerows(history)
    os.replace(tmp, ckpt)
    print(f"Checkpoint ready: {ckpt.name} ({metadata['elapsed_seconds']:.1f}s)", flush=True)


def _training_views(x, arms, device):
    views = {}
    if "clean" in arms:
        views["clean"] = torch.from_numpy(x).to(device)
    if "pooled" in arms:
        pool = torch.empty((len(LEVELS), *x.shape), dtype=torch.uint8, device=device)
        for i, rho in enumerate(LEVELS):
            blurred = np.rint(255 * heat_views(x, rho)).astype(np.uint8)
            pool[i].copy_(torch.from_numpy(blurred))
        views["pooled"] = pool
        views["matched"] = pool[LEVELS.index(0.15)]
    elif "matched" in arms:
        blurred = np.rint(255 * heat_views(x, 0.15)).astype(np.uint8)
        views["matched"] = torch.from_numpy(blurred).to(device)
    return views


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=root / "cache")
    parser.add_argument("--data-module-dir", type=Path, default=root / "data_prep")
    parser.add_argument("--checkpoint-dir", type=Path, default=root / "runs" / "checkpoints")
    parser.add_argument("--datasets", nargs="+", choices=tuple(EPOCHS), default=["mnist", "usps"])
    parser.add_argument("--arms", nargs="+", choices=["clean", "pooled", "matched"],
                        default=["clean", "pooled", "matched"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(args.data_module_dir))
    from benchmark_data import load_training_split

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version(), "torch": str(torch.__version__),
                "numpy": np.__version__, "scipy": scipy.__version__, "device": str(device),
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "trainable_parameter_count": sum(p.numel() for p in DigitCNN().parameters())}
    (args.checkpoint_dir / "training_environment.json").write_text(json.dumps(versions, indent=2) + "\n")
    for dataset in args.datasets:
        x, labels = load_training_split(dataset, args.cache)
        y = torch.from_numpy(labels).to(device)
        views = _training_views(x, args.arms, device)
        for seed in args.seeds:
            for arm in args.arms:
                _one_run(views, y, dataset, arm, seed, args.checkpoint_dir, device)
        del views, x, y


if __name__ == "__main__":
    main()
