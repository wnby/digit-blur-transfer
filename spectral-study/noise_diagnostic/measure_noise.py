"""Training-only check of quantization residual spectra and image restoration."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_prep.benchmark_data import load_training_split
from spectral import CAP, calibrated_gain, correct, known_gain, noise_variance, observe, plain_gain, power, response


def radial_masks(side):
    k = np.arange(side)
    radius = np.hypot(k[:, None], k[None, :]) / (np.sqrt(2.0) * (side - 1))
    return {"low": radius < 1 / 3, "mid": (radius >= 1 / 3) & (radius < 2 / 3),
            "high": radius >= 2 / 3}


def diagnostics(dataset, cache):
    x, _ = load_training_split(dataset, cache)
    order = np.random.default_rng(741).permutation(len(x))
    calibration, clean_test = x[order[:512]], x[order[512:1536]]
    source = power(x[order[1536:]], "dct")
    rho = 0.15
    side = x.shape[1]
    masks = radial_masks(side)
    float_blur = observe(clean_test, rho, None)
    h = response(side, rho, "reflect")
    spectra, restoration = [], []
    for bits in (8, 4):
        variance = noise_variance(bits)
        observed = observe(clean_test, rho, bits)
        residual = observed.astype(np.float64) - float_blur.astype(np.float64)
        noise = power(residual, "dct")
        # Parseval equality checks normalization and per-sample aggregation.
        np.testing.assert_allclose(noise.mean(), np.mean(residual ** 2), rtol=1e-12)
        for band, mask in dict(masks, all=np.ones((side, side), bool)).items():
            empirical = noise[mask].mean()
            spectra.append(dict(dataset=dataset, bits=bits, band=band, modes=int(mask.sum()),
                                noise_power=empirical, nominal_variance=variance,
                                ratio_to_nominal=empirical / variance))
        target = power(observe(calibration, rho, bits), "dct")
        weights = {"raw": np.ones_like(h), "plain_dct": plain_gain(source, target),
                   "noise_dct": calibrated_gain(source, target, variance),
                   "known_wiener": known_gain(source, h, variance)}
        for name, weight in weights.items():
            result = observed if name == "raw" else correct(observed, "dct", weight)
            mse = np.mean((result.astype(np.float64) - clean_test.astype(np.float64)) ** 2)
            restoration.append(dict(dataset=dataset, bits=bits, method=name, pixel_rmse=np.sqrt(mse),
                                    zero_gain_modes=int((weight == 0).sum()),
                                    capped_gain_modes=int((weight == CAP).sum()), total_modes=weight.size))
    return spectra, restoration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    full_spectra, full_restoration = [], []
    for dataset in ("mnist", "usps"):
        spectra, restoration = diagnostics(dataset, args.cache)
        full_spectra.extend(spectra)
        full_restoration.extend(restoration)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("noise_power.csv", full_spectra), ("restoration.csv", full_restoration)):
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
