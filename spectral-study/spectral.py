"""Orthogonal-domain calibration using unpaired training and target moments."""
import numpy as np
from scipy import fft

AXES = (-2, -1)
CAP = 64.0
EPS = 1e-12


def response(side, rho, boundary):
    if boundary not in ("reflect", "periodic"):
        raise ValueError(f"Unknown boundary {boundary}")
    denominator = 2 * side if boundary == "reflect" else side
    term = np.sin(np.pi * np.arange(side) / denominator) ** 2
    return np.exp(-2 * (side * rho) ** 2 * (term[:, None] + term[None, :]))


def forward(x, basis):
    if basis == "pixel":
        return x
    if basis == "dct":
        return fft.dctn(x, type=2, axes=AXES, norm="ortho")
    if basis == "fft":
        return fft.fft2(x, axes=AXES, norm="ortho")
    raise ValueError(basis)


def inverse(z, basis):
    if basis == "pixel":
        return z
    if basis == "dct":
        return fft.idctn(z, type=2, axes=AXES, norm="ortho")
    if basis == "fft":
        return fft.ifft2(z, axes=AXES, norm="ortho").real
    raise ValueError(basis)


def observe(images, rho, bits, boundary="reflect"):
    basis = "dct" if boundary == "reflect" else "fft"
    h = response(images.shape[-1], rho, boundary)
    views = np.empty_like(images, dtype=np.float32)
    for start in range(0, len(images), 512):
        x = images[start:start+512].astype(np.float64)
        y = inverse(forward(x, basis) * h, basis) if rho else x
        y = np.clip(y, 0, 1)
        if bits:
            levels = 2**bits - 1
            y = np.rint(y * levels) / levels
        views[start:start+512] = y
    return views


def power(images, basis):
    total = np.zeros(images.shape[1:], dtype=np.float64)
    for start in range(0, len(images), 512):
        z = forward(images[start:start+512].astype(np.float64), basis)
        total += np.sum(np.abs(z) ** 2, axis=0)
    return total / len(images)


def noise_variance(bits):
    return 0 if bits is None else 1 / (12 * (2**bits - 1)**2)


def calibrated_gain(source, target, v=0):
    return np.minimum(np.sqrt(source * np.maximum(target - v, 0)) / np.maximum(target, EPS), CAP)


def plain_gain(source, target):
    return np.minimum(np.sqrt(source / np.maximum(target, EPS)), CAP)


def known_gain(source, h, v):
    return np.minimum(h * source / (h**2 * source + v + EPS), CAP)


def correct(images, basis, weights):
    result = np.empty_like(images, dtype=np.float32)
    for start in range(0, len(images), 512):
        x = images[start:start+512].astype(np.float64)
        result[start:start+512] = np.clip(inverse(forward(x, basis) * weights, basis), 0, 1)
    return result
