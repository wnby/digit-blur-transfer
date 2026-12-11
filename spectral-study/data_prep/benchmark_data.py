"""Load official digit recognition splits in source row order, with verified bytes."""

import gzip
import hashlib
import os
import struct
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.datasets import load_svmlight_file


MNIST = "https://storage.googleapis.com/cvdf-datasets/mnist/"
USPS = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/"
OPTDIGITS = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/"

# The hash covers the original downloaded file (compressed for MNIST and USPS).
SOURCES = {
    "train-images-idx3-ubyte.gz": (MNIST, 9912422, "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"),
    "train-labels-idx1-ubyte.gz": (MNIST, 28881, "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"),
    "t10k-images-idx3-ubyte.gz": (MNIST, 1648877, "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    "t10k-labels-idx1-ubyte.gz": (MNIST, 4542, "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
    "usps.bz2": (USPS, 6579383, "3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f"),
    "usps.t.bz2": (USPS, 1831726, "a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e"),
    "optdigits.tra": (OPTDIGITS, 563639, "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"),
    "optdigits.tes": (OPTDIGITS, 264712, "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"),
}


def _verified_file(cache, name):
    base, size, checksum = SOURCES[name]
    target = cache / name
    if target.is_file() and target.stat().st_size == size:
        if hashlib.sha256(target.read_bytes()).hexdigest() == checksum:
            return target
    with urlopen(base + name, timeout=75) as response:
        contents = response.read(size + 1)
    if len(contents) != size or hashlib.sha256(contents).hexdigest() != checksum:
        raise ValueError(f"Source bytes for {name} differ from the pinned dataset")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
        temp_name = Path(temp.name)
        temp.write(contents)
    try:
        os.replace(temp_name, target)
    finally:
        temp_name.unlink(missing_ok=True)
    return target


def _mnist(cache, split, count):
    image_data = _verified_file(cache, f"{split}-images-idx3-ubyte.gz")
    label_data = _verified_file(cache, f"{split}-labels-idx1-ubyte.gz")
    with gzip.open(image_data, "rb") as file:
        if struct.unpack(">4I", file.read(16)) != (2051, count, 28, 28):
            raise ValueError(f"Unexpected image header in {image_data.name}")
        x = np.frombuffer(file.read(), dtype=np.uint8).reshape(count, 28, 28).astype(np.float32)
    with gzip.open(label_data, "rb") as file:
        if struct.unpack(">2I", file.read(8)) != (2049, count):
            raise ValueError(f"Unexpected label header in {label_data.name}")
        y = np.frombuffer(file.read(), dtype=np.uint8).reshape(count).astype(np.int64)
    x /= 255
    return x, y


def _usps(cache, filename, count):
    path = _verified_file(cache, filename)
    features, labels = load_svmlight_file(str(path), n_features=256, zero_based=False, dtype=np.float32)
    x = features.toarray().reshape(count, 16, 16)
    x += 1
    x *= 0.5
    return x, labels.astype(np.int64) - 1


def _optdigits(cache, filename, count):
    rows = np.loadtxt(_verified_file(cache, filename), delimiter=",", dtype=np.uint8)
    x = rows[:, :64].reshape(count, 8, 8).astype(np.float32)
    x /= 16
    return x, rows[:, 64].astype(np.int64)


def load_training_split(name, cache_dir):
    """Load only official training rows, opening no files from the held-out split."""
    cache = Path(cache_dir)
    if name == "mnist":
        return _mnist(cache, "train", 60000)
    if name == "usps":
        return _usps(cache, "usps.bz2", 7291)
    if name == "optdigits":
        return _optdigits(cache, "optdigits.tra", 3823)
    raise ValueError(f"Unknown dataset {name!r}. Choose mnist, usps or optdigits.")


def load_dataset(name, cache_dir):
    """Return (x_train, y_train, x_test, y_test), NHW float32 ink in [0,1] and int64 labels."""
    cache = Path(cache_dir)
    train = load_training_split(name, cache)
    if name == "mnist":
        test = _mnist(cache, "t10k", 10000)
    elif name == "usps":
        test = _usps(cache, "usps.t.bz2", 2007)
    else:
        test = _optdigits(cache, "optdigits.tes", 1797)
    return train + test
