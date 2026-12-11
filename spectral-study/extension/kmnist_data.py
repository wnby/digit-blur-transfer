"""Load the checksum-pinned native Kuzushiji-MNIST splits without reordering rows."""

import gzip
import hashlib
import os
import struct
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np


BASE = "https://codh.rois.ac.jp/kmnist/dataset/kmnist/"
DEFAULT_CACHE = Path(__file__).resolve().parent / "cache"
# SHA-256 and size from TensorFlow Datasets; MD5 cross-checked with torchvision.
SOURCE = {
    "train-images-idx3-ubyte.gz": (18165135, "51467d22d8cc72929e2a028a0428f2086b092bb31cfb79c69cc0a90ce135fde4", "bdb82020997e1d708af4cf47b453dcf7"),
    "train-labels-idx1-ubyte.gz": (29497, "e38f9ebcd0f3ebcdec7fc8eabdcdaef93bb0df8ea12bee65224341c8183d8e17", "e144d726b3acfaa3e44228e80efcd344"),
    "t10k-images-idx3-ubyte.gz": (3041136, "edd7a857845ad6bb1d0ba43fe7e794d164fe2dce499a1694695a792adfac43c5", "5c965bf0a639b31b8f53240b1b52f4d7"),
    "t10k-labels-idx1-ubyte.gz": (5120, "20bb9a0ef54c7db3efc55a92eef5582c109615df22683c380526788f98e42a1c", "7320c461ea6c1c855c0b718fb2a4b134"),
}


def _source_file(cache_dir, name):
    size, pinned, md5 = SOURCE[name]
    # The filenames also occur in MNIST; keep a mandatory dataset subdirectory.
    directory = Path(cache_dir if cache_dir is not None else DEFAULT_CACHE) / "kmnist"
    path = directory / name
    def valid(contents):
        return (len(contents) == size and hashlib.sha256(contents).hexdigest() == pinned
                and hashlib.md5(contents).hexdigest() == md5)
    if path.is_file() and path.stat().st_size == size and valid(path.read_bytes()):
        return path
    with urlopen(BASE + name, timeout=90) as src:
        contents = src.read(size + 1)
    if not valid(contents):
        raise ValueError(f"KMNIST source checksum mismatch: {name}")
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
        temp.write(contents)
        tmp_path = Path(temp.name)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def load_split(cache_dir=None, split="train"):
    """Return (NHW float32 normalized ink, int64 labels) for a single official split."""
    if split not in ("train", "test"):
        raise ValueError("KMNIST split should be 'train' or 'test'.")
    name, count = ("train", 60000) if split == "train" else ("t10k", 10000)
    with gzip.open(_source_file(cache_dir, f"{name}-images-idx3-ubyte.gz"), "rb") as file:
        if struct.unpack(">4I", file.read(16)) != (2051, count, 28, 28):
            raise ValueError("Unexpected KMNIST image header")
        x = np.frombuffer(file.read(), dtype=np.uint8).reshape(count, 28, 28).astype(np.float32)
    x /= 255.0
    with gzip.open(_source_file(cache_dir, f"{name}-labels-idx1-ubyte.gz"), "rb") as file:
        if struct.unpack(">2I", file.read(8)) != (2049, count):
            raise ValueError("Unexpected KMNIST label header")
        y = np.frombuffer(file.read(), dtype=np.uint8).reshape(count).astype(np.int64)
    return x, y


def load_dataset(cache_dir=None):
    return load_split(cache_dir, "train") + load_split(cache_dir, "test")
