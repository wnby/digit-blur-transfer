"""Read original OptDigits bitmaps and verify that they reproduce the UCI features.

Requires NumPy and either a gzip executable with Unix-compress support or unlzw3.
The input is the standard public UCI archive; no extracted file paths are used.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import which
from subprocess import run
from zipfile import ZipFile

import numpy as np


UCI_ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
ARCHIVE_SHA256 = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
PART_SIZES = {"tra": 1934, "cv": 946, "wdep": 943, "windep": 1797}


def _decompress(data):
    gzip = which("gzip")
    if gzip:
        return run([gzip, "-cd"], input=data, capture_output=True, check=True).stdout
    try:
        from unlzw3 import unlzw
    except ImportError as exc:
        raise RuntimeError("Install gzip or the Python package unlzw3 to unpack .Z members.") from exc
    return bytes(unlzw(data))


def _read_partition(archive, part):
    lines = _decompress(archive.read(f"optdigits-orig.{part}.Z")).splitlines()
    row_count = PART_SIZES[part]
    if f"ntot = {row_count}".encode("ascii") not in lines[:21]:
        raise ValueError(f"Unexpected record count in {part} header")
    records = lines[21:]
    if len(records) != 33 * row_count:
        raise ValueError(f"Unexpected record schema in {part}")
    label_lines = records[32::33]
    if any(line not in {f" {i}".encode("ascii") for i in range(10)} for line in label_lines):
        raise ValueError(f"Unexpected class label or extra field in {part}")
    bitmap_lines = [line for i, line in enumerate(records) if i % 33 != 32]
    if any(len(line) != 32 for line in bitmap_lines):
        raise ValueError(f"Unexpected bitmap width in {part}")
    pixels = np.frombuffer(b"".join(bitmap_lines), dtype=np.uint8) - ord("0")
    if pixels.max() > 1:
        raise ValueError(f"Nonbinary pixel in {part}")
    return pixels.reshape(row_count, 32, 32), np.array(label_lines, dtype=np.int64)


def block_counts(bitmaps):
    """Sum foreground pixels in the official non-overlapping 4 × 4 blocks."""
    return bitmaps.reshape(-1, 8, 4, 8, 4).sum(axis=(2, 4))


def load_original(archive_path):
    """Return uint8 32×32 grayscale bitmaps in the exact official train/test order."""
    contents = Path(archive_path).read_bytes()
    if sha256(contents).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("OptDigits archive SHA-256 does not match the reference")
    with ZipFile(BytesIO(contents)) as archive:
        train_parts = [_read_partition(archive, p) for p in ("tra", "cv", "wdep")]
        x_train, y_train = [np.concatenate(arrays) for arrays in zip(*train_parts)]
        x_test, y_test = _read_partition(archive, "windep")
        for name, images, labels in (("tra", x_train, y_train), ("tes", x_test, y_test)):
            processed = np.loadtxt(BytesIO(archive.read(f"optdigits.{name}")), delimiter=",", dtype=np.uint8)
            np.testing.assert_array_equal(labels, processed[:, -1])
            np.testing.assert_array_equal(block_counts(images).reshape(-1, 64), processed[:, :-1])
    return x_train, y_train, x_test, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the original UCI zip archive")
    args = parser.parse_args()
    x_train, _, x_test, _ = load_original(args.archive)
    for name, images in (("train", x_train), ("test", x_test)):
        grid = block_counts(images).reshape(-1, 64)
        unique = np.unique(grid, axis=0).shape[0]
        print(f"{name}: {len(grid)} rows matched in order, {len(grid) - unique} duplicate grids")
    print("Every original record contains 32 binary rows and one digit label; no writer ID field.")
