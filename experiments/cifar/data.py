"""CIFAR-100 binary data only. Never unpack a user-provided archive to disk."""

import hashlib
import tarfile
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "cifar"
ARCHIVE = CACHE / "cifar-100-binary.tar.gz"
MD5 = "03b5dce01913d631647c71ecec9e9cb8"  # Published by the University of Toronto.


def decode(data: bytes, count: int) -> tuple[np.ndarray, np.ndarray]:
    records = np.frombuffer(data, dtype=np.uint8).reshape(count, 3074)
    # Each record starts with a coarse label and then the fine label being predicted.
    return records[:, 2:].reshape(count, 3, 32, 32), records[:, 1]


def _member(archive: Path, name: str) -> bytes:
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != MD5:
            raise ValueError(f"Invalid CIFAR-100 archive: {archive}")
        source.seek(0)
        with (
            tarfile.open(fileobj=source, mode="r:gz") as bundle,
            bundle.extractfile(f"cifar-100-binary/{name}") as stream,
        ):
            return stream.read()


def load(split: str, archive: Path = ARCHIVE) -> tuple[np.ndarray, np.ndarray]:
    count = {"train": 50_000, "test": 10_000}[split]
    return decode(_member(archive, f"{split}.bin"), count)


def class_names() -> list[str]:
    return _member(ARCHIVE, "fine_label_names.txt").decode().splitlines()


def development_mask(labels: np.ndarray, holdout: int = 50) -> np.ndarray:
    """Reserve each class's final examples in original file order."""
    if holdout < 1:
        raise ValueError("Must hold out at least one example per class")
    mask = np.zeros(labels.size, dtype=bool)
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        if members.size <= holdout:
            raise ValueError(f"Not enough training examples for class {label}")
        mask[members[-holdout:]] = True
    return mask
