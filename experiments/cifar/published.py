"""Pinned data for the blog's CIFAR-100 rules. Predictions are for auditing only."""

import csv
import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from .data import CACHE

REVISION = "bbf62bc062c414a93d293769867ca0a9adfae2ae"
BASE = f"https://raw.githubusercontent.com/Trinkle23897/beating-neural-nets/{REVISION}/cifar100/no-imports"
WEIGHTS_SHA256 = "8e504e08c1b269f6eebc922e813bf2e1510f8891108cef7d218dc6b0eb2f5d27"
PREDICTIONS_SHA256 = "33ae745891cc778eadf34051da1f773598e87512e02e57f3b50b098621c8013e"


def _verified(source: str, filename: str, digest: str) -> Path:
    path = CACHE / "rules" / filename
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        with urlopen(f"{BASE}/{source}", timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / filename
            temp.write_bytes(data)
            temp.replace(path)
    return path


def weights() -> Path:
    """Return the verified binary rules. No test predictions are needed for inference."""
    return _verified("weights/rules", "published.bin", WEIGHTS_SHA256)


def predictions() -> np.ndarray:
    """Load the published test predictions in CIFAR-100 binary file order."""
    path = _verified("results/predictions.csv.gz", "predictions.csv.gz", PREDICTIONS_SHA256)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = (row for row in csv.DictReader(stream) if row["split"] == "test")
        result = np.empty(10_000, dtype=np.uint8)
        for index, row in zip(range(result.size), rows, strict=True):
            label = int(row["rules"])
            if int(row["source_row"]) != index or not 0 <= label < 100:
                raise ValueError(f"Invalid prediction at test index {index}")
            result[index] = label
    return result
