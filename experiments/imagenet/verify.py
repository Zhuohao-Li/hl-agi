"""Recount archived ImageNet-1K predictions without downloading the images."""

import csv
import gzip
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen

REVISION = "e474aa969ba603e232554e2f2ac97b1f5824fb5d"
BASE = f"https://raw.githubusercontent.com/Trinkle23897/beating-neural-nets/{REVISION}/imagenet"
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "imagenet"
DIGESTS = {
    "6.2": "0ccfeedfd4147c048a358567c8ab23377b48acfa9a6b6f3e82d7f198c1c47050",
    "6.3": "d50124143070eeaaa50f1eab10cd4530b8b8b52d9e88eb427d98928a9b9099e5",
}


def fetch(remote: str, path: Path, digest: str) -> Path:
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
        return path
    with urlopen(f"{BASE}/{remote}", timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {remote}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class Prediction(NamedTuple):
    filename: str
    digest: str
    label: int
    top5: tuple[int, ...]

    def hit(self, k: int) -> bool:
        return self.label in self.top5[:k]


def read_predictions(path: Path) -> list[Prediction]:
    records = []
    with gzip.open(path, "rt", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream), start=1):
            if row["filename"] != f"ILSVRC2012_val_{index:08d}.JPEG":
                raise ValueError(f"Unexpected image at row {index} in {path}")
            top5 = tuple(int(row[f"pred{i}"]) for i in range(1, 6))
            if len(set(top5)) != 5 or any(p not in range(1000) for p in top5):
                raise ValueError(f"Invalid prediction at row {index} in {path}")
            records.append(Prediction(row["filename"], row["sha256"], int(row["true_class"]), top5))
    if Counter(r.label for r in records) != dict.fromkeys(range(1000), 50):
        raise ValueError(f"Expected 50 validation images per class in {path}")
    return records


def main():
    for version, digest in DIGESTS.items():
        path = fetch(f"{version}/evaluation/valid.csv.gz", CACHE / f"{version}.csv.gz", digest)
        records = read_predictions(path)
        for k in (1, 5):
            count = sum(r.hit(k) for r in records)
            print(f"{version} Top-{k}: {count}/{len(records)} ({count / len(records):.3%})")


if __name__ == "__main__":
    main()
