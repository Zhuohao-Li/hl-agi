"""Recount archived ImageNet-1K predictions without downloading the images."""

import csv
import gzip
from collections import Counter
from dataclasses import dataclass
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
CLASS_DIGEST = "ff6dbb373cdfe315d0ff43a4c4f7e9f40faf4ff5eff8e58f719d5d36d5de4699"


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


@dataclass
class Changes:
    both: int = 0
    fixed: int = 0
    lost: int = 0
    neither: int = 0

    def add(self, old: bool, new: bool) -> int:
        if old and new:
            self.both += 1
        elif new:
            self.fixed += 1
        elif old:
            self.lost += 1
        else:
            self.neither += 1
        return new - old


def compare(before, after, wnids, directory: Path):
    overall = {1: Changes(), 5: Changes()}
    classes = {label: Changes() for label in wnids}
    changed = []
    for old, new in zip(before, after, strict=True):
        if (old.filename, old.digest, old.label) != (new.filename, new.digest, new.label):
            raise ValueError(f"Mismatched image or label for {old.filename}")
        diff1 = overall[1].add(old.hit(1), new.hit(1))
        diff5 = overall[5].add(old.hit(5), new.hit(5))
        classes[old.label].add(old.hit(1), new.hit(1))
        if diff1 or diff5:
            changed.append((old.filename, old.label, old.top5[0], new.top5[0], diff1, diff5))

    with (directory / "changes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filename", "label", "pred62", "pred63", "top1_delta", "top5_delta"))
        writer.writerows(changed)
    with (directory / "class_top1.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("label", "wnid", "both", "fixed", "lost", "neither", "delta"))
        for label, c in classes.items():
            writer.writerow(
                (label, wnids[label], c.both, c.fixed, c.lost, c.neither, c.fixed - c.lost)
            )
    return overall, classes


def main():
    records = {}
    for version, digest in DIGESTS.items():
        path = fetch(f"{version}/evaluation/valid.csv.gz", CACHE / f"{version}.csv.gz", digest)
        records[version] = read_predictions(path)
    mapping = fetch("6.3/evaluation/classes.csv", CACHE / "classes.csv", CLASS_DIGEST)
    with mapping.open(newline="") as stream:
        wnids = {int(r["class_id"]): r["wnid"] for r in csv.DictReader(stream)}
    overall, classes = compare(records["6.2"], records["6.3"], wnids, CACHE)
    size = len(records["6.2"])
    for k, c in overall.items():
        for version, count in (("6.2", c.both + c.lost), ("6.3", c.both + c.fixed)):
            print(f"{version} Top-{k}: {count}/{size} ({count / size:.3%})")
        print(f"Top-{k}: {c.both} both, {c.fixed} fixed, {c.lost} lost, {c.neither} neither")
    up = sum(c.fixed > c.lost for c in classes.values())
    down = sum(c.fixed < c.lost for c in classes.values())
    print(f"Top-1 by class: {up} improved, {down} declined, {len(classes) - up - down} unchanged")
    print(f"See {CACHE} for changes.csv and class_top1.csv")


if __name__ == "__main__":
    main()
