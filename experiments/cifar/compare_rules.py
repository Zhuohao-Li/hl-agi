"""Count local test predictions by class, comparing the same 10,000 images."""

import csv
import sys

import numpy as np

from .compare import counts, saved
from .data import CACHE, class_names, load
from .published import predictions


def main():
    _, truth = load("test")
    local = np.load(CACHE / "rules/local-test.npy", allow_pickle=False)
    replay = np.load(CACHE / "rules/replay.npy", allow_pickle=False)
    columns = {}
    for name, before in [
        ("texture", saved("texture-test")),
        ("published", predictions()),
        ("replay", replay),
    ]:
        hits, fixed, lost = counts(truth, local, before)
        columns["local"] = hits
        columns[name] = hits - fixed + lost
        columns[f"fixed_vs_{name}"] = fixed
        columns[f"lost_vs_{name}"] = lost
        columns[f"same_as_{name}"] = np.bincount(truth[local == before], minlength=100)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["class", *columns])
    writer.writerows(zip(class_names(), *columns.values(), strict=True))
    writer.writerow(["total", *(c.sum() for c in columns.values())])


if __name__ == "__main__":
    main()
