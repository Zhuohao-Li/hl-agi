"""Check the Mandarin adaptation rule and four-gram separately on development data."""

import argparse
import csv
import sys

from . import kaldi_charlm, kaldi_decode, kaldi_gate
from .kaldi_setup import BASE

SYSTEMS = ("scale", "tree", "wide", "corpus", "context")
SPLITS = ("dev", "validation", "confirm")
MIN_COUNT = 400


def decode(root, data, split, nj):
    """Keep ordinary direct lattices intact when changing the adaptation threshold."""
    from . import kaldi_scale_decode

    if split not in kaldi_scale_decode.SPLITS or nj < 1:
        raise ValueError("Expected evaluation split and positive job count")
    stamp = (root / "train.sha256").read_text()
    if not stamp.strip() or (root / "exp/sat/.complete").read_text() != stamp:
        raise ValueError("Mismatched acoustic training manifest")
    name = "short_" + split
    kaldi_scale_decode.inputs(data, root / "data" / name)
    jobs = min(nj, len(kaldi_scale_decode.keys(data / "spk2utt")))
    kaldi_decode.decode(root, "sat", "direct", name, sat=True, nj=jobs, min_count=MIN_COUNT)
    return name


def compare(base, system, split, nj):
    from . import kaldi_paired

    if split not in SPLITS or system not in SYSTEMS:
        raise ValueError("Compare only fitted models on development data")
    root = base / system / "zh"
    data = base / "zh/data" / split
    name = decode(root, data, split, nj)
    predictions = [
        ("gate", kaldi_gate.predict(root, split)),
        ("fourgram", kaldi_charlm.predict(root, split)),
        ("lower", kaldi_gate.predict(root, name)),
        ("both", kaldi_charlm.predict(root, name)),
    ]
    return kaldi_paired.paired(data, predictions, "zh", split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--nj", type=int, default=4)
    args = parser.parse_args()
    fields = ("lang", "split", "id", "reference", "gate", "fourgram", "lower", "both")
    out = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    out.writeheader()
    out.writerows(compare(BASE, args.system, args.split, args.nj))
