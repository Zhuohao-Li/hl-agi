"""Compare saved, transcript-free dev-clean scores on the exact same recordings."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import kaldi_clean_dev


def _read(path, split):
    refs, errors = {}, []
    modes = set()
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            modes.add(row.get("features", "batch"))
            key = row["id"]
            if row["split"] != split or key in refs:
                raise ValueError("Mixed or duplicate development recordings")
            n, m, e = (int(row[col]) for col in ("reference", "recognized", "errors"))
            if n < 1 or m < 0 or not abs(n - m) <= e <= max(n, m):
                raise ValueError("Impossible word counts or edit distance")
            refs[key] = n
            errors.append(e)
    kaldi_clean_dev.check_ids(split, refs)
    if sum(refs.values()) != kaldi_clean_dev.SPLITS[split][1]:
        raise ValueError("Changed reference word total")
    if len(modes) != 1 or not modes <= {"batch", "per-wav"}:
        raise ValueError("Inconsistent development feature protocol")
    return refs, errors, modes.pop()


def compare(split, inputs):
    """Retain recording IDs and paired word counts but no hypotheses or references."""
    names, columns = [], []
    refs = mode = None
    for label, path in inputs:
        if not re.fullmatch("[a-z][a-z0-9_]*", label) or label in (*names, "id", "reference"):
            raise ValueError(f"Invalid or repeated system label {label}")
        other, errors, features = _read(path, split)
        if mode is not None and mode != features:
            raise ValueError("Different development feature protocols")
        mode = features
        if refs is not None and refs != other:
            raise ValueError("Per-recording reference lengths disagree")
        refs = other
        names.append(label)
        columns.append(errors)
    if len(names) < 2:
        raise ValueError("Expected at least two systems")
    rows = list(zip(refs, refs.values(), *columns, strict=True))
    return ("id", "reference", *names), rows


def summarize(header, rows):
    """Report a corpus WER. Bootstrap whole readers, not individual words or clips."""
    speakers = defaultdict(lambda: np.zeros(len(header) - 1, dtype=np.int64))
    for key, *counts in rows:
        speakers[key.split("-")[0]] += counts
    values = np.array([speakers[k] for k in sorted(speakers)])
    n = len(values)
    groups = np.random.default_rng(2026).integers(0, n, (10000, n))
    totals = values.sum(axis=0)
    draws = values[groups].sum(axis=1)
    for i, name in enumerate(header[2:], start=1):
        gains = 100 * (draws[:, 1] - draws[:, i]) / draws[:, 0]
        lo, hi = np.quantile(gains, [0.025, 0.975])
        mean = sum(r[i + 1] / r[1] for r in rows) / len(rows)
        exact = sum(r[i + 1] == 0 for r in rows)
        print(
            f"{name} {totals[i]}/{totals[0]} WER {totals[i] / totals[0]:.4%} "
            f"utterance mean {mean:.4%}, exact {exact}/{len(rows)}, "
            f"gain vs {header[2]} {totals[1] - totals[i]} edits, "
            f"95% paired interval [{lo:.4f}, {hi:.4f}] pp across {n} readers"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=kaldi_clean_dev.SPLITS)
    p.add_argument("--run", nargs=2, action="append", required=True, metavar=("LABEL", "CSV"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    header, rows = compare(args.split, args.run)
    if args.output:
        with args.output.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    summarize(header, rows)


if __name__ == "__main__":
    main()
