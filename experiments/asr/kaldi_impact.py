"""Measure paired error reduction with whole speakers as bootstrap units."""

import argparse
import csv
from collections import Counter

import numpy as np

from .kaldi_audit import identify


def impact(rows, lang, before, after, *, grouped=False):
    """Return totals, wins/ties/losses and a 95% percentile interval in percentage points."""
    seen, lengths, gains = set(), Counter(), Counter()
    old = 0
    for row in rows:
        if row["lang"] != lang:
            continue
        if grouped:
            # One speaker can appear in several disjoint official sample groups.
            speaker = row["speaker"]
            key = row["sample"], speaker
            if not all(key) or int(row["clips"]) < 1:
                raise ValueError("Invalid speaker summary")
        else:
            key, speaker = identify(lang, row["id"])
        n, a, b = (int(row[field]) for field in ("reference", before, after))
        if key in seen or n < 1 or min(a, b) < 0:
            raise ValueError("Repeated recording or invalid edit counts")
        seen.add(key)
        old += a
        lengths[speaker] += n
        gains[speaker] += a - b
    if len(lengths) < 2:
        raise ValueError("Require at least two speakers")
    # Use the same speaker draw for both scores and the reference denominator.
    speakers = sorted(lengths)
    counts = np.array([(lengths[k], gains[k]) for k in speakers])
    draw = np.random.default_rng(0).integers(len(speakers), size=(10_000, len(speakers)))
    units, saved = counts[draw].sum(axis=1).T
    low, high = np.percentile(100 * saved / units, [2.5, 97.5])
    changes = tuple(sum(np.sign(g) == s for g in gains.values()) for s in (1, 0, -1))
    return sum(lengths.values()), old, old - sum(gains.values()), changes, low, high


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang", choices=("en", "zh"))
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("csvs", nargs="+")
    p.add_argument("--grouped", action="store_true", help="Use official sample/speaker rows")
    args = p.parse_args()
    rows = []
    for name in args.csvs:
        with open(name) as f:
            rows.extend(csv.DictReader(f))
    n, a, b, (better, same, worse), lo, hi = impact(
        rows, args.lang, args.before, args.after, grouped=args.grouped
    )
    print(f"{a}/{n} ({a / n:.2%}) -> {b}/{n} ({b / n:.2%}), speakers +{better} ={same} -{worse}")
    print(f"Reduction {100 * (a - b) / n:+.2f} pp, speaker bootstrap 95% [{lo:+.2f}, {hi:+.2f}]")
