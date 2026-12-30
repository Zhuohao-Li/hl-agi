"""Pair compact recognizers by speaker partition (official) or utterance (confirm).

The original compact recognizer and the new isolated recognizer process one
utterance at a time. A third, explicitly marked offline result may pool other
recordings from the same speaker, including later ones.
"""

import argparse
import csv
import sys
from pathlib import Path

from .kaldi_impact import impact


def _index(path, fields, lang, protocol):
    items = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in fields)
            if row["lang"] != lang or row.get("protocol", "isolated") != protocol:
                raise ValueError(f"Wrong language or adaptation protocol in {path}")
            if not all(key) or key in items:
                raise ValueError(f"Missing or repeated key in {path}")
            ref, output, errors = (int(row[k]) for k in ("reference", "recognized", "final"))
            clips = int(row.get("clips", 1))
            if (
                clips < 1
                or ref < 1
                or output < 0
                or not abs(ref - output) <= errors <= ref + output
            ):
                raise ValueError(f"Impossible counts in {path}")
            items[key] = (clips, ref, output, errors)
    if not items:
        raise ValueError(f"Empty result file: {path}")
    return items


def compare(lang, split, isolated, sessions, *, directory=Path(__file__).parent):
    official = split == "official"
    fields = ("sample", "speaker") if official else ("split", "id")
    old = _index(directory / f"small-{split}-{lang}.csv", fields, lang, "isolated")
    single = _index(isolated, fields, lang, "isolated")
    pooled = _index(sessions, fields, lang, "offline-speaker")
    if old.keys() != single.keys() or old.keys() != pooled.keys():
        raise ValueError("Unmatched recordings or speaker partitions")
    rows = []
    for key, (count, ref, _, errors) in old.items():
        if single[key][:2] != (count, ref) or pooled[key][:2] != (count, ref):
            raise ValueError("Unequal recording counts or reference lengths")
        row = {"lang": lang, **dict(zip(fields, key, strict=True))}
        if official:
            row["clips"] = count
        row.update(
            reference=ref,
            previous=errors,
            isolated=single[key][3],
            isolated_length=single[key][2],
            offline=pooled[key][3],
            offline_length=pooled[key][2],
        )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("en", "zh"))
    parser.add_argument("split", choices=("confirm", "official"))
    parser.add_argument("isolated", type=Path)
    parser.add_argument("sessions", type=Path)
    args = parser.parse_args()
    rows = compare(**vars(args))
    for name in ("isolated", "offline"):
        n, a, b, speakers, lo, hi = impact(
            rows, args.lang, "previous", name, grouped=args.split == "official"
        )
        print(
            f"{name} {b}/{n} ({b / n:.2%}), saved {a - b}, speakers {speakers}, "
            f"reduction 95% interval [{lo:+.2f}, {hi:+.2f}] pp",
            file=sys.stderr,
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
