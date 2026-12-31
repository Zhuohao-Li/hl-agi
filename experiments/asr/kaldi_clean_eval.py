"""Decode a pinned dev-clean subset and evaluate independent utterances."""

import argparse
import csv
from pathlib import Path

from . import kaldi_clean_dev, kaldi_score, small_eval
from .speech import edits


def check_speakers(data, count):
    forward = kaldi_score._keyed(data / "utt2spk")
    reverse = kaldi_score._keyed(data / "spk2utt")
    if (
        len(forward) != count
        or len(reverse) != count
        or any(len(s) != 1 or reverse.get(s[0]) != [u] for u, s in forward.items())
    ):
        raise ValueError("Expected a unique speaker per development recording")


def references(data, split, predictions):
    """Read one verified snapshot after the recognition pass has finished."""
    refs = kaldi_score._keyed(data / "text")
    ids = kaldi_score._keyed(data / "id_map.tsv")
    if (
        refs.keys() != predictions.keys()
        or refs.keys() != ids.keys()
        or any(len(row) != 1 for row in ids.values())
    ):
        raise ValueError("Incomplete development predictions or references")
    keys = sorted(refs)
    kaldi_clean_dev.check_ids(split, [ids[key][0] for key in keys])
    if sum(map(len, refs.values())) != kaldi_clean_dev.SPLITS[split][1]:
        raise ValueError("Changed development word count")
    kaldi_clean_dev.check_labels(split, {ids[k][0]: refs[k] for k in keys})
    return refs, ids


def score(data, split, predictions):
    refs, ids = references(data, split, predictions)
    return [
        (split, ids[k][0], len(refs[k]), len(predictions[k]), edits(refs[k], predictions[k]))
        for k in sorted(refs)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Restored kaldi directory")
    parser.add_argument("development", type=Path, help="Output of kaldi_clean_dev")
    parser.add_argument("split", choices=kaldi_clean_dev.SPLITS)
    parser.add_argument("work", type=Path)
    parser.add_argument("--stage", choices=("decode", "score", "both"), default="both")
    parser.add_argument(
        "--rerank-from",
        type=Path,
        help="For --stage score, try another restored Kaldi directory's second-pass LM only",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--per-wav", action="store_true", help="Match individual listen calls")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.jobs < 1 or (args.stage != "decode" and args.output is None):
        parser.error("Expected positive jobs and an --output for scoring")
    split = args.split
    data = args.development.resolve() / split / "data" / split
    check_speakers(data, kaldi_clean_dev.SPLITS[split][0])
    predictions = small_eval._search(
        args.base.resolve(),
        data,
        "en",
        split,
        args.work.resolve(),
        args.jobs,
        args.stage,
        per_wav=args.per_wav,
        rerank=args.rerank_from,
    )
    if predictions is not None:
        rows = score(data, split, predictions)
        with args.output.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            header = ("split", "id", "reference", "recognized", "errors")
            writer.writerow((*header, "features") if args.per_wav else header)
            writer.writerows(((*row, "per-wav") if args.per_wav else row) for row in rows)
        n, e = sum(r[2] for r in rows), sum(r[4] for r in rows)
        print(f"{split} {len(rows)} clips, {e}/{n} errors, WER {e / n:.4%}")


if __name__ == "__main__":
    main()
