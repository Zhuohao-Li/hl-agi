"""Replay one frozen rule on both acoustic fits with the original ensemble as a control."""

import argparse
import csv
import sys
from pathlib import Path

from . import kaldi_compare, kaldi_fusion, kaldi_score
from .kaldi_scale_decode import SPLITS, directory
from .kaldi_setup import BASE


def original(root, split, lang):
    """Match kaldi_listen --lm ensemble, including per-graph settings."""
    if lang == "en":
        return kaldi_fusion.predict(root, split, large=True)
    return kaldi_compare.combine(
        kaldi_compare.predict(root, lang, split, "direct"),
        kaldi_compare.predict(root, lang, split, "words", (15, 0, 0)),
        kaldi_compare.predict(root, lang, split, "dense", (12, -0.5, 0)),
    )


def paired(data, predictions, lang, split):
    """Always charge missing hypotheses as deletions, preserving all utterance IDs."""
    rows = {}
    for name, hyps in predictions:
        scores = kaldi_score.compare(data, hyps, characters=lang == "zh")
        kaldi_compare.report(lang, name, scores)
        for key, n, _, errors in scores:
            row = rows.setdefault(key, {"lang": lang, "split": split, "id": key, "reference": n})
            if name in row or n != row["reference"]:
                raise ValueError("Duplicate method or inconsistent reference")
            row[name] = errors
    yield from rows.values()


def evaluate(base, lang, split, policy):
    if split not in SPLITS or lang not in ("en", "zh"):
        raise ValueError("Expected an evaluation split and language")
    seed = base / lang
    expanded = directory(base, policy.SYSTEM[lang], lang)

    def predictions():
        for name, root in (("seed", seed), ("expanded", expanded)):
            yield name, original(root, split, lang)
            yield f"{name}_rule", policy.predict(root, split, lang)

    return paired(seed / "data" / split, predictions(), lang, split)


def main():
    from . import kaldi_scaled

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--lang", choices=["en", "zh"])
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("lang", "split", "id", "reference", "seed", "seed_rule", "expanded", "expanded_rule")
    writer.writerow(fields)
    for lang in (args.lang,) if args.lang else ("en", "zh"):
        for row in evaluate(args.base.resolve(), lang, args.split, kaldi_scaled):
            writer.writerow(row[k] for k in fields)


if __name__ == "__main__":
    main()
