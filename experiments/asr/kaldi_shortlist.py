"""Compare the language-specific finalists on the locked 120-clip confirmation sets."""

import argparse
import csv
import sys

from . import kaldi_gate, kaldi_news, kaldi_paired, kaldi_scaled
from .kaldi_setup import BASE


def evaluate(base, lang, system="scale"):
    if lang not in ("en", "zh") or system not in ("scale", "wide"):
        raise ValueError("Expected a known language and acoustic expansion")
    split = "confirm"
    root = base / system / lang
    predictions = [("scaled", kaldi_scaled.predict(root, split, lang))]
    if lang == "zh":
        predictions.extend(
            [
                ("gated", kaldi_gate.predict(root, split)),
                ("news", kaldi_news.predict(root, split)),
            ]
        )
    else:
        expanded = base / "variants/en" / system / "expand"
        predictions.append(("expanded", kaldi_scaled.predict(expanded, split, lang)))
    if any(len(hyp) != 120 for _, hyp in predictions):
        raise ValueError("Expected a prediction for every one of the 120 recordings")
    return kaldi_paired.paired(base / lang / "data" / split, predictions, lang, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("scale", "wide"), default="scale")
    args = parser.parse_args()
    fields = ("lang", "split", "id", "reference", "scaled", "gated", "news", "expanded")
    out = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    out.writeheader()
    for lang in ("en", "zh"):
        out.writerows(evaluate(BASE, lang, args.system))
