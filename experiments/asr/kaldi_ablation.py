"""Compare the same direct lattices before and after four-gram rescoring."""

import argparse
import csv
import sys

from . import kaldi_charlm, kaldi_full, kaldi_fusion, kaldi_gate, kaldi_paired, kaldi_scaled
from .kaldi_setup import BASE

SPLITS = ("dev", "validation", "confirm")


def candidates(root, lang, split):
    if split not in SPLITS:
        raise ValueError("Development comparisons only")
    if lang == "zh":
        return [
            ("scaled", kaldi_scaled.predict(root, split, lang)),
            ("gate", kaldi_gate.predict(root, split)),
            ("fourgram", kaldi_charlm.predict(root, split)),
        ]
    if lang != "en":
        raise ValueError("Expected en or zh")
    with kaldi_fusion.session(root, split) as engine:
        outputs = []
        for lm in ("full", "fourgram"):
            primary = kaldi_fusion.Source(root, lm, 18)
            outputs.append((lm + "18", engine.blend({primary: 1})))
            sources = {
                primary: 2,
                kaldi_fusion.Source(root, "vox"): 1,
                kaldi_fusion.Source(root, "adapt"): 1,
            }
            outputs.append((lm + "18_mix", engine.blend(sources)))
        return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("en", "zh"))
    parser.add_argument("system", choices=("scale", "tree", "wide", "corpus", "deep", "context"))
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--expanded", action="store_true", help="Use the expanded English graph")
    args = parser.parse_args()
    root = BASE / args.system / args.lang
    if args.expanded:
        if args.lang != "en" or args.system not in ("scale", "wide", "deep"):
            parser.error("Expected a fitted English vocabulary variant")
        root = BASE / "variants/en" / args.system / "expand"
    results = candidates(root, args.lang, args.split)
    if args.expanded:
        results.append(("single", kaldi_full.single(root, args.split)))
    if args.lang == "zh" and args.system in kaldi_charlm.BLEND_SYSTEMS:
        results.append(("blend", kaldi_charlm.blend(root, BASE / "tree/zh", args.split)))
    fields = ["lang", "split", "id", "reference", *(name for name, _ in results)]
    out = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    out.writeheader()
    data = BASE / args.lang / "data" / args.split
    out.writerows(kaldi_paired.paired(data, results, args.lang, args.split))
