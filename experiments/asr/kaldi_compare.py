"""Replay frozen recognizers from saved lattices. Only --sweep reads dev for tuning."""

import argparse
import csv
import sys
from pathlib import Path

from . import kaldi_context, kaldi_decode, kaldi_fusion, kaldi_mbr, kaldi_score
from .kaldi_setup import BASE
from .kaldi_vote import vote

# (inverse acoustic scale, word insertion cost, posterior temperature).
# A zero temperature is the single best path.
GRID = (
    (12, 0, 0),
    (9, 0, 0),
    (15, 0, 0),
    (12, -0.5, 0),
    (12, 0.5, 0),
    (12, 0, 1),
    (12, 0, 1.5),
    (9, 0, 1),
    (15, 0, 1),
)
SYSTEMS = {"zh": ("lm3", "dense", "words"), "en": ("lm3", "books", "vox")}


def predict(root, lang, split, lm, params=GRID[0], *, model="sat"):
    """Read only decoding artifacts, never references. Normalize IDs before voting."""
    if lm == "vox":
        model = "vox"
    folder = root / "exp" / model
    words = folder / f"graph_{lm}/words.txt"
    if lm == "large_direct":
        words = root / "data/lang_large/words.txt"
    elif lm in ("books", "dense"):
        words = root / "data" / f"lang_{lm}/words.txt"
    lmwt, wip, temperature = params
    if temperature:
        hyp = kaldi_mbr.decode(
            folder / f"decode_{lm}_{split}", lmwt=lmwt, wip=wip, temperature=temperature
        )
    else:
        hyp = kaldi_decode.decode(root, model, lm, split, reuse=True, lmwt=lmwt, wip=wip)
    return kaldi_score.transcripts(words, hyp, characters=lang == "zh")


def combine(*streams):
    """Give a missing hypothesis its own deletion vote, never drop the utterance."""
    keys = set().union(*streams)
    return {k: vote([s.get(k, []) for s in streams], [1] * len(streams)) for k in sorted(keys)}


def recognize(root, lang, split, *, direct=True):
    def get(lm, *params):
        return predict(root, lang, split, lm, params or GRID[0])

    base, rescore, other = SYSTEMS[lang]
    result = {"sat": get(base), "rescored": get(rescore), other: get(other)}
    if lang == "zh":
        primary = get("words", 15, 0, 0)
        secondary = get("dense", 12, -0.5, 0)
        third = get("lm3", 12, 0, 1.5)
    else:
        primary = get("books", 12, 0, 1.5)
        secondary = get("vox", 9, 0, 1)
        third = get("lm3", 12, -0.5, 0)
    result["tuned"] = primary
    result["vote"] = combine(primary, secondary, third)
    if direct:
        result["direct"] = get("direct")
        result["direct_vote"] = combine(result["direct"], primary, secondary)
    return result


def evaluate(base, split, *, direct=True, isolated=False, extended=False):
    for lang in SYSTEMS:
        root = base / lang
        directory = split if isolated or split in ("dev", "check") else f"{split}_spk"
        systems = recognize(root, lang, directory, direct=direct)
        method = kaldi_context if lang == "zh" else kaldi_fusion
        systems["hl"] = method.predict(root, directory)
        if extended and lang == "en":
            systems["large"] = predict(root, lang, directory, "large_direct", (12, 0, 1.5))
            systems["large_fused"] = kaldi_fusion.predict(root, directory, large=True)
            systems["adapt_fused"] = kaldi_fusion.predict(root, directory, large=True, adapted=True)
        rows = {}
        for name, hyps in systems.items():
            scores = kaldi_score.compare(root / "data" / directory, hyps, characters=lang == "zh")
            for key, n, _, edits in scores:
                rows.setdefault(key, {"lang": lang, "id": key, "reference": n})[name] = edits
            report(lang, name, scores)
        yield from rows.values()


def report(lang, name, scores):
    n = sum(r[1] for r in scores)
    errors = sum(r[-1] for r in scores)
    empty = sum(r[2] == 0 for r in scores)
    print(f"{lang} {name} {errors}/{n} {errors / n:.2%} empty={empty}", file=sys.stderr)


def sweep(base, *, direct=True):
    for lang, systems in SYSTEMS.items():
        root = base / lang
        for lm in systems + (("direct",) if direct else ()):
            for lmwt, wip, temp in GRID:
                hyps = predict(root, lang, "dev", lm, (lmwt, wip, temp))
                scores = kaldi_score.compare(root / "data/dev", hyps, characters=lang == "zh")
                yield {
                    "lang": lang,
                    "lm": lm,
                    "lmwt": lmwt,
                    "wip": wip,
                    "temperature": temp,
                    "reference": sum(r[1] for r in scores),
                    "recognized": sum(r[2] for r in scores),
                    "edits": sum(r[-1] for r in scores),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "holdout", "fresh", "check"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--sweep", action="store_true", help="Only permitted for dev")
    parser.add_argument(
        "--skip-direct", action="store_true", help="Skip the larger first-pass graphs"
    )
    parser.add_argument(
        "--isolated", action="store_true", help="Use separate speaker statistics for each recording"
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include the larger English trigram and adapted VoxForge alternatives",
    )
    args = parser.parse_args()
    if args.extended and (args.skip_direct or args.sweep):
        parser.error("Extended evaluation requires direct lattices and fixed parameters")
    if args.isolated and args.split == "dev":
        parser.error("Dev was decoded as one speaker")
    direct = not args.skip_direct
    if args.sweep:
        if args.split != "dev":
            parser.error("Parameter search is limited to dev")
        rows = list(sweep(args.base, direct=direct))
    else:
        rows = list(
            evaluate(
                args.base, args.split, direct=direct, isolated=args.isolated, extended=args.extended
            )
        )
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
