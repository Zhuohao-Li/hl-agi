"""Paired evaluation of fixed voices. No adaptation or selection on held-out audio."""

import argparse
import csv
import sys
from collections import Counter

from . import fast_decode, holdout, listen
from .score_speech import subset
from .speech import CACHE, Speech, edits, frames, tokens

PROFILES = ("4", "small", "wide")
FIELDS = (
    "reference",
    "baseline",
    "previous",
    "small",
    "wide",
    "missing_small",
    "missing_wide",
    "seen_text",
)


def read_voice(lang, name):
    model = listen.load((CACHE / f"{lang}-{name}.hlc").read_bytes())
    if model[0] != lang:
        raise ValueError("Unexpected language")
    return model


def evaluate(lang, rows, writer, native=True):
    if lang == "zh":
        from .mandarin_text import sentences
    else:
        from .english_text import sentences
    known = {tuple(tokens(text, lang)) for text in sentences()}
    base = Speech.load((CACHE / f"{lang}-8.hls").read_bytes())
    models = [read_voice(lang, profile) for profile in PROFILES]
    vocabs = [{word for phrase in model[2] for word in phrase.split()} for model in models[1:]]
    total = Counter()
    search = fast_decode.decode if native else listen.decode
    for path, text, code, key in rows:
        if code != lang:
            continue
        x = listen.read_wav(path)
        original = base.predict(frames(x))
        outputs = [original, *(listen.predict(model, x, search) for model in models)]
        reference = tokens(text, code)
        missing = [sum(t not in vocab for t in reference) for vocab in vocabs]
        values = [
            len(reference),
            *(edits(reference, seq) for seq in outputs),
            *missing,
            int(tuple(reference) in known),
        ]
        total.update(dict(zip(FIELDS, values, strict=True)))
        writer.writerow([lang, key, *values])
    n = total["reference"]
    if not n:
        raise ValueError("No reference tokens")
    print(
        lang,
        "CER" if lang == "zh" else "WER",
        *(f"{k}={total[k]}/{n} ({total[k] / n:.2%})" for k in FIELDS[1:-1]),
        "repeated transcripts",
        total["seen_text"],
        file=sys.stderr,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--numpy", action="store_true", help="Use standalone NumPy decoding")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["lang", "id", *FIELDS])
    rows = holdout.records() if args.split == "holdout" else None
    for lang in ("zh", "en"):
        evaluate(lang, rows if rows is not None else subset(lang, "dev"), writer, not args.numpy)


if __name__ == "__main__":
    main()
