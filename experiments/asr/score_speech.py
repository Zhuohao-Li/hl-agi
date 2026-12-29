"""Grade an entire local speech subset without filtering unrecognized words."""

import argparse
import csv
import sys

from . import sentences
from .acoustic import read_wav
from .speech import CACHE, Speech, edits, frames, tokens


def subset(lang, split):
    if split == "pilot":
        return [r for r in sentences.records() if r[2] == lang]
    if split == "dev":
        if lang == "en":
            from .libri_train import records
        else:
            from .aishell_train import records
        rows = records()
        return [(p, t, lang, i) for p, t, s, i in rows if s == rows[-1][2]][:12]
    raise ValueError("Unknown split")


def evaluate(model, rows, writer):
    vocab = {t for t, *_ in model.entries}
    errors = count = missing = 0
    for path, text, lang, key in rows:
        reference = tokens(text, lang)
        output = model.predict(frames(read_wav(path)))
        distance = edits(reference, output)
        oov = sum(t not in vocab for t in reference)
        errors += distance
        count += len(reference)
        missing += oov
        writer.writerow([lang, key, len(reference), len(output), oov, distance])
    if not count:
        raise ValueError("No reference tokens")
    return errors, count, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "pilot"], default="pilot")
    parser.add_argument("--epoch", choices=(1, 4, 8), default=8, type=int)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["lang", "id", "reference", "recognized", "oov", "edits"])
    for lang in ("zh", "en"):
        data = (CACHE / f"{lang}-{args.epoch}.hls").read_bytes()
        model = Speech.load(data)
        errors, n, unknown = evaluate(model, subset(lang, args.split), writer)
        metric = "CER" if lang == "zh" else "WER"
        print(
            f"{lang} {metric} {errors}/{n} = {errors / n:.2%}, OOV={unknown}, "
            f"model={len(data)} bytes",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
