"""Compare the frozen baseline and compact decoders on the same unfiltered audio."""

import argparse
import csv
import sys
from collections import Counter

from . import confirmation, listen
from .score_speech import subset
from .speech import CACHE, Speech, edits, frames, tokens


def compare(lang, rows, writer):
    baseline = Speech.load((CACHE / f"{lang}-8.hls").read_bytes())
    voices = [listen.load((CACHE / f"{lang}-{k}.hlc").read_bytes()) for k in (4, 8)]
    if any(m[0] != lang for m in voices) or baseline.lang != lang:
        raise ValueError("Unexpected language")
    reachable = {t for phrase in voices[0][2] for t in phrase.split()}
    total = Counter()
    for path, text, code, key in rows:
        if code != lang:
            continue
        samples = listen.read_wav(path)
        # Predictions see audio only. All decoders start each clip from scratch.
        outputs = [baseline.predict(frames(samples)), *(listen.predict(m, samples) for m in voices)]
        ref = tokens(text, code)
        errors = [edits(ref, output) for output in outputs]
        missing = sum(t not in reachable for t in ref)
        row = dict(
            zip(
                ["reference", "unreachable", "baseline", "compact", "larger"],
                [len(ref), missing, *errors],
                strict=True,
            )
        )
        total.update(row)
        writer.writerow([code, key, *row.values()])
    n = total["reference"]
    if not n:
        raise ValueError("No reference tokens")
    print(
        lang,
        "CER" if lang == "zh" else "WER",
        *(f"{k}={v}/{n} ({v / n:.2%})" for k, v in total.items() if k != "reference"),
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "pilot", "confirmation"), default="dev")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["lang", "id", "reference", "unreachable", "baseline", "compact", "larger"])
    heldout = confirmation.records() if args.split == "confirmation" else None
    for lang in ("zh", "en"):
        compare(lang, heldout or subset(lang, args.split), writer)


if __name__ == "__main__":
    main()
