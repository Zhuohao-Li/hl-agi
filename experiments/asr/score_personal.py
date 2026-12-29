"""Secondary user-correction replay. Score first, then reveal a transcript once."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import fast_decode, holdout, listen
from .personal import Speaker, Unalignable
from .score_speech import subset
from .speech import CACHE, edits, tokens


def run(rows, lang, speakers, writer):
    voice = (CACHE / f"{lang}-small.hlc").read_bytes()
    frozen = listen.load(voice)
    count = Counter()
    n = base = adapted = peak = 0
    with TemporaryDirectory() as tmp:
        for path, text, code, key in rows:
            if code != lang:
                continue
            speaker = speakers[key]
            profile = Path(tmp) / str(int(speaker.lstrip("S")))
            user = Speaker(voice, profile)
            samples = listen.read_wav(path)
            before = listen.predict(frozen, samples, fast_decode.decode)
            after = tokens(user.predict(samples, fast_decode.decode), lang)
            if not count[speaker] and before != after:
                raise ValueError("Speaker history was not empty on the first utterance")
            ref = tokens(text, lang)
            a, b = edits(ref, before), edits(ref, after)
            try:
                skipped = user.correct(samples, text)
            except Unalignable:
                # This utterance still counts in both error totals.
                skipped = len(ref)
            size = profile.stat().st_size if profile.exists() else 0
            writer.writerow([lang, key, speaker, count[speaker], len(ref), a, b, skipped, size])
            count[speaker] += 1
            n += len(ref)
            base += a
            adapted += b
            peak = max(peak, size)
    print(
        f"{lang} {len(count)} speakers, frozen {base}/{n}, online {adapted}/{n}, peak {peak} bytes",
        file=sys.stderr,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "lang",
            "id",
            "speaker",
            "prior_clips",
            "reference",
            "frozen",
            "online",
            "skipped",
            "profile_bytes",
        ]
    )
    for lang in ("en", "zh"):
        if args.split == "dev":
            rows = subset(lang, "dev")
            speakers = {r[-1]: "460" if lang == "en" else "S0723" for r in rows}
        else:
            rows = holdout.records()
            if lang == "en":
                speakers = {r[-1]: r[-1].split("-")[0] for r in rows if r[2] == "en"}
            else:
                from .speakers import mapping

                speakers = mapping()
        run(rows, lang, speakers, writer)


if __name__ == "__main__":
    main()
