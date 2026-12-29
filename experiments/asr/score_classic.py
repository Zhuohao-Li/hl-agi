"""Compare compression, test-time transforms and imported word associations."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from . import arpa, fast_decode, feature_adapt, holdout, lattice, listen, pocket
from .dictate import Dictation
from .rescore import rescore
from .score_speech import subset
from .speech import CACHE, edits, tokens

FIELDS = (
    "lang",
    "id",
    "reference",
    "pocket",
    "adapted",
    "dictate",
    "reduced",
    "official",
    "compact",
    "compact_reduced",
    "medium",
    "second_pass",
    "second_official",
)


@lru_cache(maxsize=1)
def _load(lang):
    full = Dictation(lang)
    reduced = Dictation(lang, voice=CACHE / f"{lang}-reduced.hlc")
    if full.frozen[0] != reduced.frozen[0] or full.frozen[2] != reduced.frozen[2]:
        raise ValueError("Compression changed recognition vocabulary")
    if lang == "zh":
        return full, reduced, None, None, None
    labels = full.voice[2]
    original = arpa.source(labels)
    middle = arpa.Associations((CACHE / "en.medium").read_bytes(), labels)
    tiny = arpa.Associations((CACHE / "en.arpa-bonus").read_bytes(), labels)
    return (
        full,
        reduced,
        arpa.Combined(full.lm, original),
        arpa.Combined(full.lm, tiny),
        arpa.Combined(full.lm, middle),
    )


def _predictions(engine, cost, *scorers):
    words, prices, spellings = engine.frozen
    arcs = lattice.arcs(cost, words, prices, n=16)
    return [
        rescore(arcs, cost[:, 0], spellings, lm, weight=6) if lm else None
        for lm in (engine.lm, *scorers)
    ]


def evaluate(row):
    path, text, lang, key = row
    full, reduced, official, compact, medium = _load(lang)
    wav = listen.read_wav(path)
    once = pocket.predict(full.voice, wav, fast_decode.decode)
    adapted, dictionary = feature_adapt.estimate(full.voice, wav)
    twice = []
    if dictionary is not None:
        words, prices, labels = dictionary
        twice = [w for i in fast_decode.decode(adapted, words, prices) for w in labels[i].split()]
    if full.tone:
        adapted = full.tone.transform(adapted, wav)[0]
    second, second_book = _predictions(full, adapted, official)
    base, book, tiny, middle = _predictions(full, full.observe(wav), official, compact, medium)
    smaller, both = _predictions(reduced, reduced.observe(wav), compact)
    ref = tokens(text, lang)
    return [
        lang,
        key,
        len(ref),
        *(
            edits(ref, y) if y is not None else ""
            for y in (once, twice, base, smaller, book, tiny, both, middle, second, second_book)
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "fresh"), default="dev")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.split == "fresh":
        from . import fresh

        data = fresh.records()
    elif args.split == "holdout":
        data = holdout.records()
    else:
        data = subset("zh", "dev") + subset("en", "dev")
    arpa.prepare()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(evaluate, data))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows)
    for lang in ("zh", "en"):
        group = [r for r in rows if r[0] == lang]
        print(
            lang,
            {
                f: sum(r[i] for r in group)
                for i, f in enumerate(FIELDS)
                if i >= 2 and group[0][i] != ""
            },
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
