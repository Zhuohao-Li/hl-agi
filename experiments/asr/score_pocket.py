"""Measure both portable voices with either NumPy or the equivalent C++ search."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from . import fast_decode, holdout, listen, pocket
from .score_voice import read_voice
from .speech import edits, tokens

_voice = lru_cache(maxsize=2)(read_voice)


def evaluate(task):
    (path, text, lang, key), native = task
    samples = listen.read_wav(path)
    search = fast_decode.decode if native else listen.decode
    outputs = [pocket.predict(_voice(lang, size), samples, search) for size in ("small", "wide")]
    reference = tokens(text, lang)
    return [lang, key, len(reference), *(edits(reference, guess) for guess in outputs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--numpy", action="store_true")
    args = parser.parse_args()
    tasks = [(row, not args.numpy) for row in holdout.records()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(evaluate, tasks))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["lang", "id", "reference", "small", "wide"])
    writer.writerows(rows)
    for lang in ("zh", "en"):
        group = [r for r in rows if r[0] == lang]
        print(lang, [sum(r[i] for r in group) for i in (2, 3, 4)], file=sys.stderr)


if __name__ == "__main__":
    main()
