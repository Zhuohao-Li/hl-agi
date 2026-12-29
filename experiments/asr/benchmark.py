"""Rebuild the tiny dictionaries from enrollment audio. Evaluate held-out speakers/clips."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from . import cantonese, fsdd, mswc
from .acoustic import read_wav
from .book import Book, encode
from .match import distances, uniform_distances


def dataset(corpus):
    for path, word, speaker, split in corpus:
        yield encode(read_wav(path)), word, speaker, split


def english():
    for path, label, speaker, rep in fsdd.records():
        if rep < 5:
            yield path, label, speaker, "test"
        elif rep >= 45:
            yield path, label, speaker, "dev"
        elif rep < 8:
            yield path, label, speaker, "enroll"


def enroll(book, samples, tag, shots):
    added = Counter()
    for code, label, speaker, split in samples:
        # English shots are per speaker. Recognition never sees the speaker ID.
        key = f"en-{speaker}" if tag == "en" else tag
        if split == "enroll" and added[label, key] < shots:
            book.teach(label, code, key)
            added[label, key] += 1


def run(output, export=None):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["corpus", "split", "method", "templates", "book_bytes", "correct", "total"])

    def report(corpus, samples, split, name, book, predict):
        queries = [(x, label) for x, label, _, group in samples if group == split]
        correct = sum(predict(x) == label for x, label in queries)
        writer.writerow(
            [corpus, split, name, len(book.items), len(book.dump()), correct, len(queries)]
        )

    def score(corpus, samples, split, name, book):
        report(corpus, samples, split, name, book, lambda x: book.rank(x)[0][0])

    en = list(dataset(english()))
    zh = list(dataset(mswc.records()))
    yue = list(dataset(cantonese.records()))
    combined = Book()
    for tag, samples, shots in [("zh", zh, 10), ("en", en, 3)]:
        refs = [(x, label) for x, label, _, group in samples if group == "enroll"]
        for mode, method in [("uniform", uniform_distances), ("dtw", distances)]:
            match = [
                refs[np.argmin(method(x, [z for z, _ in refs]))][1] == label
                for x, label, _, split in samples
                if split == "dev"
            ]
            writer.writerow([tag, "dev", mode, len(refs), "", sum(match), len(match)])
        book = Book()
        enroll(book, samples, tag, shots)
        score(tag, samples, "dev", "compact", book)
        score(tag, samples, "test", "compact", book)
        enroll(combined, samples, tag, shots)

    # One bilingual dictionary. No language or accent hint on the query.
    for tag, samples in [("zh", zh), ("en", en), ("yue", yue)]:
        score(tag, samples, "test", "before_yue", combined)
    enroll(combined, yue, "yue", 1)
    for tag, samples in [("zh", zh), ("en", en), ("yue", yue)]:
        score(tag, samples, "test", "after_yue", combined)
        report(
            tag, samples, "test", "tagged", combined, lambda x, tag=tag: combined.rank(x, tag)[0][0]
        )
    if export:
        if export.exists():
            raise FileExistsError(f"Choose a new path for the demo dictionary: {export}")
        combined.save(export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Optional local demo dictionary")
    args = parser.parse_args()
    run(sys.stdout, args.export)


if __name__ == "__main__":
    main()
