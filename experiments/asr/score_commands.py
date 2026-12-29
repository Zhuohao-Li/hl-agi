"""Replay one shuffled split from empty memory, revealing each label after prediction."""

import argparse
import csv
import random
import sys
from collections import Counter

from . import acoustic, commands, fsdd, mswc
from .online_match import BUDGET, Templates

METHODS = commands.Prediction._fields
FIELDS = ("lang", "split", "index", "reference", *METHODS, "first", "updated", "memory_bytes")


def stream(lang: str, split: str):
    """Verify the local corpus and shuffle the selected clips independently per language."""
    if lang not in commands.WORDS or split not in ("dev", "test"):
        raise ValueError("Expected en/zh and dev/test")
    if lang == "zh":
        rows = [(p, w) for p, w, _, part in mswc.records() if part == split]
        per_word = 5 if split == "dev" else 10
    else:
        takes = range(45, 50) if split == "dev" else range(5)
        rows = [(p, w) for p, w, _, index in fsdd.records() if index in takes]
        per_word = 30
    expected = {word: per_word for word in commands.WORDS[lang]}
    if Counter(w for _, w in rows) != expected or len({p for p, _ in rows}) != len(rows):
        raise ValueError(f"Unexpected {lang} {split} command split")
    random.Random(2026).shuffle(rows)
    return rows


def run(lang, split, rows, writer):
    """One shared feedback stream for template-only and combined recognition."""
    memory = Templates()
    seen = set()
    correct, initial = Counter(), Counter()
    peak = changes = 0
    if not rows:
        raise ValueError("Empty command stream")
    for index, (path, reference) in enumerate(rows):
        samples = acoustic.read_wav(path)
        guesses = commands.predict(samples, lang, memory)
        first = reference not in seen
        seen.add(reference)
        for method, guess in guesses._asdict().items():
            correct[method] += guess == reference
            initial[method] += first and guess == reference
        # Both online methods see exactly the same corrections, including
        # confirmations. The rule-only prediction never consults this memory.
        updated = memory.correct(samples, reference)
        changes += updated
        size = len(memory.dump())
        if size > BUDGET:
            raise ValueError("Template memory exceeded its byte budget")
        peak = max(peak, size)
        writer.writerow([lang, split, index, reference, *guesses, int(first), int(updated), size])
    for name in METHODS:
        print(
            lang,
            split,
            name,
            f"correct={correct[name]}/{len(rows)} ({correct[name] / len(rows):.2%})",
            f"first={initial[name]}/{len(seen)}",
            f"updates={0 if name == 'rules' else changes}",
            f"bytes={0 if name == 'rules' else size}",
            f"peak={0 if name == 'rules' else peak}",
            file=sys.stderr,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=commands.WORDS, help="Default runs both languages")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args(argv)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    for lang in (args.lang,) if args.lang else commands.WORDS:
        run(lang, args.split, stream(lang, args.split), writer)


if __name__ == "__main__":
    main()
