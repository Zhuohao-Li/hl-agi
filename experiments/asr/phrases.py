"""Fit continuous Mandarin phrase paths using training transcripts alone."""

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .decode import decode
from .pronounce import lexicon
from .speech import tokens


@dataclass
class PhraseLexicon:
    words: list[tuple[int, ...]]
    spelling: list[tuple[str, ...]]
    penalty: np.ndarray

    def predict(self, cost):
        path = decode(cost, self.words, self.penalty)
        return [char for i in path for char in self.spelling[i]]


def _readings(model, characters):
    """Extend spellings only with phones already in the acoustic model."""
    table = {char: phones for char, phones, _ in model.entries}
    missing = set(characters).difference(table)
    if missing:
        # Reconstruct the numeric phone inventory from the same dictionary
        # used for training. Changing the acoustic state IDs would break it.
        names = lexicon(sorted(missing.union(table)), "zh")
        ids = {}
        for char, phones in table.items():
            for name, phone in zip(names[char], phones, strict=True):
                if ids.setdefault(name, phone) != phone:
                    raise ValueError("pronunciation dictionary and model disagree")
        for char in missing:
            if char in names and all(name in ids for name in names[char]):
                table[char] = tuple(ids[name] for name in names[char])
    return table


def _rank(lines, prior, total):
    # Rank by frequency times the log-ratio of joint to independent
    # probability per interior boundary. The half-count discounts rare spans.
    ranked = []
    for size in (2, 3, 4):
        counts = Counter(text[i : i + size] for text in lines for i in range(len(text) - size + 1))
        for text, count in counts.items():
            if count < 2 or not all(char in prior for char in text):
                continue
            joint = math.log(total / (count - 0.5))
            gain = sum(prior[char] for char in text) - joint
            if gain > 0:
                ranked.append((count * gain / (size - 1), text, joint))
    return sorted(ranked, key=lambda row: (-row[0], row[1]))


def mandarin(model, texts, limit=3000):
    """Keep a single-character fallback and up to limit uninterrupted phrases.

    The same pronunciation can have several spellings. Use its most frequent
    standalone spelling, but allow a different character within a phrase.
    Insertion and frequency costs were selected on a held training speaker.
    """
    if model.lang != "zh" or limit < 0:
        raise ValueError("expected a Mandarin model and a nonnegative phrase limit")
    lines = ["".join(tokens(t, "zh")) for t in texts]
    counts = Counter("".join(lines))
    total = sum(counts.values())
    phones = _readings(model, counts)
    prior = {char: math.log(total / n) for char, n in counts.items() if char in phones}
    if not prior:
        raise ValueError("no pronounceable training characters")

    paths = {}
    for char in sorted(prior, key=lambda ch: (prior[ch], ch)):
        paths.setdefault(phones[char], (char, prior[char]))
    if limit:
        budget = len(paths) + limit
        for _, text, joint in _rank(lines, prior, total):
            path = tuple(p for char in text for p in phones[char])
            paths.setdefault(path, (text, joint))
            if len(paths) >= budget:
                break

    words = [tuple(3 * p + j for p in seq for j in (1, 2, 3)) for seq in paths]
    spelling = [tuple(text) for text, _ in paths.values()]
    penalty = np.array([25 * len(text) + 8 * cost for text, cost in paths.values()])
    return PhraseLexicon(words, spelling, penalty)
