"""A compact dictionary prior and optional shortcuts for frequent adjacent words."""

import math
import zlib
from collections import Counter
from itertools import pairwise

import numpy as np

from .decode import decode


def fit_pairs(entries, training_tokens, limit=512):
    """Estimate pair discounts on complete tokenized training utterances only."""
    if len(entries) > 65536 or limit < 0:
        raise ValueError("pair IDs must fit in two bytes and the limit must be nonnegative")
    index = {word: i for i, (word, _, _) in enumerate(entries)}
    frequency = [int(n) for _, _, n in entries]
    counts = Counter(
        (index[left], index[right])
        for text in training_tokens
        for left, right in pairwise(text)
        if left in index and right in index
    )
    total = sum(frequency)
    ranked = []
    for (a, b), n in counts.items():
        if n < 2:
            continue
        # Discount singleton evidence, temper unreliable rare-word ratios.
        association = math.log1p((n - 0.5) * total / ((frequency[a] + 10) * (frequency[b] + 10)))
        if association >= 0.15:
            ranked.append((n * association, a, b, association))
    selected = sorted(ranked, reverse=True)[:limit]
    # Each pair uses two little-endian uint16 indices and one Q4 strength.
    # Put strengths after the ID table so the two parts can be read as arrays.
    ids = np.array([(a, b) for _, a, b, _ in selected], dtype="<u2")
    strength = bytes(min(255, round(w * 16)) for *_, w in selected)
    return zlib.compress(ids.tobytes() + strength, 9)


class Lexicon:
    """Shared-prefix search over ordinary words and optional two-word phrases.

    Each phrase consumes both pronunciations consecutively, with no interior
    pause. This restricts bonuses to disjoint pairs. Ordinary independent
    words remain available, including all paths that contain a pause.
    """

    def __init__(self, model, payload=None, penalties=None):
        if penalties is None:
            penalties = (14, 10) if model.lang == "zh" else (-4, 8)
        insertion, lm = penalties
        self.words = list(model.words)
        self.spelling = [(word,) for word, _, _ in model.entries]
        self.penalty = insertion + lm * model.prior
        if not payload:
            return
        try:
            data = zlib.decompress(payload)
        except zlib.error as exc:
            raise ValueError("invalid pair compression") from exc
        if len(data) % 5:
            raise ValueError("invalid pair data")
        n = len(data) // 5
        ids = np.frombuffer(data, "<u2", 2 * n).reshape(-1, 2)
        if (ids >= len(self.words)).any():
            raise ValueError("pair index out of range")
        weight = np.frombuffer(data, "u1", n, 4 * n).astype(float) / 16
        self.penalty = np.r_[self.penalty, self.penalty[ids].sum(1) - 6 * weight]
        for a, b in ids:
            self.words.append(model.words[a] + model.words[b])
            self.spelling.append(self.spelling[a] + self.spelling[b])

    def predict(self, cost):
        path = decode(cost, self.words, self.penalty)
        return [token for i in path for token in self.spelling[i]]
