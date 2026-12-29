"""Rebalance token length, frequency and phrase penalties of wide voices."""

import numpy as np


def penalties(lang, labels, original):
    n = np.array([len(phrase.split()) for phrase in labels])
    p = np.asarray(original, dtype=float)
    if n.shape != p.shape or (n < 1).any():
        raise ValueError("expected one cost per nonempty dictionary entry")
    if lang == "zh":
        # 25 per character plus 8 per nat -> 20 per character plus 10 per nat.
        result = 1.25 * p - 11.25 * n
    elif lang == "en":
        # Ease the frequency tax on unusual words and preserve short word pairs.
        result = -4 * n + (p + 4 * n) * (8 / 9) - 4 * (n - 1)
    else:
        raise ValueError("expected zh or en")
    return np.rint(128 * result) / 128
