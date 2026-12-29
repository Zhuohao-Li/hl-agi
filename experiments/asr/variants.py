"""Optional English reductions for the word loop returned by listen.load."""

import numpy as np


def build(model):
    """Allow one final T/D or one internal AH to drop in a word.

    The voice discards stress, so AH only approximates a reduced vowel.
    The middle state of each three-state phone is independent of its
    neighbors. Recover those IDs from the canonical entries for "it",
    "and" and "a" without requiring the training dictionary at runtime.
    Keep the original neighboring states and word cost on each path.
    """
    lang, params, labels, words, penalty = model
    if lang != "en":
        raise ValueError("Expected an English voice")
    anchors = {
        key: path for key, path in zip(labels, words, strict=True) if key in ("it", "and", "a")
    }
    if any(len(anchors.get(k, ())) != n for k, n in (("it", 6), ("and", 9), ("a", 3))):
        raise ValueError("Expected canonical English entries for it, and, a")
    stops = {anchors["it"][-2], anchors["and"][-2]}
    schwa = anchors["a"][1]

    variants = {}
    for label, path, cost in zip(labels, words, penalty, strict=True):
        if " " in label or len(path) < 6:
            continue
        if path[-2] in stops:
            variants[label, path[:-3]] = cost
        for i in range(3, len(path) - 3, 3):
            if path[i + 1] == schwa:
                variants[label, path[:i] + path[i + 3 :]] = cost

    return (
        lang,
        params,
        [*labels, *(label for label, _ in variants)],
        [*words, *(path for _, path in variants)],
        np.array([*penalty, *variants.values()]),
    )
