"""Short-term vocabulary for the continuous zh/en wide voices.

Pass the original listen.load tuple and earlier Feedback to adapt. Decode the
returned snapshot before calling correct with the user's tokenized transcript.
Only the notes persist. The acoustic parameters and original word costs stay fixed.
"""

from collections import Counter
from functools import lru_cache
from math import log1p

import numpy as np

from . import arpabet, pronounce
from .feedback import Feedback


def correct(feedback: Feedback, tokens) -> None:
    """Remember one completed utterance. No acoustic evidence is recorded."""
    if isinstance(tokens, str):
        raise TypeError("Expected a sequence of tokens")
    parts = tuple(tokens)
    if any(not isinstance(t, str) or t.split() != [t] for t in parts):
        raise ValueError("Expected nonempty tokens without whitespace")
    if parts:
        # Use the same retention and serialized byte limits as voice corrections.
        feedback.observe(parts, np.empty((0, 32)), ())


def _recent(lines, width):
    """One vote per phrase per correction, halving every eight utterances."""
    counts = Counter()
    for age, line in enumerate(reversed(lines)):
        tokens = line.split()
        weight = 2 ** (-age / 8)
        for n in range(1, width + 1):
            spans = (tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
            for span in dict.fromkeys(spans):
                counts[span] += weight
    return counts.most_common(1024)


@lru_cache(maxsize=2)
def _states(lang, labels, paths):
    """Recover phone-state IDs from the base voice alone, including HLC2 context."""
    known = pronounce.lexicon([w for w in labels if " " not in w], lang)
    left, middle, right = {}, {}, {}
    for word, path in zip(labels, paths, strict=True):
        phones = known.get(word, ())
        if len(path) != 3 * len(phones):
            continue
        padded = (None, *phones, None)
        for i, phone in enumerate(phones):
            a, b, c = path[3 * i : 3 * i + 3]
            left[padded[i], phone] = a
            middle[phone] = b
            right[phone, padded[i + 2]] = c
    return left, middle, right


def _new_words(lang, labels, paths, missing):
    # No dictionary download on a user's correction. Without the local pinned
    # file we can still combine existing entries into new phrases.
    url, _ = pronounce.SOURCES[lang]
    if not missing or not (pronounce.CACHE / url.rsplit("/", 1)[1]).is_file():
        return {}
    left, middle, right = _states(lang, tuple(labels), tuple(paths))
    readings = pronounce.lexicon(sorted(missing), lang)
    if lang == "en":
        readings.update(arpabet.lookup(missing - readings.keys(), use_dictionary=False))
    extra = {}
    for word, phones in readings.items():
        padded = (None, *phones, None)
        path = []
        for i, phone in enumerate(phones):
            # Prefer the same neighboring phone, then the word boundary.
            a = left.get((padded[i], phone), left.get((None, phone)))
            b = middle.get(phone)
            c = right.get((phone, padded[i + 2]), right.get((phone, None)))
            if None in (a, b, c):
                break
            path.extend((a, b, c))
        else:
            if path:
                extra[word] = tuple(path)
    return extra


def adapt(model, feedback: Feedback):
    """Return a listen.predict snapshot using only previously corrected text."""
    lang, params, labels, paths, penalty = model
    if lang != feedback.lang:
        raise ValueError("Wrong feedback language")
    if not feedback.past:
        return model
    # Match the word insertion and frequency scales of phrases and english_words.
    width, insertion, scale = (4, 25, 8) if lang == "zh" else (2, -4, 9)
    recent = _recent(feedback.past, width)
    ids = {word: i for i, word in enumerate(labels)}
    missing = {word for span, _ in recent for word in span if word not in ids}
    extra = _new_words(lang, labels, paths, missing)
    names, words, costs = list(labels), list(paths), list(penalty)
    for span, votes in recent:
        text = " ".join(span)
        # A single correction competes with 1024 units of background evidence.
        # Common words keep their lower base cost.
        price = insertion * len(span) + scale * log1p(1024 / votes)
        if text in ids:
            i = ids[text]
            costs[i] = min(costs[i], price)
        elif all(w in ids or w in extra for w in span):
            path = tuple(s for w in span for s in (paths[ids[w]] if w in ids else extra[w]))
            names.append(text)
            words.append(path)
            costs.append(price)
    return lang, params, names, words, np.asarray(costs)
