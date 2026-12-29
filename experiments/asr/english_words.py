"""Build an English word loop from training transcripts and a frozen phone inventory."""

from collections import Counter
from collections.abc import Iterable
from itertools import chain
from types import SimpleNamespace

import numpy as np

from .language import Lexicon, fit_pairs
from .pronounce import lexicon
from .speech import tokens


def english(model, texts: Iterable[str], limit: int = 4000) -> Lexicon:
    """Keep frequent pronounceable words and up to 512 pairs within utterances.

    Pass English training transcripts with the development speaker excluded.
    The acoustic checkpoint stores numeric phone IDs. Recover the mapping
    from its exact CMUdict entries without renumbering or fitting new states.
    """
    if model.lang != "en" or not 1 <= limit <= 65536:
        raise ValueError("Expected an English model and a vocabulary limit between 1 and 65536")
    utterances = [tokens(text, "en") for text in texts]
    counts = Counter(chain.from_iterable(utterances))
    dictionary = lexicon(sorted(set(counts).union(word for word, _, _ in model.entries)), "en")
    ids = {}
    for word, seq, _ in model.entries:
        for phone, i in zip(dictionary.get(word, ()), seq, strict=True):
            if ids.setdefault(phone, i) != i:
                raise ValueError("CMUdict and model phone IDs disagree")

    # Choose before sorting alphabetically so ties at both stages are deterministic.
    usable = [w for w in counts if w in dictionary and all(p in ids for p in dictionary[w])]
    selected = sorted(usable, key=lambda w: (-counts[w], w))[:limit]
    if not selected:
        raise ValueError("No training words with supported pronunciations")
    entries = [(w, tuple(ids[p] for p in dictionary[w]), counts[w]) for w in sorted(selected)]
    freq = np.array([n for _, _, n in entries], dtype=float)
    words = [tuple(3 * p + j for p in seq for j in (1, 2, 3)) for _, seq, _ in entries]
    loop = SimpleNamespace(lang="en", entries=entries, words=words, prior=np.log(freq.sum() / freq))
    return Lexicon(loop, fit_pairs(entries, utterances, limit=512), penalties=(-4, 9))
