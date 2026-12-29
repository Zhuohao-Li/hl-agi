"""Conservative Mandarin homophone corrections from training transcripts alone."""

import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

from . import mandarin_text, pinyin_rules
from .speech import tokens

RATIO = 50


@dataclass(frozen=True)
class Index:
    sounds: dict[str, str]
    counts: Counter[str]
    winners: dict[tuple[str, str], str]
    corpus: str


def build() -> Index:
    """Index first dictionary readings without tones. Unknowns break pairs."""
    sounds = {
        char: syllable[:-1]
        for char, syllable in pinyin_rules.entries().items()
        if len(char) == 1 and not char.isascii() and re.fullmatch("[a-z]+[1-5]", syllable)
    }
    lines = ["".join(tokens(line, "zh")) for line in mandarin_text.sentences()]
    counts = Counter(
        a + b for line in lines for a, b in pairwise(line) if a in sounds and b in sounds
    )
    winners = {}
    for pair, count in counts.items():
        if count < RATIO:
            continue
        key = sounds[pair[0]], sounds[pair[1]]
        if key not in winners or count > counts[winners[key]]:
            winners[key] = pair
    # Newlines prevent cross-utterance matches. Check only the few proposed
    # substitutions instead of retaining every four-character span in a set.
    return Index(sounds, counts, winners, "\n".join(lines))


def _protected(tokens, position, corpus):
    """Any observed phrase of length >= 4 covers this position with a four-gram."""
    for start in range(max(0, position - 3), min(position + 1, len(tokens) - 3)):
        span = tokens[start : start + 4]
        if all(len(c) == 1 and c.isalnum() for c in span) and "".join(span) in corpus:
            return True
    return False


def correct(tokens: list[str], index: Index) -> list[str]:
    """Replace strongly supported homophone pairs without cascading changes."""
    choices = []
    for i, (a, b) in enumerate(pairwise(tokens)):
        if a not in index.sounds or b not in index.sounds:
            continue
        target = index.winners.get((index.sounds[a], index.sounds[b]))
        if target is None or target == a + b:
            continue
        ratio = index.counts[target] / (1 + index.counts[a + b])
        if ratio >= RATIO:
            choices.append((ratio, i, target))

    result = tokens.copy()
    taken = set()
    for _, start, target in sorted(choices, reverse=True):
        if start in taken or start + 1 in taken:
            continue
        if any(
            char != tokens[i] and _protected(tokens, i, index.corpus)
            for i, char in enumerate(target, start)
        ):
            continue
        result[start : start + 2] = target
        taken.update((start, start + 1))
    return result
