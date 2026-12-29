"""Reopen Mandarin spellings that a one-character-per-sound lexicon discarded."""

import zlib
from collections import defaultdict


def pack(readings):
    """Group training characters by onset and final, never by transcript order."""
    groups = defaultdict(list)
    for ch, phones in sorted(readings.items()):
        if len(ch) != 1 or not ch.isalnum() or not phones:
            raise ValueError("expected individual characters with pronunciations")
        groups[phones].append(ch)
    text = " ".join("".join(chars) for chars in groups.values() if len(chars) > 1)
    return zlib.compress(text.encode(), 9)


def fit():
    from .mandarin_text import sentences
    from .pronounce import lexicon
    from .speech import tokens

    chars = sorted({ch for line in sentences() for ch in tokens(line, "zh")})
    return pack(lexicon(chars, "zh"))


def options(blob, lm, spellings, *, scale=8.0, limit=5):
    """Pay the original log-frequency difference before considering context."""
    alternatives = {}
    groups = zlib.decompress(blob).decode().split()
    present = {p[0] for p in spellings if len(p) == 1}
    for group in groups:
        choices = sorted(group, key=lm.unigram)[:limit]
        for original in group:
            if original in present:
                variants = [((original,), 0.0)]
                for ch in choices:
                    if ch != original:
                        diff = lm.unigram(ch) - lm.unigram(original)
                        variants.append(((ch,), scale * diff))
                alternatives[(original,)] = variants
    return alternatives
