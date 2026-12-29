"""Estimate missing English pronunciations for forced alignment only.

Look up possible roots in the same pinned CMUdict as the exact vocabulary.
Use simple spelling rules when no root matches. These guesses let us align
whole training utterances but never enter the recognition vocabulary.
"""

import re

from .pronounce import lexicon

# fmt: off
VOWELS = {"a": "AE", "e": "EH", "i": "IH", "o": "AA", "u": "AH", "y": "IY"}
LONG = {"a": "EY", "e": "IY", "i": "AY", "o": "OW", "u": "UW"}
SPELLINGS = {
    "tion": "SH AH N", "sion": "ZH AH N", "ture": "CH ER", "ous": "AH S",
    "eigh": "EY", "igh": "AY", "air": "EH R", "ear": "IH R", "eer": "IH R",
    "ar": "AA R", "er": "ER", "ir": "ER", "or": "AO R", "ur": "ER",
    "ch": "CH", "sh": "SH", "ph": "F", "th": "TH", "kn": "N", "wr": "R",
    "ng": "NG", "ck": "K", "qu": "K W", "wh": "W", "gh": "G",
    "ie": "IY", "ee": "IY", "ea": "IY", "ai": "EY", "ay": "EY", "ew": "UW",
    "oo": "UW", "oe": "OW", "ow": "OW", "oa": "OW", "au": "AO", "oi": "OY",
    "oy": "OY", "ou": "AW", "ei": "EY", "ey": "IY", "aw": "AO",
    "b": "B", "c": "K", "d": "D", "f": "F", "g": "G", "h": "HH", "j": "JH",
    "k": "K", "l": "L", "m": "M", "n": "N", "p": "P", "q": "K", "r": "R",
    "s": "S", "t": "T", "v": "V", "w": "W", "x": "K S", "z": "Z", **VOWELS,
}
PREFIX = {
    "un": "AH N", "dis": "D IH S", "re": "R IY", "in": "IH N", "sub": "S AH B", "over": "OW V ER",
}
SUFFIX = {
    "ly": "L IY", "ing": "IH NG", "in": "IH N", "ful": "F AH L", "ness": "N AH S",
    "ish": "IH SH", "eth": "AH TH", "less": "L AH S", "est": "AH S T", "er": "ER",
    "let": "L AH T", "ical": "IH K AH L", "ism": "IH Z AH M", "y": "IY",
    "'d": "D", "'ll": "L", "'ve": "V", "able": "AH B AH L",
}
# fmt: on
VOICELESS = {"P", "T", "K", "F", "TH"}
SIBILANT = {"S", "Z", "SH", "ZH", "CH", "JH"}


def regular(base, ending):
    """Choose the inflection from the final sound of the root."""
    last = base[-1]
    if ending in ("s", "'s", "es"):
        if last in SIBILANT:
            return base + ("IH", "Z")
        return base + ("S" if last in VOICELESS else "Z",)
    if ending == "ed":
        if last in {"D", "T"}:
            return base + ("IH", "D")
        return base + ("T" if last in VOICELESS | {"S", "SH", "CH"} else "D",)
    return base + tuple(SUFFIX[ending].split())


def _roots(word):
    """Yield candidate root words, prefix and suffix in preference order."""
    for ending in ("'s", "s", "es", "ed", *SUFFIX):
        if not word.endswith(ending):
            continue
        stem = word[: -len(ending)]
        if len(stem) < 3:
            continue
        yield (stem,), "", ending
        yield (stem + "e",), "", ending
        if stem.endswith("i"):
            yield (stem[:-1] + "y",), "", ending
        if stem[-1] == stem[-2]:
            yield (stem[:-1],), "", ending
    for prefix in PREFIX:
        if word.startswith(prefix):
            yield (word[len(prefix) :],), prefix, ""
    for k in range(3, len(word) - 2):
        yield (word[:k], word[k:]), "", ""


def spell(word):
    """Greedy letter clusters for a lower-case token, including possessives."""
    if word.endswith("'s"):
        return regular(spell(word[:-2]), "'s")
    word = word.replace("'", "")
    phones = []
    while word:
        if word == "e" and phones:
            break
        if word.startswith(("ce", "ci", "cy")):
            part, phone = "c", "S"
        elif word.startswith(("ge", "gi", "gy")):
            part, phone = "g", "JH"
        elif re.fullmatch(r"[aeiou][^aeiouy]e", word):
            part = word[0]
            phone = LONG[part]
        else:
            part = next(word[:n] for n in (4, 3, 2, 1) if word[:n] in SPELLINGS)
            phone = SPELLINGS[part]
        phones.extend(phone.split())
        word = word[len(part) :]
        if len(part) == 1 and part not in VOWELS and word.startswith(part):
            word = word[1:]
    return tuple(phones)


def supplement_english(missing: set[str]) -> dict[str, tuple[str, ...]]:
    """Batch the CMUdict queries for roots outside the training vocabulary."""
    candidates = {root for word in missing for roots, _, _ in _roots(word) for root in roots}
    cmu = lexicon(sorted(candidates), "en")
    guesses = {}
    for word in sorted(missing):
        for roots, prefix, ending in _roots(word):
            if all(root in cmu for root in roots):
                base = tuple(p for root in roots for p in cmu[root])
                if prefix:
                    base = tuple(PREFIX[prefix].split()) + base
                guesses[word] = regular(base, ending) if ending else base
                break
        else:
            guesses[word] = spell(word)
    return guesses
