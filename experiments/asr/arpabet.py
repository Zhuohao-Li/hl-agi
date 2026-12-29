"""Handwritten English pronunciations and spelling rules, usable without a cache.

An optional local CMUdict (Carnegie Mellon University) supplies extra words.
Dictionary terms: https://github.com/cmusphinx/cmudict/blob/master/LICENSE
"""

import re
from collections.abc import Iterable
from pathlib import Path

CMUDICT = Path(__file__).parents[2] / ".cache/asr/pronounce/cmudict.dict"
_NAMES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_DIGITS = (
    "Z IH R OW",
    "W AH N",
    "T UW",
    "TH R IY",
    "F AO R",
    "F AY V",
    "S IH K S",
    "S EH V AH N",
    "EY T",
    "N AY N",
)
_WORDS = """
a AH
an AE N
the DH AH
and AE N D
or AO R
of AH V
to T UW
in IH N
on AA N
off AO F
i AY
you Y UW
it IH T
is IH Z
are AA R
can K AE N
please P L IY Z
yes Y EH S
no N OW
hello HH AH L OW
world W ER L D
thank TH AE NG K
thanks TH AE NG K S
help HH EH L P
go G OW
stop S T AA P
start S T AA R T
left L EH F T
right R AY T
up AH P
down D AW N
turn T ER N
open OW P AH N
close K L OW Z
play P L EY
pause P AO Z
ten T EH N
"""


def digits() -> dict[str, tuple[str, ...]]:
    """The ten numeral labels, pronounced in English without stress markers."""
    return {str(n): tuple(phones.split()) for n, phones in enumerate(_DIGITS)}


def manual() -> dict[str, tuple[str, ...]]:
    """Small built-in vocabulary with lowercase English keys."""
    words = dict(zip(_NAMES, digits().values(), strict=True))
    for line in _WORDS.strip().splitlines():
        word, *phones = line.split()
        words[word] = tuple(phones)
    return words


# Match long spellings first. These approximate a reading for unfamiliar names.
_GROUPS = {
    "tion": "SH AH N",
    "igh": "AY",
    "tch": "CH",
    "sh": "SH",
    "ch": "CH",
    "th": "TH",
    "ph": "F",
    "ng": "NG",
    "ck": "K",
    "qu": "K W",
    "wh": "W",
    "ee": "IY",
    "ea": "IY",
    "oo": "UW",
    "ou": "AW",
    "ow": "AW",
    "oa": "OW",
    "oi": "OY",
    "oy": "OY",
    "ai": "EY",
    "ay": "EY",
    "au": "AO",
    "aw": "AO",
    "ar": "AA R",
    "or": "AO R",
    "er": "ER",
    "ir": "ER",
    "ur": "ER",
}
_LETTERS = {
    "a": "AE",
    "c": "K",
    "e": "EH",
    "h": "HH",
    "i": "IH",
    "j": "JH",
    "o": "AA",
    "q": "K",
    "u": "AH",
    "x": "K S",
}
_LONG = {"a": "EY", "e": "IY", "i": "AY", "o": "OW", "u": "UW"}


def _spell(word: str) -> tuple[str, ...]:
    word = word.replace("'", "")
    if word.startswith(("kn", "wr")):
        word = word[1:]
    silent_e = re.search("[aeiou][^aeiou]e$", word)
    phones = []
    i = 0
    while i < len(word):
        if silent_e and i == len(word) - 1:
            break
        group = next((word[i : i + n] for n in (4, 3, 2) if word[i : i + n] in _GROUPS), "")
        if group:
            phones.extend(_GROUPS[group].split())
            i += len(group)
            continue
        ch = word[i]
        if silent_e and i == silent_e.start():
            phones.append(_LONG[ch])
        elif ch in "cg" and word[i + 1 : i + 2] in ("e", "i", "y"):
            phones.append("S" if ch == "c" else "JH")
        elif ch == "y" and i:
            phones.append("IY" if i == len(word) - 1 else "IH")
        else:
            phones.extend(_LETTERS.get(ch, ch.upper()).split())
        i += 2 if ch not in _LONG and word[i + 1 : i + 2] == ch else 1
    return tuple(phones)


def lookup(words: Iterable[str], *, use_dictionary: bool = True) -> dict[str, tuple[str, ...]]:
    """Preserve input keys. Disable the dictionary for file-free pronunciation."""
    keys = {w: w.lower().replace("’", "'") for w in words}
    known = manual() | digits()
    wanted = {w for w in keys.values() if re.fullmatch("[a-z]+(?:'[a-z]+)*", w)} - known.keys()
    if use_dictionary and wanted and CMUDICT.is_file():
        with CMUDICT.open(encoding="utf-8") as stream:
            for line in stream:
                parts = line.partition("#")[0].split()
                if len(parts) < 2 or (key := parts[0].lower()) not in wanted:
                    continue
                known[key] = tuple(phone.rstrip("012") for phone in parts[1:])
                wanted.remove(key)
                if not wanted:
                    break
    known.update({word: _spell(word) for word in wanted})
    return {w: known[key] for w, key in keys.items() if key in known}
