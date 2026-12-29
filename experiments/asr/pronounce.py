"""Pronunciation units for training, from two pinned plain-text dictionaries.

CMUdict, Carnegie Mellon University (BSD-style terms)
https://github.com/cmusphinx/cmudict/blob/74790861f652b15e4ac49015a90074ad62a27690/LICENSE

pinyin-data 0.16.2, mozillazg (MIT)
https://github.com/mozillazg/pinyin-data/blob/5294a278fbb187bd8fe966b7e83151e0416f22b3/LICENSE
"""

import re
import unicodedata
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "pronounce"
SOURCES = {
    "en": (
        (
            "https://raw.githubusercontent.com/cmusphinx/cmudict/"
            "74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict"
        ),
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
    ),
    "zh": (
        (
            "https://raw.githubusercontent.com/mozillazg/pinyin-data/"
            "5294a278fbb187bd8fe966b7e83151e0416f22b3/pinyin.txt"
        ),
        "5242bb4fb1efe352a9eeda8276c00cb6a503560f2c4a579382e9e2691e9846dc",
    ),
}


def _dictionary(lang: str) -> str:
    url, digest = SOURCES[lang]
    path = CACHE / url.rsplit("/", 1)[1]
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Pronunciation dictionary SHA-256 mismatch: {path}")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data.decode("utf-8")


def _mandarin(pinyin: str) -> tuple[str, ...]:
    # Strip the four tones, retaining the diaeresis in e.g. nǚ.
    decomposed = unicodedata.normalize("NFD", pinyin)
    syllable = "".join(c for c in decomposed if c not in "\u0304\u0301\u030c\u0300")
    syllable = syllable.replace("u\u0308", "v")
    # Zero-initial spellings share finals with syllables that have an initial.
    if syllable.startswith("y"):
        tail = syllable[1:]
        if tail.startswith("u"):
            return ("v" + tail[1:],)
        if tail.startswith("i"):
            return (tail,)
        return ({"ou": "iu", "ong": "iong"}.get(tail, "i" + tail),)
    if syllable.startswith("w"):
        tail = syllable[1:]
        return ({"u": "u", "ei": "ui", "en": "un"}.get(tail, "u" + tail),)
    match = re.fullmatch(r"(zh|ch|sh|[bpmfdtnlgkhjqxrzcs])(.+)", syllable)
    if not match:
        return (syllable,)
    initial, final = match.groups()
    if initial in {"j", "q", "x"} and final.startswith("u"):
        final = "v" + final[1:]
    return initial, final


def lexicon(tokens: list[str], lang: str) -> dict[str, tuple[str, ...]]:
    """Map a training vocabulary to units. Skip unknowns and use the first pronunciation.

    English keys are lower-case words with optional apostrophes, values unstressed
    ARPAbet. Mandarin keys are individual characters, values a Pinyin initial
    (if any) and a toneless final. The letter v denotes ü.
    """
    if lang not in SOURCES:
        raise ValueError("lang must be 'zh' or 'en'")
    if not tokens:
        return {}
    lines = _dictionary(lang).splitlines()
    wanted = set(tokens)
    result = {}
    if lang == "en":
        for line in lines:
            word, _, rest = line.partition(" ")
            if word in wanted and re.fullmatch("[a-z']+", word):
                phones = rest.partition("#")[0].split()
                if phones:
                    result[word] = tuple(phone.rstrip("012") for phone in phones)
    else:
        codes = {f"U+{ord(token):04X}": token for token in wanted if len(token) == 1}
        for line in lines:
            code, _, rest = line.partition(":")
            if code in codes:
                first = rest.partition("#")[0].partition(",")[0].strip()
                if first:
                    result[codes[code]] = _mandarin(first)
    return {token: result[token] for token in tokens if token in result}


if __name__ == "__main__":
    for language in SOURCES:
        _dictionary(language)
        print(f"Verified {language} dictionary in {CACHE}")
