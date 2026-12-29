"""Handwritten Mandarin pronunciation paths and frame mismatch costs.

One path state consumes at least one 10 ms frame. Repetitions specify minimum
durations, not recordings. Tone is left to the pitch-contour scorer.
"""

import re

import numpy as np

# Blunt articulatory landmarks, in Hz. F1 rises on opening the jaw, F2 on
# moving the tongue forward. Rounding lowers F2. Allow broad speaker variation.
_VOWEL_HZ = {
    "A": (800, 1400),
    "O": (500, 950),
    "E": (550, 1400),
    "EH": (550, 2000),
    "I": (320, 2400),
    "U": (350, 900),
    "V": (350, 2050),  # ü
    "AP": (400, 1650),  # apical vowel of zi, ci, si
    "RH": (370, 1350),  # retroflex vowel of zhi, chi, shi, ri
    "ER": (500, 1450),
}
VOWELS = frozenset(_VOWEL_HZ)

# Stops release into aspiration in p, t, k. Affricates contain a short
# closure followed by frication. X, SH and S are distinct sibilants.
# fmt: off
_ONSET = {
    "": "", "b": "B", "p": "B H H", "m": "M M", "f": "F F",
    "d": "D", "t": "D H H", "n": "N N", "l": "L L",
    "g": "G", "k": "G H H", "h": "H H",
    "j": "D X", "q": "D X X H", "x": "X X",
    "zh": "D SH", "ch": "D SH SH H", "sh": "SH SH", "r": "R R",
    "z": "D S", "c": "D S S H", "s": "S S",
}
_FINAL = {
    "a": "A A A", "o": "O O O", "e": "E E E", "ê": "EH EH EH",
    "ai": "A A EH I", "ei": "EH EH I I", "ao": "A A O U", "ou": "O O U U",
    "an": "A A N N", "ang": "A A NG NG", "en": "E E N N", "eng": "E E NG NG",
    "ong": "O U NG NG", "er": "ER ER ER",
    "i": "I I I", "ia": "I A A A", "io": "I O O", "ie": "I EH EH EH",
    "iao": "I A A O U", "iu": "I O O U", "ian": "I EH EH N", "in": "I I N N",
    "iang": "I A A NG", "ing": "I I NG NG", "iong": "I O U NG",
    "u": "U U U", "ua": "U A A A", "uo": "U O O O", "uai": "U A A EH I",
    "ui": "U EH I I", "uan": "U A A N", "un": "U E N N",
    "uang": "U A A NG", "ueng": "U E E NG",
    "v": "V V V", "ve": "V EH EH EH", "van": "V EH EH N", "vn": "V V N N",
}
# fmt: on


def expand(pinyin: str) -> tuple[str, ...]:
    """Expand one syllable. Accept ü, u: or v and an optional tone digit 0–5."""
    word = pinyin.strip().lower().replace("ü", "v").replace("u:", "v")
    word = re.sub("[0-5]$", "", word)
    if word in ("w", "y"):
        raise ValueError(f"Unknown Mandarin syllable: {pinyin!r}")
    if word in ("m", "n", "ng", "hm", "hng"):
        return (("H",) if word.startswith("h") else ()) + (word.lstrip("h").upper(),) * 3
    if word.startswith("y"):
        tail = word[1:]
        if tail.startswith("u"):
            word = "v" + tail[1:]
        else:
            word = tail if tail.startswith(("i", "v")) else "i" + tail
    elif word.startswith("w"):
        # The dictionary also lists the uncommon spelling wong.
        word = word[1:] if word in ("wu", "wong") else "u" + word[1:]
    onset = next((key for key in _ONSET if key and word.startswith(key)), "")
    final = word[len(onset) :]
    if onset in ("j", "q", "x") and final.startswith("u"):
        final = "v" + final[1:]
    if onset in ("n", "l") and final == "ue":
        final = "ve"
    final = {"iou": "iu", "uei": "ui", "uen": "un"}.get(final, final)
    if final not in _FINAL:
        raise ValueError(f"Unknown Mandarin syllable: {pinyin!r}")
    nucleus = _FINAL[final]
    if final == "i":
        if onset in ("z", "c", "s"):
            nucleus = "AP AP AP"
        if onset in ("zh", "ch", "sh", "r"):
            nucleus = "RH RH RH"
    return tuple((_ONSET[onset] + " " + nucleus).split())


def costs(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Measure nonnegative mismatch with each state, using only this recording."""
    db = features["db"]
    voice = features["voicing"]
    f1, f2 = features["f1"], features["f2"]
    high, centroid = features["high"], features["centroid"]
    zcr, flux = features["zcr"], features["flux"]

    def ramp(x, low, high):
        return np.clip((x - low) / (high - low), 0, 1)

    def outside(x, target, tolerance):
        return np.clip(np.abs(x - target) / tolerance - 0.5, 0, 2.5)

    speech = ramp(db, -45, -16)
    hiss = (ramp(high, 0.12, 0.55) + ramp(zcr, 0.15, 0.5)) / 2
    sound = 3 * (1 - voice) + 4 * (1 - speech) + 2 * hiss
    vowel = sound + 1.5 * ramp(-db, 10, 26)
    # Weak but sustained high-frequency friction still counts as speech.
    friction = hiss * ramp(db, -46, -24)
    result = {"SIL": speech * (4 + 3 * voice) + 3 * friction}
    # A loud low harmonic can masquerade as F1. A high spectral center
    # without sibilance still suggests an open mouth in such frames.
    openness = ramp(centroid, 450, 800) * (1 - hiss)
    low_peak = (f1 < 400) & (f2 < 1200)
    for state, (first, second) in _VOWEL_HZ.items():
        # Absent formants provide no evidence for vowel identity.
        first_error = np.where(f1 > 0, outside(f1, first, 180), 1)
        second_error = np.where(f2 > 0, outside(f2, second, 450), 1)
        error = first_error + second_error
        if state == "A":
            error = np.where(low_peak, np.minimum(error, 0.5 + 3 * (1 - openness)), error)
        else:
            error += openness
        result[state] = vowel + error

    # A nasal murmur is periodic, low in frequency and quieter than a vowel.
    nasal = sound + 2 * ramp(f1, 380, 750) + 2 * ramp(centroid, 500, 1400)
    nasal += ramp(db, -12, -2)
    result["M"] = nasal + 0.5 * outside(f2, 1150, 600)
    result["N"] = nasal + 0.5 * outside(f2, 1700, 600)
    result["NG"] = nasal + 0.5 * outside(f2, 1300, 600)
    result["R"] = np.minimum(result["RH"], 2 + 3 * (1 - hiss) + 4 * (1 - speech))
    result["L"] = sound + outside(f1, 400, 200) + outside(f2, 1550, 550)

    # A stop can be heard as a closure or a brief burst of changing energy.
    closure = ramp(db, -32, -7) * (2 + 3 * voice) + 2 * (1 - ramp(db, -50, -35))
    burst = 4 * (1 - ramp(flux, 0.08, 0.4)) + 2 * voice
    for state, center in (("B", 900), ("D", 2700), ("G", 1800)):
        result[state] = np.minimum(closure, burst + outside(centroid, center, 950)) + 4 * friction

    # The 4 kHz Nyquist limit weakens dental sibilants. Prefer broad ranges
    # to a hard threshold for distinguishing dental, palatal and retroflex.
    noise = 3 * voice + 5 * (1 - ramp(db, -52, -30))
    result["F"] = noise + outside(centroid, 1900, 1050) + 2 * ramp(db, -14, 0) + 2 * hiss
    result["H"] = noise + outside(centroid, 1550, 1000) + hiss
    for state, center in (("SH", 2200), ("X", 2850), ("S", 3200)):
        result[state] = noise + 2 * (1 - hiss) + outside(centroid, center, 1000)
    return {s: np.clip(c, 0, 10).astype(np.float32) for s, c in result.items()}
