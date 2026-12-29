"""English phone costs from articulatory constraints, with a 10 ms frame shift.

Each cost depends only on the measured signal. The numbers below describe
broad regions of the vowel space and cues for consonant production. No word,
speaker, recording, or training distribution is used by these rules.
"""

import numpy as np

# A diphthong starts in one vowel region and ends toward another.
GLIDES = {"AW": "UH", "AY": "front-glide", "EY": "IY", "OW": "UW", "OY": "front-glide"}
VOWELS = frozenset(
    ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"]
)
STOPS = frozenset(["P", "T", "K", "B", "D", "G"])
FRICATIVES = frozenset(["DH", "F", "HH", "S", "SH", "TH", "V", "Z", "ZH"])
RESONANTS = frozenset(["L", "M", "N", "NG", "R", "W", "Y"])
PHONES = VOWELS | STOPS | FRICATIVES | RESONANTS | {"CH", "JH"}


def expand(phones: tuple[str, ...]) -> tuple[str, ...]:
    """Return required frames. A decoder may dwell at any position in this path."""
    path = []
    for symbol in phones:
        p = symbol.rstrip("012")
        if p in GLIDES:
            path.extend((p, p, GLIDES[p]))
        elif p in VOWELS:
            path.extend((p, p, p))
        elif p in STOPS:
            path.extend(("closed+" if p in {"B", "D", "G"} else "closed", p))
        elif p in {"CH", "JH"}:
            path.extend(("closed" if p == "CH" else "closed+", p))
        elif p in PHONES or p == "SIL":
            path.extend((p, p))
        else:
            raise ValueError(f"Unknown English phone {symbol!r}")
    return tuple(path)


def _rise(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1)


def costs(features) -> dict[str, np.ndarray]:
    """Return finite, nonnegative frame costs in ARPAbet and closure states."""
    db = np.asarray(features["db"], dtype=np.float32)

    def field(name):
        a = np.asarray(features[name], dtype=np.float32)
        if a.ndim != 1 or a.shape != db.shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid speech feature {name}")
        return a

    field("db")
    f1, f2 = field("f1"), field("f2")
    v = _rise(field("voicing"), 0.25, 0.8)
    level = _rise(db, -30, -6)
    present = _rise(db, -45, -25)
    loud = _rise(db, -16, -3)
    edge = _rise(field("flux"), 0.06, 0.4)
    center = field("centroid")
    hiss = (
        _rise(field("high"), 0.03, 0.45)
        + _rise(field("zcr"), 0.12, 0.50)
        + _rise(center, 850, 2550)
    ) / 3
    # A faint hiss can still be a fully articulated fricative.
    noise = hiss * (1 - v) * _rise(db, -55, -35)
    result = {"SIL": 7 * _rise(db, -30, -9) + 3 * noise}

    # Tongue height primarily changes F1. F2 separates front from back and
    # rounded vowels. A missing formant supplies no directional evidence.
    def region(height, front):
        vertical = np.where(f1 > 0, np.maximum(abs(f1 - height) - 50, 0) / 150, 0.8)
        horizontal = np.where(f2 > 0, np.maximum(abs(f2 - front) - 100, 0) / 320, 0.8)
        return np.minimum(vertical, 3) + np.minimum(horizontal, 3)

    # Very strong, low-frequency energy may lack a stable autocorrelation
    # peak during a pitch change. Don't force those frames into fricatives.
    vowel = (4 - 2 * loud * (1 - hiss)) * (1 - v) + 3 * (1 - present) + 2 * (1 - level)
    # A weak or missing second resonance can leave the third peak labelled
    # F2. Open back vowels tolerate this when the spectral centroid stays low.
    back = np.where((f2 > 2350) & (center < 900), 0.5, 1.0)
    result.update(
        IY=vowel + region(350, 2200) - 0.5 * (1 - level),
        IH=vowel + region(450, 1950),
        EH=vowel + region(550, 1850),
        AE=vowel + region(700, 1750),
        AH=vowel + back * region(625, 1400),
        AA=vowel + back * region(750, 1150),
        AO=vowel + back * region(550, 900),
        UH=vowel + region(425, 1100),
        UW=vowel + 0.75 * region(325, 1150) + _rise(center, 425, 800),
        ER=vowel + region(475, 1350),
        AY=vowel + region(725, 1400),
        AW=vowel + region(725, 1450),
        EY=vowel + region(475, 2050),
        OY=vowel + region(525, 950),
        OW=vowel + region(450, 850),
    )
    # In /aɪ/ and /ɔɪ/ the offglide may only approach the front vowel
    # before the next consonant. It can also fade well below the nucleus.
    result["front-glide"] = vowel - (1 - level) + region(475, 1800)
    # /aɪ/ starts open, unlike a sustained /i/ or /ɪ/. Look back up to
    # 100 ms for a voiced open nucleus before accepting its short glide.
    opening = v * loud * _rise(f1, 425, 725)
    if len(db):
        recent = np.lib.stride_tricks.sliding_window_view(np.pad(opening, (10, 0)), 11).max(axis=1)
        result["front-glide"] += 1 - recent
    # Stress marks are absent. In a weak syllable AH can also denote schwa.
    result["AH"] = np.minimum(result["AH"], vowel - (1 - level) + region(475, 1500) + loud)

    # A sonorant maintains periodic excitation but is usually less intense
    # than an open vowel. Nasal coupling emphasizes the low resonance.
    resonant = 3 * (1 - v) + 3 * (1 - present) + 2 * hiss
    nasal = field("nasal") if "nasal" in features else 1 - _rise(center, 250, 850)
    nose = resonant + 2 * _rise(center, 500, 1000) + 0.5 * (1 - _rise(nasal, 0.1, 0.6)) + loud
    result.update(
        M=nose + 0.25 * region(275, 1050),
        N=nose + 0.25 * region(275, 1550),
        NG=nose + 0.25 * region(275, 1950),
        L=resonant + region(375, 1150) + loud,
        R=resonant + region(425, 1400),
        W=resonant + region(300, 850) + 0.5 * loud + _rise(nasal, 0.4, 0.8),
        Y=resonant + region(275, 2200) + loud,
    )

    # Sibilants need sustained high-frequency energy. Labial and dental
    # constrictions produce weaker, more diffuse noise than a grooved /s/.
    weak = 5 * (1 - _rise(db, -55, -35)) + 2 * loud
    turbulent = weak + 3 * v
    voiced = weak + 1.5 * (1 - v)
    result.update(
        S=turbulent + 4 * (1 - hiss),
        Z=voiced + 2 * (1 - hiss),
        SH=turbulent + 3 * (1 - hiss) + _rise(center, 2900, 3600),
        ZH=voiced + 2 * (1 - hiss) + _rise(center, 2900, 3600),
        F=turbulent + 2 * abs(hiss - 0.6) + level,
        V=voiced + 2 * abs(hiss - 0.25) + 2 * level,
        TH=turbulent + abs(hiss - 0.4),
        DH=voiced + 2 * abs(hiss - 0.15) + level,
        HH=turbulent + 2 * abs(hiss - 0.25),
    )
    # Stops have a quiet interval followed by a release. The burst is
    # usually brightest for the alveolar series and dullest for labials.
    result["closed"] = 5 * level + 2 * v + 2 * noise
    result["closed+"] = 4 * level + (1 - v)
    burst = 2 * (1 - edge) + 2 * loud + (1 - present)
    for unvoiced, voiced_phone, brightness in (("P", "B", 0.3), ("T", "D", 0.8), ("K", "G", 0.55)):
        release = burst + 2 * abs(hiss - brightness)
        result[unvoiced] = release + 2 * v
        result[voiced_phone] = release + (1 - v)
    result["CH"] = result["SH"]
    result["JH"] = result["ZH"]
    return {name: np.clip(values, 0, 10).astype(np.float32) for name, values in result.items()}
