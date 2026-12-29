"""Pronunciation and frame-cost checks with synthetic observations only."""

import numpy as np
import pytest

from experiments.asr.articulation import HOP, measure
from experiments.asr.mandarin_rules import VOWELS, costs, expand


def test_aspiration_and_apical_vowels():
    assert expand("da4") == ("D", "A", "A", "A")
    assert expand("ta1") == ("D", "H", "H", "A", "A", "A")
    assert expand("zhi1") == ("D", "SH", "RH", "RH", "RH")
    assert expand("zi3") == ("D", "S", "AP", "AP", "AP")
    assert expand("ji1") == ("D", "X", "I", "I", "I")


def test_rounded_vowels_and_tone_independence():
    assert expand("xue2") == ("X", "X", "V", "EH", "EH", "EH")
    assert expand("lv4") == expand("lü4") == expand("Lu:4") != expand("lu4")
    assert expand("nüe4") == expand("nue4")
    assert expand("ju1") == expand("jv1")
    assert expand("yun2") == expand("vn")
    assert all(expand(f"ma{tone}") == expand("ma") for tone in range(6))


def test_glides_and_contractions():
    for left, right in (
        ("wu", "u"),
        ("wo", "uo"),
        ("wei", "ui"),
        ("wen", "un"),
        ("you", "iu"),
        ("ya", "ia"),
        ("yi", "i"),
        ("yong", "iong"),
        ("yuan", "van"),
        ("liu", "liou"),
        ("gui", "guei"),
        ("lun", "luen"),
    ):
        assert expand(left) == expand(right)


@pytest.mark.parametrize("text", ["", "y", "w", "zh", "3", "da6", "ni3hao3", "wat"])
def test_unknown_syllable(text):
    with pytest.raises(ValueError):
        expand(text)


def test_silent_audio_and_state_coverage():
    result = costs(measure(np.zeros(3 * HOP)))
    assert np.all(result["SIL"] == 0)
    assert VOWELS <= result.keys()
    syllables = (
        "ba pa ma fa da ta na la ga ka ha ji qi xi zhi chi shi ri zi ci si "
        "ang er o e a ai ie u v ng hm hng"
    )
    states = {state for syllable in syllables.split() for state in expand(syllable)}
    assert states == result.keys() - {"SIL"}
    for state in states:
        assert result[state].dtype == np.float32
        assert result[state].shape == (3,)
        assert np.all((result[state] > 0) & (result[state] <= 10))


def test_formants_and_hiss():
    # /a/, /i/, /u/ and a quiet but sustained high-frequency fricative.
    result = costs(
        {
            "db": np.array([0, -3, -3, -24]),
            "voicing": np.array([1, 1, 1, 0]),
            "f1": np.array([800, 320, 350, 0]),
            "f2": np.array([1400, 2400, 900, 0]),
            "centroid": np.array([850, 400, 380, 3200]),
            "high": np.array([0, 0.05, 0, 0.8]),
            "zcr": np.array([0.12, 0.1, 0.1, 0.6]),
            "flux": np.zeros(4),
        }
    )
    for i, phone in enumerate(("A", "I", "U")):
        assert result[phone][i] < 1
        assert result["SIL"][i] >= 4
        assert result["S"][i] >= 4
        for other in {"A", "I", "U"} - {phone}:
            assert result[phone][i] < result[other][i]
    assert result["S"][3] < 1
    assert min(result[p][3] for p in ("D", "A", "SIL")) >= 4
