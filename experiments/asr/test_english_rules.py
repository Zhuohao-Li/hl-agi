"""Check synthetic articulatory contrasts without recordings or a training corpus."""

import numpy as np
import pytest

from experiments.asr.english_rules import PHONES, VOWELS, costs, expand


def artificial():
    # Silence, a front vowel, an open back vowel, hiss, a nasal and a dark /u/.
    return {
        "db": [-80, 0, 0, -20, -12, 0],
        "voicing": [0, 1, 1, 0, 1, 1],
        "f1": [0, 350, 750, 0, 275, 325],
        "f2": [0, 2200, 1150, 0, 1550, 950],
        "centroid": [0, 950, 950, 3300, 275, 350],
        "nasal": [0, 0.3, 0.05, 0, 0.85, 0.6],
        "high": [0, 0.1, 0, 0.8, 0, 0],
        "zcr": [0, 0.2, 0.25, 0.75, 0.06, 0.08],
        "flux": [0, 0.1, 0.1, 0.4, 0.2, 0.1],
    }


def test_contrasts():
    c = costs(artificial())
    assert c["SIL"][0] == 0 < c["IY"][0]
    assert c["IY"][1] < c["AA"][1]
    assert c["AA"][2] < c["IY"][2]
    assert c["S"][3] < min(c["N"][3], c["SIL"][3], c["closed"][3])
    assert c["N"][4] < min(c["S"][4], c["AA"][4])
    assert c["UW"][5] < c["IY"][5]


def test_every_phone_has_finite_costs_and_duration():
    c = costs(artificial())
    assert len(PHONES) == 39
    assert PHONES <= c.keys()
    for phone in PHONES:
        path = expand((phone,))
        assert len(path) == (3 if phone in VOWELS else 2)
        assert set(path) <= c.keys()
    for values in c.values():
        assert values.dtype == np.float32
        assert values.shape == (6,)
        assert np.all((0 <= values) & (values <= 10))


def test_diphthongs_stops_and_stress():
    assert expand(()) == ()
    assert expand(("AY1", "T")) == expand(("AY", "T"))
    first, _, last, closure, release = expand(("AY", "T"))
    assert first != last
    assert closure != release
    with pytest.raises(ValueError, match="phone"):
        expand(("missing",))


def test_missing_resonances_and_bad_inputs():
    f = artificial()
    del f["nasal"]
    assert np.isfinite(costs(f)["ER"]).all()
    f["f1"] = [np.nan] * 6
    with pytest.raises(ValueError, match="f1"):
        costs(f)
    f["f1"] = [100]
    with pytest.raises(ValueError, match="f1"):
        costs(f)
