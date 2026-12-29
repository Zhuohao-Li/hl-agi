import numpy as np
import pytest

from experiments.asr import fit_speech, pronounce
from experiments.asr.g2p import regular, spell, supplement_english


def test_inflections_depend_on_the_last_phone():
    assert regular(("T", "AE", "P"), "s") == ("T", "AE", "P", "S")
    assert regular(("D", "AO", "G"), "'s") == ("D", "AO", "G", "Z")
    assert regular(("B", "AH", "S"), "es") == ("B", "AH", "S", "IH", "Z")
    assert regular(("M", "EH", "L", "T"), "ed") == ("M", "EH", "L", "T", "IH", "D")
    assert regular(("K", "IH", "S"), "ed") == ("K", "IH", "S", "T")


def test_stem_recovery_and_spelling_fallback(monkeypatch):
    data = "run R AH1 N\nhappy HH AE1 P IY0\nname N EY1 M\nsun S AH1 N\nrise R AY1 Z\n"
    monkeypatch.setattr(pronounce, "_dictionary", lambda lang: data)
    assert supplement_english({"running", "happily", "named", "unhappy", "sunrise", "shook"}) == {
        "running": ("R", "AH", "N", "IH", "NG"),
        "happily": ("HH", "AE", "P", "IY", "L", "IY"),
        "named": ("N", "EY", "M", "D"),
        "unhappy": ("AH", "N", "HH", "AE", "P", "IY"),
        "sunrise": ("S", "AH", "N", "R", "AY", "Z"),
        "shook": ("SH", "UW", "K"),
    }
    assert spell("craze") == ("K", "R", "EY", "Z")
    assert spell("bee's") == ("B", "IY", "Z")


def test_supplement_only_affects_alignment(monkeypatch):
    data = "read R IY1 D\nread(2) R EH1 D\n"
    monkeypatch.setattr(pronounce, "_dictionary", lambda lang: data)
    monkeypatch.setattr(fit_speech, "read_wav", lambda path: path)
    monkeypatch.setattr(fit_speech, "frames", lambda _: np.zeros((50, fit_speech.D), np.float32))
    rows = [("a", "READ"), ("b", "READ READING")]
    baseline, entries, examples = fit_speech.training_data(rows, "en")
    assert baseline == ["D", "IY", "R"]
    assert entries == [("read", (2, 1, 0), 2)]
    assert len(examples) == 1
    phones, entries, examples = fit_speech.training_data(rows, "en", supplement=True)
    assert phones == ["D", "IH", "IY", "NG", "R"]
    assert entries == [("read", (4, 2, 0), 2)]
    assert len(examples) == 2
    # Eight phones, each with three states. Silence at both ends and between words.
    path = examples[1][1]
    assert np.count_nonzero(path) == 24
    assert np.flatnonzero(path == 0).tolist() == [0, 10, 26]


def test_supplement_is_english_only():
    with pytest.raises(ValueError, match="English"):
        fit_speech.training_data([], "zh", supplement=True)
