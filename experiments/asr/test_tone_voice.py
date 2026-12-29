"""Synthetic checks for pitch-conditioned Mandarin decoding."""

import numpy as np
import pytest

from experiments.asr import listen
from experiments.asr.tone_voice import ToneVoice, fit


def _model(chars):
    mean = np.zeros((1, 7, 39), dtype="f")
    params = mean, np.ones_like(mean), np.ones((1, 7), dtype="f")
    words = [(1, 2, 3, 4, 5, 6)] * len(chars)
    return "zh", params, list(chars), words, np.zeros(len(chars))


def _vowel():
    return np.sin(2 * np.pi * 150 * np.arange(2400) / 8000)


def test_only_vowel_states_change_and_tone_breaks_a_homophone_tie():
    model = _model("妈麻吗")
    table = np.zeros((13, 5, 3))
    table[:, 1] = [-0.25, -0.5, -0.75]
    voice = ToneVoice(model, [0, 1, 0, 2, 0, 5], table)
    cost = np.ones((24, 7), dtype="f")
    expanded, paths = voice.transform(cost, _vowel())
    assert expanded.shape == (24, 35)
    assert paths[1] == (1, 2, 3, 18, 19, 20)
    assert paths[2] == model[3][2]
    np.testing.assert_allclose(expanded[10, 18:21], [0.5, 0, -0.5], atol=0.01)
    np.testing.assert_array_equal(expanded[:, :7], cost)
    np.testing.assert_array_equal(cost, 1)
    assert listen.decode(expanded, paths, model[4]) == [1]


def test_silence_and_unvoiced_frames_do_not_favor_any_tone():
    model = _model("妈麻")
    voice = ToneVoice(model, [0, 1, 0, 2], np.ones((13, 5, 3)))
    cost = np.arange(84).reshape(12, 7)
    expanded, _ = voice.transform(cost, np.zeros(1200))
    np.testing.assert_array_equal(expanded, np.tile(cost, (1, 5)))
    with pytest.raises(ValueError, match="shorter"):
        voice.transform(cost, np.zeros(100))


def test_quantized_sidecar_and_added_tones_require_no_dictionary():
    model = _model("妈")
    table = np.linspace(-1.1, 1.6, 195).reshape(13, 5, 3)
    data = ToneVoice(model, [0, 1], table).dump()
    restored = ToneVoice.load(model, data)
    np.testing.assert_allclose(restored.table, table, atol=1 / 128)
    assert restored.dump() == data
    more = restored.extend(_model("妈麻马"), [2, 3])
    assert more.words[:1] == restored.words
    assert more.marks == bytes([0, 1, 0, 2, 0, 3])
    assert len(set(more.words)) == 3
    with pytest.raises(ValueError, match="dictionary"):
        ToneVoice.load(_model("骂"), data)
    with pytest.raises(ValueError, match="prefix"):
        restored.extend(_model("马妈"), [1])
    with pytest.raises(ValueError, match="tone"):
        restored.extend(_model("妈麻"), [6])
    with pytest.raises(ValueError):
        ToneVoice.load(model, data[:-2])


def test_forced_alignment_counts_and_phrase_sandhi(monkeypatch):
    model = _model("马")
    model[2].append("马 马")
    model[3].append(model[3][0] * 2)
    model = (*model[:4], np.zeros(2))
    monkeypatch.setattr(listen, "read_wav", lambda _: _vowel())
    # Twelve frames force exactly one observation per state for two syllables.
    monkeypatch.setattr(listen, "features", lambda samples, score: np.zeros((12, 39), dtype="f"))
    voice = fit(model, [("synthetic", "马马")], {"马": "ma3"})
    assert voice.marks == bytes([0, 3, 0, 2, 0, 3])
    # A level trajectory increments the middle pitch-change bin for both tones.
    assert np.all(voice.table[6, 1:3] < voice.table[6, 0])
