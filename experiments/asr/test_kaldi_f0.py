"""Synthetic fixtures for the optional Mandarin contour evidence."""

import struct

import numpy as np
import pytest

from experiments.asr import kaldi_f0 as tone


def test_parameters_bind_three_files(tmp_path):
    for file in ("words.txt", "phones.txt", "L_disambig.fst"):
        (tmp_path / file).write_bytes(b"a")
    path = tmp_path / tone.NAME
    x = np.arange(504, dtype="<f4")
    path.write_bytes(tone.header(tmp_path) + x.tobytes())
    assert [v.shape for v in tone.parameters(tmp_path, path)] == [(6, 6), (2, 6, 6, 6), (6, 6)]
    (tmp_path / "phones.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Wrong tone"):
        tone.parameters(tmp_path, path)
    x[0] = np.nan
    path.write_bytes(tone.header(tmp_path) + x.tobytes())
    with pytest.raises(ValueError, match="Nonfinite"):
        tone.parameters(tmp_path, path)


def test_decode_feature_archive(tmp_path):
    f = tmp_path / "features"
    values = np.zeros((42, 16), "<f4")
    values[:, 13:15] = [-0.7, 0.1]
    f.write_bytes(b"key \x00BFM \x04" + struct.pack("<iBi", 42, 4, 16) + values.tobytes())
    actual = tone.matrix(f"{f}:4")
    assert np.array_equal(actual, values[:, 13:15])
    assert tone.measure(tone.normalize(actual, [(0, 42, 0)]), (0, 5, 0)) is not None
    assert tone.normalize(actual, [(0, 5, 0)]) is None
    with pytest.raises(ValueError, match="uncompressed"):
        tone.matrix(f"{f}:0")


def test_conservative_replacement():
    vocab = {"一": 1, "不": 2, "第": 3}
    table = ({1: "SIL", 2: "a4"}, {10: ("a4",), 11: ("a2",), 12: ("a4",), 13: ("b", "a2")})
    means = np.zeros((6, 6))
    means[4] = 2
    model = means, np.zeros((2, 6, 6, 6)), np.eye(6)
    frames = np.tile([-0.8, 0.0], (50, 1))
    words = [10, 10]
    timing = "1 5 ; 2 20 ; 2 20 ; 1 5"
    for alt in (11, 12, 13):
        bins = [[(0, 0.7), (11, 0.3)], [(10, 0.55), (alt, 0.45)], [(10, 0.95), (11, 0.05)]]
        out = tone.rerank(vocab, table, model, bins, words, timing, frames)
        assert out == ([11, 10] if alt == 11 else words)
        assert tone.rerank(vocab, table, model, bins, words, timing, np.zeros_like(frames)) == words
    with pytest.raises(ValueError, match="Incomplete"):
        tone.bounds(words, timing, table, 49)


def test_sandhi_and_alignment():
    vocab = {"一": 1, "不": 2, "第": 3}
    assert tone.surface(vocab, 0, 1, 1, 4) == 2
    assert tone.surface(vocab, 3, 1, 1, 4) == 1
    assert tone.surface(vocab, 0, 2, 4, 4) == 2
    assert tone.surface(vocab, 0, 10, 3, 3) == 2
    assert tone.surface(vocab, 0, 10, 3, 0) == 3
    lex = {1: ("i1",), 2: ("i3",), 3: ("sh", "i4"), 4: ("s", "i4")}
    assert tone.associate([1, 3], [2, 4], lex) == {0: 0}
    seg = [(5, 12, 0), (20, 25, 5)]
    assert tone.contexts([1, 3], {0: 0, 1: 1}, seg, lex) == [(0, 1, 0), (0, 4, 0)]


def test_pause_or_unmatched_syllable_breaks_context():
    lex = {1: ("a3",), 2: ("b", "a4"), 3: ("a1",)}
    seq = [1, 2, 3]
    segments = [(0, 5, 0), (9, 18, 4), (23, 31, 5)]
    assert tone.contexts(seq, {0: 0, 1: 1, 2: 2}, segments, lex) == [
        (0, 3, 4),
        (3, 4, 0),
        (0, 1, 0),
    ]
    assert tone.contexts(seq, {0: 0, 2: 2}, segments, lex) == [(0, 3, 0), (0, 4, 0), (0, 1, 0)]


def test_pitch_abstains_on_jumps_or_unreliable_voicing():
    pitch = np.linspace(-0.5, 0.5, 20)
    voice = np.ones(20)
    segment = (0, 20, 0)
    contour, n, confidence, count, _ = tone.measure((pitch, voice), segment)
    assert n == count == 20 and confidence == 1
    assert np.all(np.diff(contour) > 0)
    assert tone.measure((pitch, voice / 5), segment) is None
    assert tone.measure((pitch, voice), (0, 4, 0)) is None
    pitch[10] = 3.1
    assert tone.measure((pitch, voice), segment) is None
