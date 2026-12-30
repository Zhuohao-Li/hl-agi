"""Synthetic posterior bins. Each alternative gets the original neighbors."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr.kaldi_margin import MAGIC, WIDTH, Margin, decode


def _engine(*, words=0, gaps=0, previous=None):
    g = SimpleNamespace(
        bos=7,
        eos=8,
        group=np.zeros(9, int),
        prior=np.zeros(9),
        pair=np.zeros((1, 1)),
        residual=np.zeros((1, 1, 1)),
        vectors=None,
        previous=previous,
        context=lambda seq: (-4, -4, -4, -4, 0),
        correction=lambda seq: 0,
    )
    weights = np.zeros((2, WIDTH), "<f4")
    weights[0, 13] = words
    weights[1, 0] = gaps

    def lexical(word):
        return (1, word) + (0,) * 8

    return Margin(g, lexical, MAGIC + weights.tobytes())


def test_word_and_gap_decisions_are_separate():
    bins = [[(2, 0.55), (3, 0.45)], [(0, 0.55), (4, 0.45)], [(5, 0.58), (0, 0.42)]]
    assert _engine().apply(bins) == [2, 5]
    assert _engine(words=0.5).apply(bins) == [3, 5]
    assert _engine(gaps=1).apply(bins) == [2, 4, 5]
    assert _engine(gaps=-1).apply(bins) == [2]
    assert _engine(words=0.5, gaps=1).apply(bins) == [3, 4, 5]
    assert _engine().apply([[(0, 1.0)]]) == []
    assert _engine(gaps=1).apply([[(0, 0.60), (6, 0.40)]]) == [6]


def test_only_original_neighbors_support_a_substitution():
    seen = []

    def previous(a, b, c):
        seen.append((a, b, c))
        return 6 if b in (2, 4) else 0

    model = _engine(previous=SimpleNamespace(score=previous))
    bins = [[(1, 0.56), (2, 0.44)], [(3, 0.54), (4, 0.46)]]
    assert model.apply(bins) == [2, 4]
    assert seen == [(7, 1, 3), (7, 2, 3), (1, 3, 8), (1, 4, 8)]
    assert model.apply(bins[::-1]) == [4, 2]
    assert model.apply(bins) == [2, 4]


def test_skip_implausible_competitors_and_limit_history():
    model = _engine(words=99, gaps=99)
    assert model.apply([[(1, 0.99), (2, 0.01)], [(0, 0.985), (3, 0.015)]]) == [1]
    assert model.apply([[(1, 0.50), (2, 0.25), (3, 0.25)]]) == [3]
    calls = []
    model.grammar.correction = lambda seq: calls.append(seq) or 0
    model.apply([[(1, 0.5), (2, 0.5)], [(3, 1)], [(4, 1)], [(5, 1)], [(6, 1)]])
    assert (2, 3, 4, 5) in calls and not any(6 in seq for seq in calls)


def test_odds_payload_validation():
    data = np.zeros((2, WIDTH), "<f4")
    assert np.array_equal(decode(MAGIC + data.tobytes()), data)
    with pytest.raises(ValueError, match="Invalid"):
        decode(b"ODD2" + data.tobytes())
    with pytest.raises(ValueError, match="Invalid"):
        decode(MAGIC + data.tobytes()[:-1])
    data[0, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        decode(MAGIC + data.tobytes())
