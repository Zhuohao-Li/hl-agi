"""Synthetic token paths only, with no Kaldi or data dependencies."""

from copy import deepcopy

import pytest

from experiments.asr.kaldi_vote import vote


def test_consensus_can_be_a_new_sentence():
    paths = [["a", "b", "c"], ["d", "e", "c"], ["a", "e", "f"]]
    original = deepcopy(paths)
    assert vote(paths, [1, 1, 1]) == ["a", "e", "c"]
    assert paths == original


def test_insertions_receive_previous_gap_votes():
    short = ["a", "b"]
    long = ["start", "a", "x", "y", "b", "end"]
    assert vote([short, long, long], [1, 1, 1]) == long
    assert vote([short, short, long], [1, 1, 1]) == short
    assert vote([short, long, long], [2, 1, 1]) == short
    assert vote([long, short, short], [2, 1, 1]) == long


def test_deletions_and_repeated_words():
    assert vote([list("我想想看"), list("我想看"), list("我想看")], [1, 1, 1]) == list("我想看")
    assert vote([["word"], [], []], [1, 1, 1]) == []
    assert vote([[], ["word"], ["word"]], [1, 1, 1]) == ["word"]
    assert vote([[], []], [1, 1]) == []


def test_weights_and_stable_ties():
    a, b = ["a"], ["b"]
    assert vote([a, b, b], [3, 1, 1]) == a
    assert vote([a, b, b], [0.3, 0.1, 0.2]) == a
    assert vote([a, b, a], [0, 1, 1]) == b
    assert vote([a, b, b], [1e308, 1e308, 1e308]) == b
    assert vote([a, b], [1, 1.01]) == b


@pytest.mark.parametrize(
    "weights", [[], [1], [0, 0], [-1, 2], [1, float("nan")], [1, float("inf")]]
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        vote([["hi"], ["hey"]], weights)
