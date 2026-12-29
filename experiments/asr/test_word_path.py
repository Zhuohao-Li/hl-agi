from itertools import combinations

import numpy as np
import pytest

from experiments.asr.word_path import best_path, rank


def test_separate_prefix_and_word_scores_with_optional_silence():
    costs = {
        "SIL": np.array([0, 20, 20, 20, 0]),
        "a": np.array([9, 0, 0, 4, 9]),
        "b": np.array([9, 9, 9, 0, 9]),
    }
    words = {"short": ("a",), "long": ("a", "b"), "alias": ("a", "b")}
    assert rank(costs, words) == [(0, "alias"), (0, "long"), (4, "short")]
    indices = best_path(costs, words["long"])
    assert indices.dtype == np.int32
    assert indices.tolist() == [-1, 0, 0, 1, -1]
    assert best_path(costs, words["short"]).tolist() == [-1, 0, 0, 0, -1]


def test_repeated_phones_need_separate_frames_and_silence_can_be_absent():
    words = {"aa": ("a", "a"), "a": ("a",)}
    assert rank({"a": np.array([2])}, words) == [(2, "a"), (np.inf, "aa")]
    assert best_path({"a": np.array([2, 1])}, words["aa"]).tolist() == [0, 1]
    with pytest.raises(ValueError, match="finite"):
        best_path({"a": np.array([2])}, words["aa"])


def _exhaustive(costs, path):
    n = len(costs["SIL"])
    return min(
        sum(
            costs[name][start:end].sum()
            for name, start, end in zip(
                ("SIL", *path, "SIL"), (0, *bounds), (*bounds, n), strict=True
            )
        )
        for bounds in combinations(range(n + 1), len(path) + 1)
    )


def test_matches_exhaustive_boundary_search():
    rng = np.random.default_rng(71)
    words = {"a": ("a",), "bb": ("b", "b"), "aba": ("a", "b", "a")}
    for _ in range(20):
        costs = {name: rng.normal(size=6) for name in ["a", "b", "SIL"]}
        expected = {}
        for word, path in words.items():
            expected[word] = _exhaustive(costs, path)
            position = best_path(costs, path)
            actual = sum(costs[(*path, "SIL")[j]][t] for t, j in enumerate(position))
            assert actual == pytest.approx(expected[word])
        for value, word in rank(costs, words):
            assert value == pytest.approx(expected[word])
