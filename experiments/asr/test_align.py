"""Compare forced Viterbi alignment to exhaustive short-utterance search."""

from itertools import combinations_with_replacement

import numpy as np
import pytest

from experiments.asr.align import align


def _optima(cost, path):
    """Enumerate all durations independently of the native recurrence."""
    required = {i for i, state in enumerate(path) if state}
    scores = {}
    for positions in combinations_with_replacement(range(len(path)), len(cost)):
        if required.issubset(positions):
            labels = tuple(path[j] for j in positions)
            scores[labels] = sum(float(cost[t, state]) for t, state in enumerate(labels))
    best = min(scores.values())
    return {labels for labels, score in scores.items() if score == best}


@pytest.mark.parametrize("path", [[0], [2], [3, 3], [2, 0, 2], [0, 1, 3], [0, 3, 0, 2, 0]])
def test_compares_to_all_valid_durations(path):
    rng = np.random.default_rng(123)
    for frames in range(max(1, np.count_nonzero(path)), 8):
        for _ in range(4):
            cost = rng.integers(-3, 5, size=(frames, 4)).astype(np.float32)
            # Reverse the frames to exercise noncontiguous input as well.
            result = align(cost[::-1], np.array(path, dtype=np.int32))
            assert result.dtype == np.int32 and result.shape == (frames,)
            assert tuple(result) in _optima(cost[::-1], path)


def test_silence_can_be_skipped_or_held_at_every_boundary():
    path = np.array([0, 3, 0, 2, 0], dtype=np.int32)
    for target in ([3, 2], [0, 0, 3, 3, 0, 0, 2, 0, 0], [3, 0, 2, 2]):
        cost = np.full((len(target), 4), np.inf, dtype=np.float32)
        cost[np.arange(len(target)), target] = 0
        np.testing.assert_array_equal(align(cost, path), target)


def test_each_repeated_state_requires_a_frame():
    path = np.array([1, 0, 1, 2], dtype=np.int32)
    cost = np.zeros((3, 3), dtype=np.float32)
    np.testing.assert_array_equal(align(cost, path), [1, 1, 2])
    with pytest.raises(ValueError, match="too few"):
        align(cost[:2], path)


def test_empty_utterance():
    cost = np.empty((0, 3), dtype=np.float32)
    assert align(cost, np.array([0])).size == 0
    assert align(cost, np.array([], dtype=np.int32)).size == 0
    with pytest.raises(ValueError, match="empty path"):
        align(np.zeros((1, 2)), np.array([]))


@pytest.mark.parametrize("path", [[-1], [2], [2**32], [0, 0], [1.5], [[1]]])
def test_rejects_invalid_paths_before_native_indexing(path):
    with pytest.raises(ValueError):
        align(np.zeros((4, 2), dtype=np.float32), np.asarray(path))


def test_rejects_impossible_and_invalid_costs():
    path = np.array([0, 1])
    with pytest.raises(ValueError, match="no finite"):
        align(np.array([[0, np.inf]]), path)
    for invalid in (np.nan, -np.inf):
        with pytest.raises(ValueError, match="NaN"):
            align(np.array([[0, invalid]]), path)
