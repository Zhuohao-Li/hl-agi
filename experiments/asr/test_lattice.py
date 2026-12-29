import numpy as np
import pytest

from experiments.asr.decode import decode
from experiments.asr.lattice import arcs, nbest


def test_local_costs_strip_prefix_and_include_word_penalty():
    cost = [[np.inf, 0, np.inf], [np.inf, np.inf, 0]]
    args = cost, [(1,), (2,), (1, 2)], [1, 2, 4]
    start, ids, local = arcs(*args, 3)
    np.testing.assert_array_equal(start, [[0, -1, -1], [1, 0, -1]])
    np.testing.assert_array_equal(ids, [[0, -1, -1], [1, 2, -1]])
    np.testing.assert_array_equal(local, [[1, np.inf, np.inf], [2, 4, np.inf]])
    assert nbest(*args) == [(3, [0, 1]), (4, [2])]
    # A valid long word can cross a boundary with no legal exits.
    assert nbest(cost, [(1, 2)], [4]) == [(4, [0])]


def test_silence_and_homophones_deduplicate_only_equal_id_sequences():
    args = np.zeros((5, 2)), [(1,), (1,), (1,)], [0, 0, np.inf]
    assert nbest(*args) == [(0, []), (0, [0]), (0, [1])]
    assert nbest(*args, 2) == [(0, []), (0, [0])]
    assert nbest(np.zeros((0, 2)), [], []) == [(0, [])]
    assert nbest([[3], [-1]], [], []) == [(2, [])]


def test_ranked_histories_cross_word_boundaries():
    # Alternating forced states leave precisely two independent homophones
    # per frame. The top list must extend both first-frame transcripts.
    cost = [[np.inf, 0, np.inf], [np.inf, np.inf, 0], [np.inf, 0, np.inf]]
    args = cost, [(1,), (1,), (2,), (2,)], [0, 1, 0, 4]
    expected = [(a + 4 * (b - 2) + c, [a, b, c]) for a in (0, 1) for b in (2, 3) for c in (0, 1)]
    assert sorted(nbest(*args)) == sorted(expected)
    assert [s for s, _ in nbest(*args, 5)] == [0, 1, 1, 2, 4]


def test_best_matches_reference_with_ties_shared_prefixes_and_nonzero_silence():
    rng = np.random.default_rng(152)
    words = [(0,), (0, 1), (1, 1), (1,), (0, 1, 0), (1, 0)]
    for i in range(100):
        cost = rng.normal(size=(12, 3))
        penalty = rng.normal(size=len(words))
        if i % 2:
            cost = cost.round()
            penalty = penalty.round()
        penalty[i % len(words)] = np.inf
        args = cost[::-1], words, penalty[::-1]
        top = nbest(*args, 4, silence=2)
        assert top[:1] == nbest(*args, 1, silence=2)
        assert top[0][1] == decode(*args, silence=2)
        assert len({tuple(ids) for _, ids in top}) == len(top)
        assert [s for s, _ in top] == sorted(s for s, _ in top)


def test_invalid_and_impossible():
    for bad in (np.nan, -np.inf):
        with pytest.raises(ValueError, match="invalid"):
            nbest([[0]], [(0,)], [bad])
    with pytest.raises(ValueError, match="positive"):
        arcs([[0]], [], [], 0)
    with pytest.raises(ValueError, match="state"):
        nbest([[0]], [(1,)], [0])
    with pytest.raises(ValueError, match="finite"):
        nbest([[np.inf]], [], [])
    assert np.isinf(arcs([[np.inf]], [], [])[2]).all()
