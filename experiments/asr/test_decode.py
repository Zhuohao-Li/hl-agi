"""Test the shared-prefix decoder against exhaustive frame segmentations."""

from itertools import combinations

import numpy as np
import pytest

from experiments.asr.decode import decode


def _emissions(*states):
    table = np.full((len(states), 5), 100, dtype=np.float32)
    table[np.arange(len(states)), np.asarray(states, dtype=int)] = 0
    return table


def test_repeats_and_optional_silence_with_nonzero_silence_state():
    words = [(0, 1, 2), (0, 1, 3)]
    cost = _emissions(4, 4, 0, 0, 1, 3, 3, 0, 1, 2, 4, 4, 0, 1, 2, 4)
    assert decode(cost, words, [2, 3], silence=4) == [1, 0, 0]
    assert decode(_emissions(4, 4), words, [2, 3], silence=4) == []
    assert decode(_emissions(), words, [2, 3], silence=4) == []


def test_prefix_can_end_or_continue_and_penalty_is_paid_once():
    words = [(1,), (1, 2), (2,)]
    cost = _emissions(1, 1, 2, 2, 2, 2)
    assert decode(cost, words, [1, 1.5, 1]) == [1]
    assert decode(cost, words, [1, 2.5, 1]) == [0, 2]
    assert decode(_emissions(1), words, [3, -100, 1]) == [0]


def test_homophones_share_acoustics_but_keep_original_word_indices():
    words = [(1, 2), (1, 2), (1, 2, 3)]
    assert decode(_emissions(1, 2), words, [4, 1, 3]) == [1]
    assert decode(_emissions(1, 2), words, [1, 1, 3]) == [0]
    assert decode(_emissions(1, 2), words, [1, np.inf, 3]) == [0]
    assert decode(_emissions(1, 2), words, [np.inf, np.inf, 3]) == []


def test_silence_tie_and_no_epsilon_transitions():
    assert decode(np.zeros((3, 2), np.float32), [(1,)], [0]) == []
    assert decode(_emissions(1, 1, 1), [(1,)], [-1]) == [0, 0, 0]
    assert decode(_emissions(1), [(1, 1)], [-200]) == []
    assert decode(_emissions(1, 1), [(1, 1)], [-200]) == [0]
    assert decode(_emissions(0, 0), [], []) == []


def _all_paths(cost, words, penalty):
    # Cover the remaining frames by silence or by a whole word. Enumerate
    # every positive duration assignment independently of the decoder.
    size = len(cost)
    best = {}

    def visit(begin, path, total):
        if begin == size:
            best[path] = min(total, best.get(path, np.inf))
            return
        visit(begin + 1, path, total + cost[begin, 0])
        for i, word in enumerate(words):
            for cuts in combinations(range(begin + 1, size + 1), len(word)):
                value = total + penalty[i]
                left = begin
                for state, end in zip(word, cuts, strict=True):
                    value += cost[left:end, state].sum()
                    left = end
                visit(left, (*path, i), value)

    visit(0, (), 0.0)
    return best


def test_matches_global_optimum_including_silence_and_competing_segmentations():
    rng = np.random.default_rng(812)
    words = [(1,), (1, 2), (1, 2, 3), (2, 3)]
    for _ in range(20):
        cost = rng.uniform(-1, 5, size=(5, 4)).astype(np.float32)
        penalties = rng.uniform(-1, 2, len(words)).astype(np.float32)
        all_paths = _all_paths(cost.astype(float), words, penalties.astype(float))
        path = tuple(decode(cost, words, penalties))
        assert all_paths[path] == pytest.approx(min(all_paths.values()))


def test_invalid_words_costs_and_impossible_paths():
    for word in [(), (5,), (-1,)]:
        with pytest.raises(ValueError, match="state"):
            decode(_emissions(1), [word], [1])
    with pytest.raises(ValueError, match="penalty"):
        decode(_emissions(1), [(1,)], [])
    with pytest.raises(ValueError, match="silence"):
        decode(_emissions(1), [(1,)], [0], silence=5)
    with pytest.raises(ValueError, match="invalid"):
        decode(_emissions(1), [(1,)], [np.nan])
    with pytest.raises(ValueError, match="no finite"):
        decode(np.full((1, 2), np.inf), [(1,)], [0])
