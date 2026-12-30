from itertools import product

import pytest

from experiments.asr.kaldi_clean_coverage import distance, summarize
from experiments.asr.speech import edits


def test_choice_distance_matches_explicit_enumeration():
    rows = [{"a", ""}, {"", "b", "c"}, {"d", "e"}, {""}]
    for n in range(len(rows) + 1):
        paths = [list(filter(bool, path)) for path in product(*rows[:n])]
        for ref in ([], ["a"], ["c", "d"], ["d", "d", "a"], ["z", "c", "e", "f"]):
            assert distance(rows[:n], ref) == min(edits(ref, p) for p in paths)
    with pytest.raises(ValueError, match="Empty"):
        distance([set()], [])


def test_epsilon_and_unknown_references_are_counted():
    words = {0: "", 1: "the", 2: "dog", 3: "cat"}
    capture = {"u": [[(0, 0.8), (1, 0.2)], [(2, 0.7), (3, 0.3)]]}
    refs = {"u": ["the", "cat", "sleeps"]}
    preds = {"u": ["cat"]}
    assert summarize(capture, words, refs, preds) == {
        "reference": 3,
        "oov": 1,
        "final": 2,
        "top_1": 3,
        "top_2": 1,
        "top_3": 1,
        "top_5": 1,
        "all": 1,
        "substitutions_only": 2,
    }
    with pytest.raises(ValueError, match="every"):
        summarize({}, words, refs, preds)
    with pytest.raises(ValueError, match="Unordered"):
        summarize({"u": [[(1, 0.3), (2, 0.7)]]}, words, refs, preds)
    with pytest.raises(ValueError, match="epsilon"):
        summarize(capture, {**words, 0: "zero"}, refs, preds)
