import numpy as np
import pytest

from experiments.asr.rescore import rescore


class Pairs:
    def unigram(self, word):
        return 5.0

    def cost(self, left, right):
        return 1.0 if (left, right) == ("上", "海") else 5.0


def test_silence_keeps_the_second_prefix_alive():
    arcs = (
        [[0, 0], [-1, -1], [2, -1]],
        [[0, 1], [-1, -1], [2, -1]],
        [[1.0, 2.0], [np.inf, np.inf], [1.0, np.inf]],
    )
    args = (arcs, [100, 0, 100], [("尚",), ("上",), ("海",)], Pairs())
    assert rescore(*args, weight=0) == ["尚", "海"]
    assert rescore(*args, weight=1) == ["上", "海"]
    assert rescore(*args, weight=1, beam=1) == ["尚", "海"]


def test_copy_phrases_and_charge_only_boundary():
    args = (([[0]], [[0]], [[2]]), [1], [("上", "海")], Pairs())
    assert rescore(*args, weight=2) == []
    assert rescore(args[0], [3], *args[2:], weight=2) == ["上", "海"]


def test_homophone_backoff_and_invalid_arc():
    args = (([[0], [1]], [[0], [1]], [[0], [0]]), [100, 100], [("尚",), ("海",)], Pairs())
    options = {("尚",): [(("尚",), 0), (("上",), 2)]}
    assert rescore(*args, weight=1, alternatives=options) == ["上", "海"]
    with pytest.raises(ValueError):
        rescore(([[1]], [[0]], [[1]]), [2], [("上",)], Pairs(), weight=1)


def test_silence_accumulates_in_double_precision():
    # The second silence cost is only half a float32 ULP at 16.
    arcs = ([[-1], [1]], [[-1], [0]], [[np.inf], [2**-21]])
    silence = np.array([16, 2**-20], dtype=np.float32)
    assert rescore(arcs, silence, [("yes",)], Pairs(), weight=0) == ["yes"]
