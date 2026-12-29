"""Test reductions with artificial context IDs and no speech or dictionary files."""

import numpy as np
import pytest

from experiments.asr.variants import build


def test_removes_one_phone_at_a_time_and_keeps_canonical_paths():
    # Context states differ for AH in isolation and in "but".
    labels = ["a", "it", "and", "but", "a bit", "tea"]
    a, t, d = (1, 2, 3), (4, 5, 6), (7, 8, 9)
    i, n, b, ee = (10, 11, 12), (13, 14, 15), (16, 17, 18), (19, 20, 21)
    reduced = (31, 2, 33)
    paths = [a, i + t, a + n + d, b + reduced + t, a + b + i + t, t + ee]
    costs = np.arange(len(labels), dtype=float)
    model = ("en", object(), labels.copy(), paths.copy(), costs.copy())
    lang, params, names, words, penalty = build(model)
    assert lang == "en" and params is model[1]
    assert names == labels + ["it", "and", "but", "but"]
    assert words == paths + [i, a + n, b + reduced, b + t]
    np.testing.assert_array_equal(penalty, [*costs, 1, 2, 3, 3])
    assert model[2:4] == (labels, paths)
    np.testing.assert_array_equal(model[4], costs)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_rejects_unrecognized_anchors(lang):
    with pytest.raises(ValueError, match="English"):
        build((lang, (), ["a"], [(1, 2, 3)], [0]))
