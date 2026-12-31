"""Synthetic tests for the optional first-pass formulas, independent of training assets."""

import copy
import math
import unittest
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr import small_bundle
from experiments.asr.small_graph_compact import _guide as guide


def setup():
    group = np.array([0, 1, 2, 2, 3, 0, 0, 1], dtype="u1")
    prior = SimpleNamespace(
        rank=np.array([0, 1, 2, 0, 0, 0, 0, 0]),
        unigram=np.array([0, -3, -4, -6, -7, 0, -2, -2], dtype="f4"),
        group=group,
        pair=np.zeros((4, 4), "f4"),
        triple=np.zeros((4, 4, 4), "f4"),
        left=np.zeros((3, 4), "i1"),
        right=np.zeros((3, 4), "i1"),
    )
    prior.pair[1, 1] = 0.5
    prior.pair[1, 2] = 0.25
    prior.left[2, 1] = 3
    prior.right[1, 2] = -1
    prior.triple[0, 1, 2] = 0.125

    def rows(count, final, fresh, labels, cost):
        return tuple(
            np.asarray(a, dtype=d)
            for a, d in zip(
                [count, final, fresh, labels, cost], ["i4", "f4", "?", "u2", "f4"], strict=True
            )
        )

    root = rows([4], [5.5], [1, 1, 0, 0], [1, 2, 3, 4], [2, 3, 4, 5])
    second = rows(
        [2, 3, 2],
        [np.inf, np.inf, 0.5],
        [1, 0, 1, 0, 0, 0, 0],
        [1, 5, 2, 3, 5, 3, 5],
        [1, 0.75, 2, 2.5, 0.5, 3, 0.25],
    )
    third = rows([3, 2], [1.25, np.inf], [0] * 5, [2, 4, 5, 3, 5], [1.5, 4, 0.5, 2, 0.25])
    return root, second, third, prior


def scalar(current, suffix, bow, frequency, history, cls, neighbor, high):
    gain = math.log(max(suffix + bow - current, 0.125))
    keep = 1 / (
        1 + math.exp(-2.5 * (13.625 - 0.6 * frequency - 1.125 * history - current + 0.5 * gain))
    )
    direct = max(current - 0.875 + 0.375 * bow, 0.125)
    mix = -math.log(keep * math.exp(-direct) + (1 - keep) * math.exp(-suffix - 0.4 * bow))
    return max(
        0.01,
        current
        + 0.625 * (mix - current)
        + 0.08 * (cls - current)
        - 0.12 * (neighbor + high)
        - 0.125,
    )


class GuideTest(unittest.TestCase):
    def test_explicit_and_suffix_backoff(self):
        root, second, third, prior = setup()
        guide(root, second, third, prior, 7, 5, blend_bos=6)
        # First trigram starts at BOS. The second one has no suffix entry.
        checks = [
            scalar(1.5, 2, 0.5, 5.0, 1.0, 3.75, 0.25, 0.125),
            scalar(4.0, 5.5, 0.5, 5.0, 1.0, 7.0, 0.0, 0.0),
            scalar(2.0, 3.0, 0.25, 3.0, 2.0, 6.0, 0.0, 0.0),
        ]
        np.testing.assert_allclose(third[4][[0, 1, 3]], checks, rtol=2e-6)
        self.assertAlmostEqual(
            float(second[4][2]), 2 + 0.08 * (3.75 - 2) - 0.12 * 0.25 - 0.0625, places=6
        )

    def test_grammar_layout_and_finals(self):
        root, second, third, prior = setup()
        before = copy.deepcopy((root, second, third))
        guide(root, second, third, prior, 7, 5, blend_bos=6)
        for old, new in zip(before, (root, second, third), strict=True):
            for i in (0, 2, 3):
                np.testing.assert_array_equal(new[i], old[i])
            self.assertTrue(np.isfinite(new[4]).all() and np.all(new[4] >= 0))
        np.testing.assert_array_equal(root[4], [2.5, 3.5, 4, 5])
        np.testing.assert_array_equal(second[1], [np.inf, 2.75, 0.5])
        np.testing.assert_array_equal(third[1], before[2][1])
        np.testing.assert_array_equal(second[4][[1, 4, 6]], np.array([0.75, 0.5, 0.25]) * 0.875)
        np.testing.assert_array_equal(third[4][[2, 4]], np.array([0.5, 0.25]) * 0.875)

    def test_no_upper_arcs(self):
        root, second, third, prior = setup()
        second[2][:] = False
        empty = tuple(a[:0] for a in third)
        guide(root, second, empty, prior, 7, 5, blend_bos=6)
        self.assertEqual(len(empty[4]), 0)
        np.testing.assert_array_equal(second[1], [np.inf, 2.75, 0.5])


def test_mix_only_ships_with_the_requested_guide(tmp_path):
    folder = tmp_path / "en_graph"
    folder.mkdir()
    marker = folder / "guide"
    marker.touch()
    assert "small_graph_mix" not in small_bundle._runtime_modules(tmp_path)
    marker.write_bytes(b"mix1")
    assert "small_graph_mix" in small_bundle._runtime_modules(tmp_path)
    with pytest.raises(ValueError, match="english-interpolate"):
        small_bundle.build(tmp_path / "app.pyz", 1, english_interpolate=True)
    with pytest.raises(ValueError, match="one English"):
        small_bundle.build(tmp_path / "app.pyz", 1, english_interpolate=True, english_guide=True)
