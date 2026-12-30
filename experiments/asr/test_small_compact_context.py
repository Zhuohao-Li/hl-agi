import lzma
import struct
import unittest
from typing import ClassVar

import numpy as np

from experiments.asr.small_compact_context import inflate, splits
from experiments.asr.small_compact_context_build import _accessible, _mask, _top
from experiments.asr.small_extended import HEADER


class MaskTest(unittest.TestCase):
    words: ClassVar[dict[str, int]] = {
        "<eps>": 0,
        "a": 1,
        "b": 2,
        "ab": 3,
        "abc": 4,
        "cd": 5,
        "d": 6,
        "bcd": 7,
        "abcd": 8,
    }

    @staticmethod
    def old(rows):
        return lzma.compress(np.array(rows, "<i4").reshape(-1, 3).T.copy().tobytes())

    @staticmethod
    def data(mask):
        return HEADER.pack(b"CTX5", bytes(32), 1, 1, 1) + b"xyz" + mask

    def test_multiple_splits(self):
        known = [(1, 7, 8), (3, 5, 8), (4, 6, 8)]
        self.assertEqual(list(splits(self.words)), known)
        for rows in [known, known[1:2], [], known[::2]]:
            encoded = self.old(rows)
            src = self.data(_mask(self.words, encoded))
            actual = inflate(dict(reversed(list(self.words.items()))), src)
            self.assertEqual(actual, b"CTX4" + src[4 : HEADER.size + 3] + encoded)

    def test_impossible(self):
        with self.assertRaises(ValueError):
            _mask(self.words, self.old([(1, 2, 8)]))

    def test_bad_length(self):
        with self.assertRaises(ValueError):
            inflate(self.words, self.data(lzma.compress(struct.pack("<I", 3))))

    def test_bad_padding(self):
        with self.assertRaises(ValueError):
            inflate(self.words, self.data(lzma.compress(struct.pack("<IB", 3, 1))))

    def test_omitted_split(self):
        with self.assertRaises(ValueError):
            inflate(self.words, self.data(lzma.compress(struct.pack("<IB", 2, 0))))

    def test_unknown_header(self):
        with self.assertRaises(ValueError):
            inflate(self.words, self.data(b"")[: HEADER.size])

    def test_ties(self):
        idx = _top(np.array([1.0, 2.0, 1.0, 8.0, -np.inf]), 3)
        self.assertEqual(sorted(idx.tolist()), [0, 1, 3])

    def test_reachable(self):
        states = np.array([0, 0, 1, 2, 0, 0, 0, 0], "<i4")
        off = np.array([-1, 0, 5], "<i4")
        a = np.array([1, 1, 2, 2, 3, 3, 4])
        b = np.array([1, 2, 1, 3, 2, 4, 2])
        keep = _accessible((None, states, off), 5, np.array([2, 3]), np.array([3, 4]), a, b)
        self.assertEqual(keep.tolist(), [False, True, False, True, False, True, False])


def test_context_budget_requires_lexicon(tmp_path):
    import pytest

    from experiments.asr import small_bundle

    with pytest.raises(ValueError, match="--context-bytes"):
        small_bundle.build(tmp_path / "bad.pyz", 1, context_bytes=0)
    with pytest.raises(ValueError, match="--lexicon"):
        small_bundle.build(tmp_path / "bad.pyz", 1, context_bytes=30_000)
