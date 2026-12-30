"""Portable tests for compact bigram neighbour lists."""

import gzip
import lzma
import math
import struct
import subprocess

import numpy as np
import pytest

from experiments.asr import kaldi_setup, small_en
from experiments.asr import small_context as ctx
from experiments.asr.test_small_en import WORDS, table


def _fixture(tmp_path):
    lm = table(tmp_path) / "data/lang_fourgram/G.carpa"
    archive = tmp_path / "train.gz"
    with gzip.open(archive, "wt") as out:
        out.write(
            r"""\1-grams:
-1 CAT -0.2
-9 <s> -0.3
-2 FOX -0.1
-2 BIRD -0.2
-4 OUTSIDE -0.1
\2-grams:
-0.5 <s> FOX
-0.7 FOX CAT
-0.6 CAT FOX
-0.5 FOX </s>
-0.7 BIRD FOX
-0.7 FOX OUTSIDE
-0.2 CAT CAT
-9 BIRD CAT
\3-grams:
-1 <s> FOX CAT
"""
        )
    words = {w: int(i) for w, i in map(str.split, WORDS.splitlines())}
    words.update(fox=6, bird=7)
    costs = np.array([4.5, 4.75], "f4")
    return archive, lm, words, costs


def test_keeps_only_supported_positive_new_word_edges(tmp_path):
    archive, lm, words, costs = _fixture(tmp_path)
    data = ctx.pack(archive, lm, words, costs, amount=5)
    a, b, lp = ctx._decode(data, 6, 2)
    assert list(zip(a, b, strict=True)) == [(2, 6), (4, 6), (6, 2), (6, 5), (7, 6)]
    np.testing.assert_equal(lp, [-1.5, -1.25, -1.5, -1.25, -1.5])
    with pytest.raises(ValueError, match="eligible"):
        ctx.pack(archive, lm, words, costs, amount=6)
    with pytest.raises(ValueError, match="expansion size"):
        ctx.pack(archive, lm, words, costs[:1], amount=1)


def test_high_word_ids_and_malformed_records():
    data = lzma.compress(struct.pack("<IIII2B", 1, 1, 65535, 70000, 4, 133))
    a, b, lp = ctx._decode(data, 70000, 2)
    np.testing.assert_equal(a, [70000, 70000])
    np.testing.assert_equal(b, [65535, 70001])
    np.testing.assert_equal(lp, [-1, -1.25])
    for invalid in (
        struct.pack("<II", 1, 0),
        struct.pack("<III2B", 2, 1, 1, 2, 2),
        struct.pack("<IIB", 1, 70001, 6),
    ):
        with pytest.raises(ValueError):
            ctx._decode(lzma.compress(invalid), 70000, 1)


def test_new_history_mass_and_old_relative_pointers(tmp_path):
    archive, lm, words, costs = _fixture(tmp_path)
    data = ctx.pack(archive, lm, words, costs, amount=5)
    out = tmp_path / "expanded"
    ctx.restore(lm, out, costs, data)
    _, state, addr = small_en._read(out)
    assert addr[0] == addr[3] == -1
    _, ids, probs, child = small_en._children(state, addr[4:5])
    assert ids.tolist() == [2, 6]
    np.testing.assert_equal(probs, [-1.25, -1.25])
    _, ids, probs, child = small_en._children(state, child[:1])
    assert ids.tolist() == [2] and probs.tolist() == [-0.5]
    _, ids, probs, _ = small_en._children(state, child)
    assert ids.tolist() == [5] and probs.tolist() == [-0.75]
    assert state[addr[6]].view("f4") == -4.5
    expected = (1 - math.exp(-1.5) - math.exp(-1.25)) / (1 - 2 * math.exp(-2))
    assert state[addr[6] + 1].view("f4") == pytest.approx(math.log(expected))
    assert state[addr[7]].view("f4") == -4.75


def test_missing_old_context_rejected_before_output(tmp_path):
    _, lm, _, costs = _fixture(tmp_path)
    out = tmp_path / "expanded"
    # Missing #0 prefix, disallowed as a bigram history.
    data = lzma.compress(struct.pack("<IIIB", 1, 0, 3, 132))
    with pytest.raises(ValueError, match="Missing unigram"):
        ctx.restore(lm, out, costs, data)
    assert not out.exists()


def test_native_decoder_honours_both_directions_and_old_fourgram(tmp_path):
    tool = kaldi_setup.BASE / "env/bin/lattice-lmrescore-const-arpa"
    if not tool.is_file():
        pytest.skip("Kaldi not installed")
    archive, lm, words, costs = _fixture(tmp_path)
    data = ctx.pack(archive, lm, words, costs, amount=5)
    out = tmp_path / "expanded"
    ctx.restore(lm, out, costs, data)
    res = subprocess.run(
        [tool, "ark:-", out, "ark,t:-"],
        capture_output=True,
        input="new \n0 1 6 0,0,1\n1 0,0,\n\nold \n0 1 2 0,0,1\n1 2 2 0,0,2\n2 0,0,\n\n",
        text=True,
        check=True,
    )
    new, old = res.stdout.strip().split("\n\n")
    assert float(new.splitlines()[1].split()[3].split(",")[0]) == pytest.approx(1.25)
    assert float(new.split()[-1].split(",")[0]) == pytest.approx(1.25)
    assert float(old.split()[-1].split(",")[0]) == pytest.approx(0.75)
