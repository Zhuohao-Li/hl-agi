"""Exercise the small English decoder with synthetic Kaldi-format data only."""

import hashlib
import lzma
import struct

import numpy as np
import pytest

from experiments.asr import kaldi_calibration, kaldi_tiny, kaldi_tiny_fit, small_lex
from experiments.asr.mini import english
from experiments.asr.test_kaldi_calibration import PHONES, WORDS, _carpa
from experiments.asr.test_small_en import table


@pytest.fixture
def lm(tmp_path):
    books, lm = tmp_path / "lang_books", tmp_path / "lang_fourgram"
    books.mkdir()
    lm.mkdir()
    for name, ids in (("words", WORDS), ("phones", PHONES)):
        (books / f"{name}.txt").write_text("".join(f"{w} {i}\n" for w, i in ids.items()))
    lex = small_lex._lexicon(b"\x02\0\x03\0\x04\x05\x07", WORDS, PHONES)
    (books / "L_disambig.fst").write_bytes(lex)
    (lm / "G.carpa").write_bytes(_carpa())
    labels = (books / "words.txt").read_bytes()
    (lm / "words.txt").write_bytes(labels)

    # The tuple <s> a the uses both neighbor costs and a negative sparse residual.
    n, k = len(WORDS), 160
    header = struct.pack("<4s32sIBBBB", b"TC03", hashlib.sha256(labels).digest(), n, k, 2, 4, 15)
    pair = np.zeros((k, k), "i1")
    pair[2, 3] = 4
    cube = np.zeros((k, k, k), "i1")
    cube[5, 2, 3] = -3
    prior = np.zeros(n, "i1")
    prior[3] = -8
    raw = bytes(range(n)) + prior.tobytes() + pair.tobytes()
    grammar = header + lzma.compress(raw + kaldi_tiny_fit._sparse(cube.tobytes()), preset=0)
    (lm / "tri.bin").write_bytes(grammar)
    digest = hashlib.sha256(grammar).digest()
    sides = np.zeros((2, 2, k), "i1")
    sides[0, 1, 2], sides[1, 0, 3] = 3, -1
    (lm / "special.bin").write_bytes(
        digest + lzma.compress(struct.pack("<II", 2, 3) + sides.tobytes())
    )
    vectors = np.zeros((n, 4), "u1")
    vectors[[1, 3], 0] = 0xC4  # Two signed nibbles, +4 and -4.
    (lm / "topic.bin").write_bytes(b"TT01" + digest + lzma.compress(vectors.tobytes()))
    return lm


def test_longest_match_and_unknown_backoff(tmp_path):
    bos, eos, scores = english._fourgram(table(tmp_path) / "data/lang_fourgram/G.carpa")
    assert scores((bos, 2, 2, eos)) == (-2, -1, -1, -0.75, 0)
    assert scores((bos, 3)) == (-3, -3.25, -3.25, -3.25, -0.25)
    with pytest.raises(ValueError, match="word ID"):
        scores((bos, 99))


def test_reweight_matches_reference_arcs_and_returns_topic_rule(lm, tmp_path):
    words = {i: w for w, i in WORDS.items()}
    source, target = tmp_path / "expanded", tmp_path / "weighted"
    source.write_text("a \n0 1 0 2,3,\n1 2 2\n2 3 3 5,6,\n3 1,0,\n\nb \n0 1 2\n1\n\n")
    revise = english.reweight(lm, words, source, target)

    tiny = kaldi_tiny.Tiny(
        (lm / "tri.bin").read_bytes(), (lm / "special.bin").read_bytes(), lm / "words.txt"
    )
    language = tiny.wrap(kaldi_calibration._lm(lm / "G.carpa"))
    lex = kaldi_calibration._lex(lm.parent / "lang_books", words)
    expected = []
    for record in source.read_text().strip().split("\n\n"):
        key, *arcs = record.splitlines()
        expected.append(key + "\n")
        expected.extend(kaldi_calibration._calibrate(arcs, language, lex))
        expected.append("\n")
    assert target.read_text() == "".join(expected)

    # Ignore gap leaders and count distance from the original consensus words.
    choice, gap, cue = [(2, 0.52), (3, 0.48)], [(0, 0.6), (3, 0.4)], [(1, 1.0)]
    for distance, first in [(3, 2), (4, 3), (12, 3), (13, 2)]:
        bins = [choice, gap] + [[(2, 1.0)]] * (distance - 1) + [cue]
        result = [first] + [2] * (distance - 1) + [1]
        assert revise(bins) == result
        assert revise(bins[::-1]) == result[::-1]
    # A repeated candidate cannot support itself. Repeated cues count only once.
    filler = [[(2, 1.0)]] * 3
    assert revise([choice] + filler + [[(3, 1.0)]])[0] == 2
    assert revise([[(2, 0.7), (3, 0.3)]] + filler + [cue, cue])[0] == 2


@pytest.mark.parametrize("name", ["words.txt", "special.bin", "topic.bin"])
def test_detect_mixed_grammars(lm, name):
    path = lm / name
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Incompatible"):
        english.reweight(lm, {}, lm / "unused", lm / "out")


@pytest.mark.parametrize(
    "arcs, error",
    [
        (["0 1 2", "0 1 3", "1"], "Ambiguous"),
        (["0 1 0 1,2,3", "1"], "stripped alignments"),
        (["0 1 0 1,nan,", "1"], "finite costs"),
        (["0 1 0"], "Missing lattice final"),
        (["0", "0"], "Duplicate final"),
    ],
)
def test_reject_invalid_expanded_arcs(arcs, error):
    with pytest.raises(ValueError, match=error):
        list(english._arcs(arcs, 5, 6, lambda _: (0.0,) * 6, lambda _: 0.0))
