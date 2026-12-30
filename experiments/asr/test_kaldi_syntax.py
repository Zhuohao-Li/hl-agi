"""Synthetic checks for posterior grammar reranking and independent utterances."""

import hashlib
import lzma
import struct

import numpy as np
import pytest

from experiments.asr.kaldi_calibration import _lm
from experiments.asr.kaldi_syntax import Syntax, encode, parse_bins
from experiments.asr.kaldi_syntax_fit import _grammar


@pytest.fixture
def toy(tmp_path):
    words = tmp_path / "words"
    words.write_text("<eps> 0\n<unk> 1\ncat 2\ndog 3\n<s> 4\n</s> 5\n")
    table = tmp_path / "G.carpa"
    header = struct.pack("<BiBiBiBi", 4, 4, 4, 5, 4, 1, 4, 4)
    states = struct.pack("<ffi", -4, 0, 0) * 5
    table.write_bytes(
        b"\0B<ConstArpaLm> <LmInfo> "
        + header
        + b"</LmInfo> <LmStates> \x08"
        + struct.pack("<q", 15)
        + states
        + b"</LmStates> <LmUnigram> \x04"
        + struct.pack("<i6q", 6, 0, 1, 4, 7, 10, 13)
        + b"</LmUnigram> <LmOverflow> \x04\0\0\0\0</LmOverflow> </ConstArpaLm> "
    )
    pair = np.zeros((6, 6))
    pair[4, 3] = 4
    payload = encode(words, np.arange(6), np.full(6, -4.0), pair, np.zeros((6, 6, 6)))
    return payload, words, _lm(table)


def test_posterior_map_and_nonlexical_bins(toy):
    policy = Syntax(*toy)
    key, bins = parse_bins("utt [ 0 1 ] [ 7 .55 8 .45 ] [ 0 .8 7 .2 ]", {0: 0, 7: 2, 8: 3})
    assert key == "utt"
    assert policy.apply(bins) == [3]
    assert policy.apply([[(2, 0.99), (3, 0.01)]]) == [2]
    assert policy.apply(bins) == [3]
    assert policy.apply([[(0, 1.0)]]) == []


def test_distant_word_evidence_is_unique_bounded_and_utterance_local(toy):
    _, words, _ = toy
    header = b"LSA1" + hashlib.sha256(words.read_bytes()).digest()
    vectors = np.zeros((6, 16), "i1")
    vectors[[1, 3], 0] = 64
    vectors[2, 0] = -64
    topic = header + lzma.compress(vectors.tobytes())
    grammar = Syntax(*toy, topic=topic)
    # Multiple distant copies count once, immediate neighbors and identical words never do.
    assert grammar._topic((2, 1, 1, 1, 1, 3), 0, 3) == 1.0
    assert grammar._topic((1, 1, 1, 3), 3, 2) == -1.0
    assert grammar._topic((3, 1, 3), 0, 3) == 0.0
    assert grammar._topic((3,) * 13 + (1,), 0, 3) == 0.0
    assert grammar._topic((1,) + (3,) * 12, 12, 3) == 1.0
    near = [[(1, 1.0)], [(2, 0.55), (3, 0.45)]]
    assert grammar.apply(near) == [1, 2]
    assert grammar.apply([[(1, 1.0)], *near]) == [1, 1, 3]
    assert grammar.apply(near) == [1, 2]
    for bad in (header + lzma.compress(b"short"), b"wrong vocabulary"):
        with pytest.raises(ValueError, match="topic"):
            Syntax(*toy, topic=bad)


def test_reject_wrong_vocabulary(toy):
    _, words, _ = toy
    words.write_text(words.read_text().replace("cat", "bat"))
    with pytest.raises(ValueError, match="vocabulary"):
        Syntax(*toy)


def test_match_only_complete_posterior_records(tmp_path, toy):
    policy = Syntax(*toy)
    path = tmp_path / "posterior"
    words = {2: "cat", 3: "dog"}
    labels = {"a": ["cat"]}
    line = "a [ 2 .55 3 .45 ]\n"
    path.write_text(line)
    assert policy.rerank(path, words, labels) == {"a": ["dog"]}
    capture = {"a": [[(2, 1.0)]]}
    assert policy.rerank(path, words, labels, capture=capture) == {"a": ["dog"]}
    assert capture == {"a": [[(2, 0.55), (3, 0.45)]]}
    for text in ("", line * 2, "b [ 2 .9 ]", "a [ 3 1 ]", "a [ 2 nan ]", "a []"):
        path.write_text(text)
        with pytest.raises(ValueError):
            policy.rerank(path, words, labels)


def test_context_frozen_within_and_across_utterances(toy):
    policy = Syntax(*toy)
    seen = []

    def spy(seq):
        seen.append(seq)
        return 8 if seq[-1] == 3 else 0

    policy.correction = spy
    assert policy.apply([[(2, 0.55), (3, 0.45)]] * 2) == [3, 3]
    assert (4, 2, 3) in seen and (4, 3, 3) not in seen
    before = len(seen)
    policy.apply([[(2, 0.55), (3, 0.45)]])
    assert len(seen) > before


def test_no_cross_sentence_bigrams():
    ids = {"<s>": 0, "</s>": 1, "<unk>": 2, "cat": 3, "dog": 4}
    pair, tri = _grammar(ids, np.arange(5, dtype="i4"), ["cat", "dog"] * 30)
    assert pair[3, 1] > pair[3, 4]
    assert not pair[1].any()
    assert tri[0, 3, 1] > 0


def test_shared_lm_checks_boundaries_and_ids(toy):
    payload, words, (bos, eos, query) = toy
    with pytest.raises(ValueError, match="four-gram"):
        Syntax(payload, words, (eos, bos, query))
    policy = Syntax(*toy)
    with pytest.raises(ValueError, match="word ID"):
        policy.correction((bos, 99))
    assert policy.correction((bos, 3)) == pytest.approx(np.logaddexp(0.0, 3.0))
