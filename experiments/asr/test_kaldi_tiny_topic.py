"""Synthetic checks for optional distant evidence in the compact English model."""

import hashlib
import lzma
import struct

import numpy as np
import pytest

from experiments.asr import kaldi_calibration as rank
from experiments.asr import kaldi_tiny, kaldi_tiny_fit, kaldi_topic_fit


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    words = tmp_path_factory.mktemp("labels") / "words.txt"
    words.write_text("<eps> 0\n<s> 1\n</s> 2\n<unk> 3\na 4\nbook 5\nhere 6\n")
    digest = hashlib.sha256(words.read_bytes()).digest()
    n, k = 7, 160
    grammar = struct.pack("<4s32sIBBBB", b"TC02", digest, n, k, 2, 4, 3)
    grammar += lzma.compress(bytes(2 * n + k * k + k**3), preset=0)
    neighbors = hashlib.sha256(grammar).digest() + lzma.compress(
        struct.pack("<I", 4) + bytes(2 * k)
    )
    vectors = np.zeros((n, 16), "i1")
    vectors[5:, 0] = 64
    vectors[4:, 8:] = 64
    vectors[3, 1] = 64
    vectors[2] = [-127, 127, 37, -37, 0, -17, -17, 0] + [64] * 8
    semantic = b"LSA1" + digest + lzma.compress(vectors.tobytes())
    ranks = np.array([6, 1, 2, 13500, 4, 5, 13499])
    topic = kaldi_tiny_fit._topic(grammar, ranks, semantic)
    return words, grammar, neighbors, topic


def test_coarse_directions_rank_cutoff_and_binding(tables):
    words, grammar, neighbors, topic = tables
    expected = np.zeros((7, 8), "i1")
    expected[5:, 0] = 72
    expected[2] = [-126, 126, 36, -36, 0, -18, -18, 0]
    assert len(lzma.decompress(topic[36:])) == 7 * 4
    assert topic[:36] == b"TT01" + hashlib.sha256(grammar).digest()
    tiny = kaldi_tiny.Tiny(grammar, neighbors, words)
    assert np.array_equal(kaldi_tiny.Topic(topic, tiny).vectors, expected)
    legacy = kaldi_tiny.Tiny(b"TC01" + grammar[4:], neighbors[32:], words)
    for data, model in [(topic, legacy), (b"TT01" + grammar[4:36] + topic[36:], tiny)]:
        with pytest.raises(ValueError, match="Mismatched"):
            kaldi_tiny.Topic(data, model)
    # The common-pair option changes TC02's identity even with identical word IDs.
    pos = struct.calcsize("<4s32sIBBB")
    common = grammar[:pos] + b"\x07" + grammar[pos + 1 :]
    key = hashlib.sha256(common).digest()
    variant = kaldi_tiny.Tiny(common, key + neighbors[32:], words)
    with pytest.raises(ValueError, match="Mismatched"):
        kaldi_tiny.Topic(topic, variant)
    kaldi_tiny.Topic(b"TT01" + key + topic[36:], variant)
    with pytest.raises(ValueError, match="Malformed"):
        kaldi_tiny.Topic(topic[:36] + lzma.compress(bytes(16)), tiny)
    with pytest.raises(ValueError, match="coefficient"):
        kaldi_tiny.Topic(topic[:36] + lzma.compress(b"\x80" * 28), tiny)


def test_distant_distinct_evidence_and_fixed_gaps(tables):
    words, grammar, neighbors, topic = tables
    model = kaldi_tiny.Topic(topic, kaldi_tiny.Tiny(grammar, neighbors, words))
    choice = [(4, 0.52), (5, 0.48)]
    gap = [(0, 0.51), (5, 0.49)]
    for distance, selected in [(3, 4), (4, 5), (12, 5), (13, 4)]:
        bins = [choice, gap] + [[(3, 1)]] * (distance - 1) + [[(6, 1)]]
        expected = [selected] + [3] * (distance - 1) + [6]
        assert model.apply(bins) == expected
        assert model.apply(bins[::-1]) == expected[::-1]
    # A candidate cannot support itself. Two occurrences provide only one vote.
    filler = [[(3, 1)]] * 3
    assert model.apply([choice] + filler + [[(5, 1)]])[0] == 4
    wider = [(4, 0.6), (5, 0.4)]
    assert model.apply([wider] + filler + [[(6, 1)]] * 2)[0] == 4


@pytest.mark.parametrize("enabled", [False, True])
def test_topic_only_after_class_calibration(tables, tmp_path, monkeypatch, enabled):
    words, grammar, neighbors, topic = tables
    lang = tmp_path / "data/lang_books"
    path = tmp_path / "data/lang_fourgram"
    lang.mkdir(parents=True)
    path.mkdir()
    (lang / "words.txt").write_bytes(words.read_bytes())
    (path / "tri.bin").write_bytes(grammar)
    (path / "special.bin").write_bytes(neighbors)
    if enabled:
        (path / "topic.bin").write_bytes(topic)

    def prepare(root, split, work, lm, lex):
        assert len(lm[2]((4, 5))) == 6
        return work / "sat.scp", {b"u"}, {"u": 100}

    def decode(root, work, inputs, weights, words, *, posteriors=None):
        assert (posteriors is not None) == enabled
        if enabled:
            posteriors.write_text("u [ 4 .52 5 .48 ] [ 4 1 ] [ 4 1 ] [ 4 1 ] [ 6 1 ]\n")
        return {"u": ["a", "a", "a", "a", "here"]}

    monkeypatch.setattr(rank.kaldi_gate, "by_utterance", lambda *_: {"u": True})
    monkeypatch.setattr(rank, "_lm", lambda *_: (1, 2, lambda seq: (-4.0,) * 5))
    monkeypatch.setattr(rank, "_lex", lambda *_: None)
    monkeypatch.setattr(rank, "_prepare", prepare)
    monkeypatch.setattr(rank.kaldi_fusion, "_decode_scaled", decode)
    capture = {}
    labels = rank.rerank(tmp_path, "practice", {"u": []}, fast=False, capture=capture)
    assert labels["u"] == ["book" if enabled else "a", "a", "a", "a", "here"]
    assert bool(capture) == enabled


def test_optional_build_shares_one_training_counter(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"training")
    words = tmp_path / "words"
    words.write_text("".join(f"w{i} {i}\n" for i in range(128)))
    digest = hashlib.sha256(words.read_bytes()).digest()
    tables = (b"TC02" + digest, b"neighbors")
    calls = []

    def count(corpus, labels, work):
        calls.append((corpus, labels))
        (work / "tokens").write_bytes(b"tokens")
        pairs = np.random.default_rng(1).integers(1, 50, (128, 96), dtype="u4")
        return np.arange(128), pairs.sum(axis=1), pairs

    def build_arcs(tokens, order, syntax, labels, *, common, tuned):
        assert tokens.read_bytes() == b"tokens" and labels == words
        assert common == (len(calls) >= 2)
        assert tuned == (len(calls) == 3)
        return tables

    monkeypatch.setattr(kaldi_topic_fit, "SOURCE_SIZE", source.stat().st_size)
    monkeypatch.setattr(kaldi_topic_fit, "SOURCE_MD5", hashlib.md5(source.read_bytes()).hexdigest())
    monkeypatch.setattr(kaldi_topic_fit, "SKIP", 2)
    monkeypatch.setattr(kaldi_topic_fit, "ANCHORS", 96)
    monkeypatch.setattr(kaldi_topic_fit, "_count", count)
    monkeypatch.setattr(kaldi_tiny_fit, "from_tokens", build_arcs)
    assert kaldi_tiny_fit.build(source, words, b"") == tables
    extended = kaldi_tiny_fit.build(source, words, b"", topic=True, common=True)
    assert extended[:2] == tables
    assert extended[2].startswith(b"TT01" + hashlib.sha256(tables[0]).digest())
    assert kaldi_tiny_fit.build(source, words, b"", topic=True, common=True, tuned=True) == extended
    assert calls == [(source, words)] * 3
