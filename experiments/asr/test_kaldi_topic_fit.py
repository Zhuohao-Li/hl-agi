"""Synthetic checks for training-only word associations."""

import gzip
import hashlib
import lzma

import numpy as np
import pytest

from experiments.asr import kaldi_topic_fit as topic


def test_digest_precedes_compilation(tmp_path, monkeypatch):
    source = tmp_path / "bad.gz"
    source.write_bytes(b"wrong")
    monkeypatch.setattr(topic, "SOURCE_SIZE", source.stat().st_size)
    with pytest.raises(ValueError, match="OpenSLR 11"):
        topic.build(source, tmp_path / "words.txt", temp_dir=tmp_path)


def test_pair_distances_and_sentence_boundaries(tmp_path):
    # The common fillers plus <unk> occupy all 160 skipped ranks.
    fillers = [f"f{i}" for i in range(159)]
    symbols = ["<eps>", "<unk>", "apple", "pear", "plum", "fig", "lime", "nut"] + fillers
    words = tmp_path / "words.txt"
    words.write_text("".join(f"{w} {i}\n" for i, w in enumerate(symbols)))
    source = tmp_path / "text.gz"
    text = (" ".join(fillers) + " unknown\n") * 20
    text += "APPLE x x x pear x x x x x x x plum fig\n"
    text += "lime x x\nx nut"
    source.write_bytes(gzip.compress(text.encode()))
    rank, totals, pairs = topic._count(source, words, tmp_path)
    # Equal frequency, increasing Kaldi ID. Unknown tokens consume positions.
    assert rank[2:8].tolist() == list(range(160, 166))
    assert totals[160:166].tolist() == [2, 3, 2, 1, 0, 0]
    assert pairs.sum() == 8
    assert pairs[160, :4].tolist() == [0, 1, 1, 0]  # gaps 4, 12, 13
    assert pairs[161, :4].tolist() == [1, 0, 1, 1]


def test_quantized_word_order_and_header(tmp_path, monkeypatch):
    monkeypatch.setattr(topic, "SKIP", 2)
    monkeypatch.setattr(topic, "ANCHORS", 96)
    rng = np.random.default_rng(123)
    pairs = rng.integers(0, 9, (128, 96), dtype="u4")
    counts = pairs.sum(axis=1)
    vectors = topic._project(topic._profiles(counts, pairs))
    assert vectors.shape == (128, 16)
    wordfile = tmp_path / "words.txt"
    wordfile.write_text("".join(f"w{i} {i}\n" for i in range(132)))
    rank = np.arange(132)[::-1]
    data = topic._encode(rank, vectors, wordfile)
    assert data[:36] == b"LSA1" + hashlib.sha256(wordfile.read_bytes()).digest()
    table = np.frombuffer(lzma.decompress(data[36:]), "i1").reshape(132, 16)
    assert not table[:4].any() and not table[-2:].any()
    assert table[4:-2].any()
