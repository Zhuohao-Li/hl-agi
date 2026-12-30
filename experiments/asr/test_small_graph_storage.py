import hashlib
import lzma
import struct

import numpy as np
import pytest

from experiments.asr import small_graph_storage as storage
from experiments.asr import small_lex, small_zh


def test_remove_extra_homophones_before_rebuilding_lexicon():
    words = {"<eps>": 0, "a": 1, "b": 2, "c": 3, "#0": 4}
    phones = {"<eps>": 0, "SIL": 1, "A": 2, "B": 3, "#0": 4, "#1": 5, "#2": 6, "#3": 7}
    # Adding d makes c ambiguous in the expanded vocabulary. Its optional
    # disambiguation must disappear when reconstructing the base lexicon.
    paths = b"\x02\x05\0\x02\x06\0\x03\x05\0\x03\x06"
    rare = b"LEX1" + bytes(32) + struct.pack("<III", 3, 1, 1) + b"\xffd" + paths
    expected = small_lex._lexicon(b"\x02\x05\0\x02\x06\0\x03", words, phones)
    assert storage._lexicon(words, phones, rare) == expected


def test_english_graph_uses_only_its_matching_sibling(tmp_path):
    words = b"<eps> 0\na 1\nb 2\nc 3\n#0 4\n"
    phones = b"<eps> 0\nSIL 1\nA 2\nB 3\n#0 4\n#1 5\n#2 6\n#3 7\n"
    paths = b"\x02\x05\0\x02\x06\0\x03\x05\0\x03\x06"
    rare = (
        b"LEX1" + hashlib.sha256(words).digest() + struct.pack("<III", 3, 1, 1) + b"\xffd" + paths
    )
    lexicon = storage._lexicon(storage._labels(words), storage._labels(phones), rare)
    pieces = (words, phones, b"1", b"4", b"1", lexicon, b"grammar")
    raw = b"HLG1EN" + bytes(32) + b"".join(struct.pack("<I", len(p)) + p for p in pieces)
    name = "en_graph/graph.xz"
    graph = tmp_path / name
    graph.parent.mkdir()
    original = lzma.compress(raw)
    assert storage.store(name, original, tmp_path) == original
    shared = storage._convert(raw, lzma.compress(rare), False)
    graph.write_bytes(b"GSH1" + lzma.compress(shared))
    side = graph.with_name("rare.xz")
    side.write_bytes(lzma.compress(rare[:4] + bytes(32) + rare[36:]))
    with pytest.raises(ValueError, match="lexicon"):
        storage.restore_graphs(tmp_path)
    side.write_bytes(lzma.compress(rare))
    storage.restore_graphs(tmp_path)
    assert graph.read_bytes() == original
    storage.restore_graphs(tmp_path)
    assert graph.read_bytes() == original


def test_trigram_bitmap_restores_sorted_counts_and_large_values():
    labels = ["<eps>", "<unk>", "一", "二", "三", "四", "#0", "<s>", "</s>"]
    vocab = {word: i for i, word in enumerate(labels)}
    rows = ["一二三四", "一二一四", "三二", "三二三四", "五三", "四"]
    tables = small_zh.lm._counts(rows, vocab)
    lm = bytes(36) + small_zh._encode(tables, vocab)
    # Original ordering is by middle, right, left character.
    data = np.array([[2, 3, 7, 255], [3, 4, 2, 1], [3, 4, 4, 23000]], "<u2").T.tobytes()
    compact = storage._trigrams(vocab, lm, data, False)
    assert len(compact) < len(data)
    assert storage._trigrams(vocab, lm, compact, True) == data
    missing = np.array([4, 4, 4, 1], "<u2").tobytes()
    assert storage._trigrams(vocab, lm, missing, False) == missing


def test_sparse_prior_ranked_counts(tmp_path):
    from experiments.asr import small_zh_prior

    labels = ["<eps>", "<unk>", "一", "二", "三", "四", "#0", "<s>", "</s>"]
    vocab = {word: i for i, word in enumerate(labels)}
    tables = small_zh.lm._counts(["一二三四", "一二一四", "三二", "三二三四", "一二"], vocab)
    lm = bytes(36) + small_zh._encode(tables, vocab)
    prior = small_zh_prior.encode(lm, [np.linspace(0.3, 0.8, len(k)) for k, c in tables])
    raw = np.array([[2, 3, 7, 255], [3, 4, 2, 1], [3, 4, 4, 23000]], "<u2").T.tobytes()
    packed = storage._trigrams(vocab, lm, raw, False, prior)
    assert storage._trigrams(vocab, lm, packed, True, prior) == raw
    with pytest.raises(ValueError, match="Wrong prior"):
        storage._trigrams(vocab, lm, packed, True, b"bad")

    # Two different priors can reference the same vocabulary and suffix seed.
    path = tmp_path / "zh_lm/prior.xz"
    path.parent.mkdir()
    path.write_bytes(prior)
    with pytest.raises(ValueError, match="Mismatched"):
        storage.restore("zh_graph/graph.xz", b"GSH2" + bytes(32), tmp_path)
