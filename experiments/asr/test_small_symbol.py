"""Synthetic compact class records. No Kaldi or training assets required."""

import hashlib
import lzma
import struct

import numpy as np
import pytest

from experiments.asr import small_bundle, small_en
from experiments.asr import small_symbol as symbols


def test_both_word_and_class_decoders_follow_the_stored_tags(tmp_path):
    modules = {"small_symbol", "small_lex_joint"}
    assert modules.isdisjoint(small_bundle._runtime_modules(tmp_path))
    encoded = {"en_graph/tri.bin": b"TCS1header", "en_graph/rare.xz": b"LSX2header"}
    assert modules.issubset(small_bundle._runtime_modules(tmp_path, encoded=encoded))
    for name, data in encoded.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(data)
    assert modules.issubset(small_bundle._runtime_modules(tmp_path))


def test_english_symbol_tables_preserve_extended_ids_and_signed_costs():
    n, k = 65540, 160
    freq = np.arange(n, dtype="i4") % 36
    context = freq, freq % 17
    group = (np.arange(n) % k).astype("u1")
    unigram = (-28 - freq).astype("i1")
    pair = np.arange(k * k, dtype="i4").astype("i1")
    mask = np.zeros(k**3, dtype=bool)
    mask[[0, 2, 553, k**3 - 1]] = True
    grammar = (
        group.tobytes()
        + unigram.tobytes()
        + pair.tobytes()
        + np.packbits(mask).tobytes()
        + bytes([1, 255, 2, 249])
    )
    ids = np.arange(1, 1025, dtype="<u4")
    ids[-1] = n - 1
    values = np.zeros((2, 1024, k), "i1")
    values[0, -1, 3], values[1, 8, 1] = -11, 6
    special = ids.tobytes() + values.tobytes()
    vector = np.zeros((n, 4), "u1")
    vector[5], vector[-1] = [0x91, 0x72, 0x03, 0], [0xFF, 0x06, 0, 1]
    parts = grammar, special, vector.tobytes()
    packed = symbols._transform(context, parts, False)
    assert symbols._transform(context, packed, True) == parts


def test_english_symbol_price_and_ending_context(tmp_path):
    graph, lm = tmp_path / "en_graph", tmp_path / "en_lm"
    graph.mkdir()
    lm.mkdir()
    labels = b"<eps> 0\nread 1\nruns 2\n"
    digest = hashlib.sha256(labels).digest()
    graph_data = b"HLG1EN" + bytes(32) + struct.pack("<I", len(labels)) + labels
    (graph / "graph.xz").write_bytes(lzma.compress(graph_data))
    rare = b"LEX1" + digest + struct.pack("<III", 1, 1, 4) + bytes([100]) + b"only"
    (graph / "rare.xz").write_bytes(lzma.compress(rare))
    words = labels + b"only 3\n"
    header = symbols._HEADER.pack(b"TC03", hashlib.sha256(words).digest(), 4, 160, 2, 4, 15)
    seed = b"EN4J" + digest + bytes(small_en._INFO.size + 4)
    body = small_en._encode(np.array([1, 2], "<u2"), np.array([-8.0, -10.0]), blocksort=True)
    (lm / "english.lm").write_bytes(seed + body)
    price, endings = symbols._contexts(tmp_path, header)
    assert price.tolist() == [35, 4, 12, 22]
    assert endings[2] != endings[3] and endings[2] and endings[3]
    (lm / "english.lm").write_bytes(seed[:4] + bytes(32) + seed[36:] + body)
    with pytest.raises(ValueError, match="vocabulary"):
        symbols._contexts(tmp_path, header)


def test_english_symbol_corruption_is_rejected_before_writes(tmp_path, monkeypatch):
    root = tmp_path / "en_graph"
    root.mkdir()
    headers = b"TCS1" + bytes(32 + symbols._HEADER.size), b"neighbor", b"topic"
    files = [tmp_path / name for name in symbols._FILES]
    for path, raw in zip(files, headers, strict=True):
        path.write_bytes(raw)
    monkeypatch.setattr(symbols, "_contexts", lambda *a: None)
    monkeypatch.setattr(symbols, "_transform", lambda *a: (b"g", b"s", b"t"))
    with pytest.raises(ValueError, match="Mismatched"):
        symbols.restore(tmp_path)
    assert tuple(p.read_bytes() for p in files) == headers
