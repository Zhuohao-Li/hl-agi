"""Align repeated, silent and multi-phone spellings in a synthetic dictionary."""

import hashlib
import lzma
import struct

import pytest

from experiments.asr import small_graph_storage, small_lex_storage

_LABELS = b"<eps> 0\na 1\nbb 2\nknight 3\nnight 4\n#0 5\n<s> 6\n</s> 7\n"
_FIRST = 20


def _raw():
    # q and x have more phones than letters. knight and night are homophones.
    names = b"q\nx"
    symbols = [b"\x01", b"\x02", b"\x03\x04\x15", b"\x03\x04\x16", b"\x05\x06", b"\x07\x08\x09"]
    header = b"LEX1" + hashlib.sha256(_LABELS).digest() + struct.pack("<III", 3, 2, len(names))
    return header + b"\x80\x81" + names + b"\0".join(symbols)


def test_letter_alignment():
    transformed = small_lex_storage.transform(_raw(), _LABELS, _FIRST, False)
    assert transformed != _raw()
    assert small_lex_storage.transform(transformed, _LABELS, _FIRST, True) == _raw()
    with pytest.raises(ValueError, match="vocabulary"):
        small_lex_storage.transform(transformed, _LABELS + b"!", _FIRST, True)
    with pytest.raises(ValueError, match="Trailing"):
        small_lex_storage.transform(transformed + b"\0!", _LABELS, _FIRST, True)


def test_bind_context_to_pronunciations_across_recompression(tmp_path):
    from experiments.asr import small_lex

    lm = tmp_path / "lm"
    lm.write_bytes(b"word probabilities")
    path = tmp_path / small_lex.NAME
    path.write_bytes(lzma.compress(_raw()))
    legacy = small_lex._binding(tmp_path, lm, legacy=True)
    current = small_lex._binding(tmp_path, lm)
    assert legacy.startswith(b"CTX1") and current.startswith(b"CTX2")
    path.write_bytes(lzma.compress(_raw(), check=lzma.CHECK_CRC32))
    assert legacy != small_lex._binding(tmp_path, lm, legacy=True)
    assert current == small_lex._binding(tmp_path, lm)
    path.write_bytes(lzma.compress(_raw()[:-1]))
    assert current != small_lex._binding(tmp_path, lm)


def test_restore_lexicon_before_graph(tmp_path):
    folder = tmp_path / "en_graph"
    folder.mkdir()
    header = b"HLG1EN" + bytes(32)
    prefix = b"".join(struct.pack("<I", len(s)) + s for s in (_LABELS, b"#0 20\n"))
    graph = lzma.compress(header + prefix)
    (folder / "graph.xz").write_bytes(graph)
    data = small_lex_storage.transform(_raw(), _LABELS, _FIRST, False)
    rare = folder / "rare.xz"
    rare.write_bytes(small_lex_storage.MAGIC + lzma.compress(data))
    small_graph_storage.restore_graphs(tmp_path)
    assert rare.read_bytes() == lzma.compress(_raw())
    assert (folder / "graph.xz").read_bytes() == graph


def test_sorted_name_runs_keep_ids_and_costs():
    # More than 256 runs, non-ASCII, an apostrophe, and common prefixes longer than 31.
    words = [f"word-{i:04d}".encode() for i in range(512)][::-1]
    words.extend([b"don't", b"pa'ge", b"a" * 40, b"a" * 40 + b"b", "façade".encode()])
    text = b"\n".join(words)
    costs = bytes(i % 256 for i in range(len(words)))
    header = b"LEX1" + bytes(32) + struct.pack("<III", 2, len(words), len(text))
    data = header + costs + text + b"\0opaque pronunciations"
    packed = small_lex_storage._front(data)
    assert packed.startswith(b"LEX2")
    assert small_lex_storage._unfront(packed) == data
    with pytest.raises(ValueError, match="prefix"):
        small_lex_storage._unfront(packed[:-50])


def test_legacy_aligned_names_still_decode():
    data = _raw()
    keys = [b"a", b"bb", b"knight", b"night", b"q", b"x"]
    raw_paths = [b"\x01", b"\x02", b"\x03\x04", b"\x03\x04", b"\x05\x06", b"\x07\x08\x09"]
    phones, extra = small_lex_storage._align(keys, raw_paths)
    legacy = data[:53] + phones[small_lex_storage._order(keys)].tobytes() + extra
    assert small_lex_storage.transform(legacy, _LABELS, _FIRST, True) == data
