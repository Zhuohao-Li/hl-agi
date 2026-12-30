"""The storage format must give the original byte stream back to every codec."""

import zlib

import pytest

from experiments.asr import small_storage as storage
from experiments.asr import small_zh


def test_exact_sparse_and_dense_suffix_tables():
    symbols = ["<eps>", "<unk>", *(chr(0x4E00 + i) for i in range(350)), "#0", "<s>", "</s>"]
    vocab = {word: i for i, word in enumerate(symbols)}
    # Include repeated four-grams, unseen words, tied fanouts, >255 successors,
    # sentence boundaries and distinct histories sharing the same suffix.
    rows = [f"甲{c}一丁" for c in symbols[2:-3]] + ["一丁一丁"] * 330 + ["丁一", "一", "丁一一丁"]
    tables = small_zh.lm._counts(rows, vocab)
    encoded = small_zh._encode(tables, vocab)
    raw = zlib.decompress(encoded)
    reordered = storage._reorder(raw, vocab["<s>"])
    assert storage._reorder(reordered, vocab["<s>"], inverse=True) == raw
    original = small_zh.MAGIC + bytes(32) + encoded
    name = "zh_lm/suffix.kn"
    packed = storage.store(name, original)
    assert storage.restore(name, packed) == original
    assert storage.restore(name, original) == original
    with pytest.raises(ValueError, match="Truncated"):
        storage._reorder(reordered[:-1], vocab["<s>"], inverse=True)
    with pytest.raises(ValueError, match="Trailing"):
        storage._reorder(raw + b"!", vocab["<s>"])


def test_sat_round_trip_and_fallback():
    name = "acoustic/tree.sat"
    original = zlib.compress(b"SAT1" + bytes(range(245)) * 5000)
    packed = storage.store(name, original)
    assert len(packed) < len(original)
    assert storage.restore(name, packed) == original
    assert storage.restore(name, original) == original
    assert storage.store(name, packed) == packed
    assert storage.store("other", original) == original
    with pytest.raises(ValueError, match="Corrupt"):
        storage.restore(name, packed[:-5])
    with pytest.raises(ValueError, match="Wrong"):
        storage.restore("zh_lm/suffix.kn", packed)


@pytest.mark.parametrize("header", [b"", b"FML1" + bytes(range(80)) * 4])
def test_speaker_basis_round_trip(header):
    name = "acoustic/en.basis"
    # Exercise every possible byte, including legacy data resembling HLR1.
    raw = header + b"HLR1" + (bytes(range(256)) * 513)[4 : 80 * 40 * 41]
    packed = storage.store(name, raw)
    assert len(packed) < len(raw)
    assert storage.restore(name, packed) == raw
    assert storage.restore(name, raw) == raw
    assert storage.store(name, packed) == packed
    assert storage.store(name, raw[:-1]) == raw[:-1]
    with pytest.raises(ValueError, match="Corrupt"):
        storage.restore(name, packed[:-5])
