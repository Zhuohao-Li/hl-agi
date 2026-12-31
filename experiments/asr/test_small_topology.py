"""Byte-level checks for acoustic metadata packing and its storage fallback."""

import lzma
import struct
import zlib
from decimal import localcontext

import numpy as np
import pytest

from experiments.asr import small_acoustic as sat
from experiments.asr import small_sat_storage as codec
from experiments.asr import small_storage as storage


def _header(probs):
    triples = b"".join(sat._int(i) + sat._int(2) + sat._int(i % 3) for i in range(32))
    return (
        b"\0B<TransitionModel> <Triples> "
        + sat._int(32)
        + triples
        + b"</Triples> <LogProbs> FV "
        + sat._int(len(probs))
        + probs.tobytes()
        + b"</LogProbs> </TransitionModel> <DIMENSION> "
        + sat._int(8)
        + b"<NUMPDFS> "
        + sat._int(3)
    )


def _seed(tag):
    lattice = tag.startswith(b"GMC")
    p = np.linspace(0.01, 0.99, 1024)
    probs = np.r_[0, np.column_stack((np.log(p), np.log1p(-p))).ravel()].astype("<f4")
    tree = b"tree " + b"".join(b"CE " + sat._int(i % 3) for i in range(100))
    lda = b"\0BFM " + sat._int(8) + sat._int(2) + np.arange(16, dtype="<f4").tobytes()
    parts = (lda, tree, b"\n", b"-x", _header(probs))
    header = b"".join(sat._int(len(b)) + b for b in parts)
    if lattice:
        counts = np.array([2, 1, 2], "<u2")
        header = struct.pack("<HH", 200, 400) + header + counts.tobytes() + bytes(range(10))
    xz = lzma.compress(header + b"tail", preset=4 if lattice else 6)
    prefix = b"\x04" if lattice else struct.pack("<HHH", 30, 60, 32)
    payload = prefix + struct.pack("<I", len(xz)) + xz + b"opaque entropy stream"
    return tag + struct.pack("<I", zlib.crc32(payload)) + payload


@pytest.mark.parametrize("tag", [b"GMC6", b"GMC7", b"PRD3"])
def test_metadata_exact_and_idempotent(tag):
    key = "acoustic/en.sat"
    original = _seed(tag)
    encoded = storage.store(key, original)
    assert len(encoded) < len(original) and encoded.startswith(codec.TOPOLOGY)
    assert storage.store(key, encoded) == encoded
    assert storage.restore(key, original) == original
    with localcontext() as ctx:
        ctx.prec = 5
        assert storage.restore(key, encoded) == original
    assert storage.store("other", original) == original
    assert storage.restore("other", encoded) == encoded
    for damaged in (encoded[:-1], encoded + b"tail", encoded[:10] + b"?" + encoded[11:]):
        with pytest.raises(ValueError):
            storage.restore(key, damaged)
    for unknown in (tag, tag + b"unknown", original[:-1], original + b"extra"):
        assert storage.store(key, unknown) == unknown


@pytest.mark.parametrize("trailing", [False, True])
def test_unpaired_and_exception_probabilities(trailing):
    probs = np.array([0, -0.2, -0.5, -10, -20, -1e-20, -0.0, -1e10, -8, -2], "<f4")
    raw = _header(probs if trailing else probs[:-1])
    paired = codec._transitions(raw, False)
    assert paired != raw
    assert codec._transitions(paired, True) == raw


def test_repeated_leaves_and_invalid_leaf_count():
    raw = b"CE " + sat._int(5) + b"CE " + sat._int(31)
    encoded = codec._leaves(raw, False)
    assert codec._leaves(encoded, True) == raw
    with pytest.raises(ValueError):
        codec._leaves(encoded[:-1], True)
    with pytest.raises(ValueError):
        codec._leaves(b"CE \x04", False)


def test_metadata_crc_survives_a_different_xz_encoder(monkeypatch):
    seed = _seed(b"GMC7")
    packed = codec.topology(seed)
    compress = lzma.compress
    monkeypatch.setattr(lzma, "compress", lambda data, **_: compress(data, preset=1))
    restored = codec.topology(packed, inverse=True)
    assert restored[4:8] == struct.pack("<I", zlib.crc32(restored[8:]))

    def parts(blob):
        end = 13 + struct.unpack_from("<I", blob, 9)[0]
        return blob[:4], blob[8:9], lzma.decompress(blob[13:end]), blob[end:]

    assert parts(restored) == parts(seed)
    # A valid outer CRC must not mask an incorrect metadata reconstruction.
    wrong = packed[4:8] + bytes(4) + packed[12:]
    with pytest.raises(ValueError, match="metadata checksum"):
        codec.topology(struct.pack("<I", zlib.crc32(wrong)) + wrong, inverse=True)
