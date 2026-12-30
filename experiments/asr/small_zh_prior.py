"""Pruned modified Kneser-Ney masses. Dropped events back off to shorter contexts."""

import hashlib
import lzma
import zlib

import numpy as np

MAGIC = b"ZWP1"


def _digest(seed):
    return hashlib.sha256(seed[:36] + zlib.decompress(seed[36:])).digest()


def mass_codes(p, bins):
    return np.clip(np.rint(-np.log2(np.maximum(p, 1e-25)) * bins), 0, 255).astype("u1")


def encode(seed, prior, bins=4):
    return (
        MAGIC
        + _digest(seed)
        + bytes([bins])
        + lzma.compress(b"".join(mass_codes(p, bins).tobytes() for p in prior))
    )


def levels(tables, vocab, seed, data):
    if not data.startswith(MAGIC + _digest(seed)) or len(data) < 38 or not 1 <= data[36] <= 8:
        raise ValueError("Wrong Mandarin sparse prior or vocabulary")
    base, bos, eos = len(vocab), vocab["<s>"], vocab["</s>"]
    sizes = [len(keys) for keys, c in tables]
    packed = np.frombuffer(lzma.decompress(data[37:]), "u1")
    if len(packed) != sum(sizes):
        raise ValueError("Wrong prior length")
    bins = data[36]
    lookup = np.exp2(-np.arange(256, dtype="f8") / bins)
    chunks = np.split(packed, np.cumsum(sizes)[:-1])
    prev = tables[0][0]
    p = lookup[chunks[0]]
    p[prev == bos] = 0
    p /= p.sum()
    for order, (keys, _) in enumerate(tables[1:], 1):
        hist = keys // base
        start = np.r_[0, np.flatnonzero(hist[1:] != hist[:-1]) + 1]
        sizes = np.diff(np.r_[start, len(keys)])
        ids = prev.searchsorted(hist[start])
        if (
            np.any(ids >= len(prev))
            or not np.array_equal(prev[ids], hist[start])
            or np.any(hist[start] % base == eos)
        ):
            raise ValueError("Unknown sparse history")
        masses = lookup[chunks[order]]
        total = np.add.reduceat(masses, start)
        # Rounding occasionally fills an entire row. Leave a little lower-order mass.
        limit = np.minimum(total, 0.995)
        masses *= np.repeat(limit / total, sizes)
        backoff = np.ones(len(prev))
        backoff[ids] = 1 - limit
        yield prev, p, backoff
        suffix = prev.searchsorted(keys % base**order)
        if np.any(suffix >= len(prev)) or not np.array_equal(prev[suffix], keys % base**order):
            raise ValueError("Unknown sparse suffix")
        p = masses + p[suffix] * np.repeat(1 - limit, sizes)
        prev = keys
    yield prev, p, None
