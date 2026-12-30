"""Lossless codec for Kaldi's expanded English trigram VectorFst.

Only the input labels, a first-visit bit per arc and exact weights are needed.
A state is the longest modeled suffix of the words consumed so far. The first
visit allocates the next ID, skipping the preallocated start state. Repeats
look up the suffix followed by the new word, falling back to a unigram.
"""

import struct

import numpy as np

# Little-endian OpenFst vector/standard v2 without embedded symbol tables.
_PREFIX = struct.pack("<II6sI8sII", 0x7EB2FDD6, 6, b"vector", 8, b"standard", 2, 0)
_HEADER = 66


def _shape(data):
    if len(data) < _HEADER or not data.startswith(_PREFIX):
        raise ValueError("Expected a little-endian standard VectorFst")
    start, states = struct.unpack_from("<qq", data, 42)
    if not 0 < start < states <= (len(data) - _HEADER) // 6:
        raise ValueError("Invalid VectorFst state count or start state")
    return start, states


def encode(lang_dir):
    data = (lang_dir / "G.fst").read_bytes()
    _, n = _shape(data)
    # Each state has a final weight, a 64-bit degree and that many 16-byte arcs.
    words = np.frombuffer(data, "<u4", offset=_HEADER)
    offsets = np.empty(n, np.int64)
    pos = 0
    for i in range(n):
        if pos + 3 > len(words) or words[pos + 2]:
            raise ValueError("Invalid VectorFst state")
        offsets[i] = pos
        pos += 3 + 4 * int(words[pos + 1])
    if pos != len(words):
        raise ValueError("Truncated or trailing VectorFst data")
    indices = offsets[:, None] + np.arange(3)
    states = words[indices]
    arcs = np.delete(words, indices).reshape(-1, 4)
    targets = arcs[:, 3]
    # A previously unseen destination is always a new maximum in this compiler.
    fresh = targets > np.maximum.accumulate(np.r_[np.uint32(0), targets[:-1]])
    payload = b"".join(
        (
            data[:_HEADER],
            states[:, 1].astype("<u2").tobytes(),
            states[:, 0].tobytes(),
            np.packbits(fresh).tobytes(),
            arcs[:, 0].astype("<u2").tobytes(),
            arcs[:, 2].tobytes(),
        )
    )
    if decode(payload) != data:
        raise ValueError("Unsupported English trigram topology or symbol IDs")
    return payload


def _destinations(start, counts, labels, fresh):
    n = len(counts)
    src = np.repeat(np.arange(n), counts)
    ids = np.delete(np.arange(1, n), start - 1)
    if len(ids) == 0 or len(ids) != fresh.sum():
        raise ValueError("Invalid first-visit flags")
    dest = np.zeros(len(labels), np.int64)
    dest[fresh] = ids
    # State zero enumerates unigrams. The suffix of a two-word history is
    # the second word, or zero if that word never begins a history.
    one = np.zeros(65536, np.int64)
    one[labels[: counts[0]]] = dest[: counts[0]]
    suffix = np.zeros(n, np.int64)
    suffix[ids] = one[labels[fresh]]
    suffix[: one.max() + 1] = 0

    # First visits are ordered by (state, word). Search in parallel for the
    # longest suffix, dropping the oldest word if the bigram does not exist.
    keys = src[fresh] * 65536 + labels[fresh]
    wanted = suffix[src] * 65536 + labels
    index = np.minimum(keys.searchsorted(wanted), len(keys) - 1)
    fallback = np.where(keys[index] == wanted, ids[index], one[labels])
    return np.where(labels == labels.max(), suffix[src], np.where(fresh, dest, fallback))


def decode(data):
    start, n = _shape(data)
    counts = np.frombuffer(data, "<u2", n, _HEADER)
    total = int(counts.sum())
    bits = (total + 7) // 8
    first = _HEADER + 6 * n
    if not total or first + bits + 6 * total != len(data):
        raise ValueError("Invalid English trigram payload length")
    fresh = np.unpackbits(np.frombuffer(data, "u1", bits, first), count=total).astype(bool)
    labels = np.frombuffer(data, "<u2", total, first + bits)
    # The only non-identity output label is the final #0 backoff arc (epsilon).
    arcs = np.empty((total, 4), "<u4")
    arcs[:, 0] = labels
    arcs[:, 1] = np.where(labels == labels.max(), 0, labels)
    arcs[:, 2] = np.frombuffer(data, "<u4", total, first + bits + total * 2)
    arcs[:, 3] = _destinations(start, counts, labels, fresh)

    packed = np.zeros(n * 3 + total * 4, "<u4")
    offsets = np.arange(n) * 3 + np.cumsum(counts, dtype=np.int64) * 4 - counts.astype(np.int64) * 4
    packed[offsets] = np.frombuffer(data, "<u4", n, _HEADER + 2 * n)
    packed[offsets + 1] = counts
    mask = np.ones(len(packed), bool)
    mask[offsets[:, None] + np.arange(3)] = False
    packed[mask] = arcs.ravel()
    return data[:_HEADER] + packed.tobytes()
