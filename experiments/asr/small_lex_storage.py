"""Group English pronunciation bytes by the spelling around each letter.

The alignment is used only during packing. A zero marks a silent letter.
The decoder sorts the same spelling contexts, skips the zeros and restores
the homophone suffixes. No alignment model or external dictionary is shipped.
"""

import hashlib
import struct
from io import BytesIO
from itertools import pairwise

import numpy as np

from . import small_lex

MAGIC = b"LSX1"


def _costs(keys, paths, exact):
    # Seed the monotone alignment from spellings with one phone per letter.
    def join(rows):
        return np.frombuffer(b"".join(rows[i] for i in exact), "u1")

    pair = 256 * join(keys).astype("i4") + join(paths)
    hits = np.bincount(pair, minlength=65536).reshape(256, 256) + 1
    return np.rint(-16 * np.log2(hits / hits.sum(axis=1, keepdims=True))).astype("i4")


def _align(keys, paths):
    widths = np.array([len(k) for k in keys])
    lengths = np.array([len(p) for p in paths])
    scores = _costs(keys, paths, np.flatnonzero(widths == lengths))
    offsets = np.cumsum(widths) - widths
    text = np.frombuffer(b"".join(keys), "u1")
    result = np.zeros(len(text), "u1")
    # Spellings shorter than their pronunciations use a verbatim side list.
    long = lengths > widths
    result[offsets[long]] = 255
    for size in np.unique(widths[~long]):
        ix = np.flatnonzero((widths == size) & ~long)
        slots = offsets[ix, None] + np.arange(size)
        letters = text[slots]
        phones = b"".join(paths[i].ljust(size, b"\0") for i in ix)
        target = np.frombuffer(phones, "u1").reshape(-1, size)
        # Each letter either emits the next phone or keeps the old cost.
        cost = np.full((len(ix), size + 1), 1 << 28, "i4")
        cost[:, 0] = 0
        choices = []
        for i in range(size):
            emit = cost[:, : i + 1] + scores[letters[:, i, None], target[:, : i + 1]]
            skip = cost[:, 1 : i + 2]
            choices.append(emit < skip)
            np.minimum(emit, skip, out=skip)
        rows = np.arange(len(ix))
        j = lengths[ix].copy()
        for i in reversed(range(size)):
            take = (j > 0) & choices[i][rows, j - 1]
            result[slots[:, i]] = np.where(take, target[rows, j - 1], 0)
            j -= take
    extra = b"\0".join(paths[i] for i in np.flatnonzero(long))
    return result, extra


def _order(keys):
    # Group common graphemes like "th" and "-tion" without a stored tree.
    pad = b"\0" * 3
    x = np.frombuffer(pad + pad.join(keys) + pad, "u1")
    center = np.flatnonzero(x)
    return np.lexsort([x[center + i] for i in (-3, 3, -2, 2, -1, 1, 0)])


def _expand(keys, order, body, first):
    data = np.empty(len(order), "u1")
    data[order] = np.frombuffer(body, "u1", len(order))
    extra = body[len(order) :]
    more = iter(extra.split(b"\0") if extra else ())
    rows = BytesIO(data.tobytes())
    paths = []
    for key in keys:
        path = rows.read(len(key)).replace(b"\0", b"")
        if path == b"\xff":
            path = next(more, b"")
        if not path or max(path) >= first:
            raise ValueError("Invalid aligned pronunciation")
        paths.append(path)
    if next(more, None) is not None:
        raise ValueError("Trailing pronunciations")
    return small_lex._homophones(paths, first)[1]


def _front(raw):
    """Words sharing the same training frequency usually form alphabetical runs."""
    count, size = struct.unpack_from("<II", raw, 40)
    start = 48 + count
    names = raw[start : start + size].splitlines()
    # Keep 0..31 free for prefix lengths. Preserve unusual spellings verbatim.
    if not count or len(names) != count or any(min(w, default=0) < 32 for w in names):
        return raw
    runs = np.cumsum([0] + [a > b for a, b in pairwise(names)])
    order = sorted(range(count), key=names.__getitem__)
    ids = runs[order].astype("<u4").view("u1").reshape(-1, 4)
    encoded = bytearray()
    prev = b""
    for i in order:
        name = names[i]
        n = 0
        while n < min(31, len(prev), len(name)) and prev[n] == name[n]:
            n += 1
        encoded.append(n)
        encoded.extend(name[n:])
        prev = name
    return (
        b"LEX2"
        + raw[4:44]
        + struct.pack("<I", len(encoded))
        + raw[48:start]
        + ids.T.tobytes()
        + encoded
        + raw[start + size :]
    )


def _unfront(raw):
    count, size = struct.unpack_from("<II", raw, 40)
    start = 48 + count
    pos = start + 4 * count
    ids = np.frombuffer(raw, "u1", 4 * count, start).reshape(4, count).T.copy().view("<u4").ravel()
    encoded = raw[pos : pos + size]
    slots = np.flatnonzero(np.frombuffer(encoded, "u1") < 32).tolist()
    if len(encoded) != size or not count or len(slots) != count or slots[0]:
        raise ValueError("Invalid English prefix stream")
    names = []
    prev = b""
    for i, j in zip(slots, slots[1:] + [size], strict=True):
        if encoded[i] > len(prev) or j == i + 1:
            raise ValueError("Invalid English prefix length")
        prev = prev[: encoded[i]] + encoded[i + 1 : j]
        names.append(prev)
    # A stable sort restores word IDs because order inside each run is unchanged.
    words = b"\n".join(names[i] for i in np.argsort(ids, kind="stable"))
    return (
        b"LEX1"
        + raw[4:44]
        + struct.pack("<I", len(words))
        + raw[48:start]
        + words
        + raw[pos + size :]
    )


def transform(raw, labels, first, inverse):
    """Preserve every word ID, cost and phone while grouping similar spellings."""
    if inverse and len(raw) >= 48 and raw.startswith(b"LEX2"):
        raw = _unfront(raw)
    if len(raw) < 48 or raw[:36] != b"LEX1" + hashlib.sha256(labels).digest():
        raise ValueError("Wrong base vocabulary")
    _, count, size = struct.unpack_from("<III", raw, 36)
    start = 48 + count
    end = start + size
    base = {row.split()[0] for row in labels.splitlines()}
    names = raw[start:end].splitlines()
    keys = sorted((base | set(names)) - {b"<eps>", b"<s>", b"</s>", b"#0"})
    if not 0 < first < 256 or len(keys) != len(base) + count - 4:
        raise ValueError("Invalid pronunciation labels")
    order = _order(keys)
    if inverse:
        return raw[:end] + _expand(keys, order, raw[end:], first)
    paths = [v[:-1] if v and v[-1] >= first else v for v in raw[end:].split(b"\0")]
    if len(paths) != len(keys) or not all(paths):
        raise ValueError("Invalid pronunciation count")
    aligned, extra = _align(keys, paths)
    return _front(raw[:end] + aligned[order].tobytes() + extra)
