"""Losslessly store SAT streams, speaker bases, and Mandarin n-gram lists inside the ASR bundle.

The old codecs still consume the original representation. A suffix's next
characters are ranked by the number of extensions already present in the
current order. This puts common choices near zero without storing a new table.
"""

import bz2
import lzma
import struct
import zlib
from io import BytesIO

import numpy as np

from . import small_sat_storage

_MAGIC = b"HLR1"
_SUFFIX = "zh_lm/suffix.kn"
_SAT = {"acoustic/en.sat", "acoustic/zh.sat", "acoustic/tree.sat"}
_BASIS = {"acoustic/en.basis", "acoustic/zh.basis", "acoustic/tree.basis"}
_ROWS = 80
_COUNT = _ROWS * 40 * 41


def _known_basis(data):
    return len(data) == _COUNT or (
        len(data) == _COUNT + 4 * (_ROWS + 1) and data.startswith(b"FML1")
    )


def _basis(data, inverse=False):
    # Group the same coordinate across directions. Zigzag signed bytes so
    # small coefficients of both signs are adjacent. Leave FML1 scales alone.
    x = np.frombuffer(data[-_COUNT:], "u1")
    if inverse:
        raw = ((x >> 1) ^ ((x & 1) * 255)).reshape(-1, _ROWS)
    else:
        signed = x.view("i1")
        raw = ((signed << 1) ^ (signed >> 7)).reshape(_ROWS, -1)
    return data[:-_COUNT] + raw.T.tobytes()


def _degrees(x):
    return np.floor(np.log2(x.clip(min=1))).astype("i4")


def _starts(lengths):
    return np.cumsum(lengths, dtype="i4") - lengths


def _rank(values, sizes, limits, suffix, inverse):
    # Every successor of ABC must also be a successor of BC. Within each
    # shorter history, rank possible symbols by fanout, breaking ties by ID.
    starts = _starts(limits)
    rows = np.repeat(np.arange(len(limits), dtype="i8"), limits)
    order = np.argsort((rows << 32) - sizes, kind="stable").astype("i4")
    if not inverse:
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order), dtype="i4")
        order = rank

    # Convert the gaps of each parent to indices into its suffix's child list.
    sums = np.r_[np.int32(0), np.cumsum(values + 1, dtype="i4")]
    current = sums[1:] - np.repeat(sums[_starts(sizes)], sizes) - 1
    if (current >= np.repeat(limits[suffix], sizes)).any() or (current < 0).any():
        raise ValueError("Invalid successor gap")
    offset = np.repeat(starts[suffix], sizes)
    slots = current + offset

    # Renumber and sort each parent's distinct 16-bit successors. Counts
    # remain in the original lexical order, recovered by the inverse sort.
    keys = np.repeat(np.arange(len(sizes), dtype="i8") << 16, sizes)
    keys += order[slots] - offset
    keys.sort()
    ids = keys.astype("u2").astype("i4")
    gaps = np.diff(ids, prepend=np.int32(-1)) - 1
    begin = _starts(sizes)[sizes > 0]
    gaps[begin] = ids[begin]
    return gaps, ids + offset if inverse else slots


def _permute(values, groups, inverse):
    index = np.argsort(groups, kind="stable")
    if not inverse:
        return values[index]
    result = np.empty_like(values)
    result[index] = values
    return result


def _reorder(data, bos, inverse=False):
    src, dst = BytesIO(data), BytesIO()

    def read(n, dtype):
        size = int(n) * np.dtype(dtype).itemsize
        raw = src.read(size)
        if len(raw) != size:
            raise ValueError("Truncated suffix data")
        return np.frombuffer(raw, dtype)

    def array(n):
        values = read(n, "u1").astype("i4")
        large = values == 255
        values[large] = read(large.sum(), "<u4")
        if (values < 0).any():
            raise ValueError("Invalid suffix count")
        return values

    def write(a):
        dst.write(a.clip(max=255).astype("u1").tobytes())
        dst.write(a[a >= 255].astype("<u4").tobytes())

    ids = read(int(read(1, "<u2")[0]), "<u2")
    dst.write(data[: src.tell()])
    suffix = np.zeros(len(ids), "i4")
    start = ids == bos
    limits = np.array([len(ids)], "i4")
    for n in range(3):
        # Group similar branching factors before entropy coding. These keys
        # are known in both directions before reading the grouped values.
        item = array(len(suffix))
        mapped = _permute(item, limits[suffix], inverse)
        write(mapped)
        sizes = mapped if inverse else item
        if (sizes > limits[suffix]).any():
            raise ValueError("Invalid child count")
        gaps = array(sizes.sum(dtype="i8"))
        groups = np.repeat(_degrees(limits[suffix]) * 16 + _degrees(sizes), sizes)
        if inverse:
            gaps = _permute(gaps, groups, True)
        out, suffix = _rank(gaps, sizes, limits, suffix, inverse)
        write(out if inverse else _permute(out, groups, False))
        start = np.repeat(start, sizes)
        counts = array(len(suffix) if n == 2 else start.sum())
        if n == 2:
            groups = np.repeat(_degrees(sizes), sizes) * 16 + _degrees(sizes[suffix])
            counts = _permute(counts, groups, inverse)
        write(counts)
        limits = sizes
    if src.read(1):
        raise ValueError("Trailing suffix data")
    return dst.getvalue()


def store(name, data, *, bos=None):
    """Keep legacy or unfamiliar representations untouched."""
    if name in _SAT and data[:4] in small_sat_storage.STRUCTURED:
        try:
            packed = small_sat_storage.TOPOLOGY + small_sat_storage.topology(data)
            if len(packed) < len(data) and restore(name, packed) == data:
                return packed
        except ValueError:
            pass
        return data
    if name in _SAT and data.startswith(b"x"):
        raw = zlib.decompress(data)
        if not raw.startswith(b"SAT1"):
            return data
        payload = small_sat_storage.transform(raw) if b"<DIMENSION> " in raw else raw
    elif name in _SAT and data.startswith(b"BZh"):
        raw = bz2.decompress(data)
        if not raw.startswith(b"SAT2"):
            return data
        payload = small_sat_storage.transform(raw)
    elif name in _BASIS and _known_basis(data):
        payload = _basis(data)
    elif name == _SUFFIX and data.startswith(b"KN4\x01"):
        raw = zlib.decompress(data[36:])
        # The packaged Kaldi vocabulary appends <s> and </s> after the lexicon.
        if bos is None:
            n = int.from_bytes(raw[:2], "little")
            bos = int.from_bytes(raw[2 * n - 2 : 2 * n], "little")
        payload = data[:36] + struct.pack("<H", bos) + _reorder(raw, bos)
    else:
        return data
    result = _MAGIC + lzma.compress(payload)
    if len(result) >= len(data) or restore(name, result) != data:
        return data
    return result


def restore(name, data):
    """Return the original seed before any graph or acoustic-model setup."""
    if name in _SAT and data.startswith(small_sat_storage.TOPOLOGY):
        return small_sat_storage.topology(data[4:], inverse=True)
    if name in _BASIS and _known_basis(data):
        return data
    if not data.startswith(_MAGIC) or (name != _SUFFIX and name not in _SAT and name not in _BASIS):
        return data
    try:
        payload = lzma.decompress(data[len(_MAGIC) :])
    except lzma.LZMAError as exc:
        raise ValueError("Corrupt ASR storage stream") from exc
    if name in _BASIS and _known_basis(payload):
        return _basis(payload, inverse=True)
    if name in _SAT and payload.startswith(small_sat_storage.MAGIC):
        return zlib.compress(small_sat_storage.transform(payload, inverse=True))
    if name in _SAT and payload.startswith(small_sat_storage.RELATIVE):
        return bz2.compress(small_sat_storage.transform(payload, inverse=True))
    if name in _SAT and payload.startswith(b"SAT1"):
        return zlib.compress(payload)
    if name == _SUFFIX and payload.startswith(b"KN4\x01") and len(payload) > 38:
        bos = int.from_bytes(payload[36:38], "little")
        raw = _reorder(payload[38:], bos, inverse=True)
        return payload[:36] + zlib.compress(raw)
    raise ValueError("Wrong ASR storage type")
