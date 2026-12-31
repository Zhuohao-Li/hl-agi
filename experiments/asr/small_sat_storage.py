"""Lossless running-mean prediction for SAT1 and SAT2 fixed-point arrays.

Within each PDF, the preceding Gaussians give a useful predictor. A shared
feature mean counts as one prior observation. Encode signed residuals with
interleaved signs and split off nearly uniform low bits before XZ compression.
"""

import lzma
import struct
import zlib
from decimal import Context, Decimal, localcontext
from io import BytesIO

import numpy as np

from . import small_acoustic as sat

MAGIC = b"SPR1"
RELATIVE = b"SPR2"
_BITS = (5, 3, 3, 3)  # means, log precisions, and their two alignment deltas
_REL_BITS = (1, 1, 4, 4)


def _residual(mat, count, bias, inverse):
    total = np.repeat(bias[:, None], len(count), axis=1)
    begin = np.cumsum(count) - count
    result = np.empty_like(mat)
    for step in range(int(count.max())):
        active = np.flatnonzero(count > step)
        columns = begin[active] + step
        estimate = total[:, active] // (step + 1)
        value = mat[:, columns] + estimate if inverse else mat[:, columns]
        total[:, active] += value
        result[:, columns] = value if inverse else value - estimate
    return result


def transform(payload, *, inverse=False):
    stream = BytesIO(payload)
    relative = payload.startswith(RELATIVE if inverse else b"SAT2")
    original_tag, packed_tag = (b"SAT2", RELATIVE) if relative else (b"SAT1", MAGIC)
    sat._expect(stream, packed_tag if inverse else original_tag)
    sat._take(stream, 5 if relative else 1)
    for _ in range(len(sat._SIDE) + 1):
        part = sat._take(stream, sat._size(stream))
    dim, pdfs = sat._shape(part)
    count = np.array([sat._size(stream) for _ in range(pdfs)])
    if not count.min():
        raise ValueError("Empty Gaussian mixture")
    width = int(count.sum())
    buf = BytesIO()
    buf.write(original_tag if inverse else packed_tag)
    buf.write(payload[4 : stream.tell()])
    weights = sat._take(stream, width * 8)
    if relative:
        # Separate the nearly constant high bytes of each float.
        shape = (4, -1) if inverse else (-1, 4)
        weights = np.frombuffer(weights, "u1").reshape(shape).T.tobytes()
    buf.write(weights)
    size = dim * width

    def read(n, dtype):
        return np.frombuffer(sat._take(stream, int(n) * np.dtype(dtype).itemsize), dtype)

    if not inverse:
        if relative:
            raw = sat._read_codes(stream, 4 * size)
        else:
            raw = read(8 * size, "u1").reshape(2, -1).T.copy().view("<i2")
        original = raw.reshape(4, dim, width)
    out = []
    for i, bits in enumerate(_REL_BITS if relative else _BITS):
        shifts = np.arange(bits, dtype="u1")
        if not inverse:
            mat = original[i].astype("i4")
            bias = mat.mean(axis=-1).astype("i4")
            residual = _residual(mat, count, bias, False).ravel()
            codes = (residual << 1) ^ (residual >> 31)
            high = codes >> bits
            buf.write(bias.astype("<i2").tobytes())
            buf.write(high.clip(max=255).astype("u1").tobytes())
            buf.write(high[high >= 255].astype("<u2").tobytes())
            low = (codes[:, None].astype("u1") >> shifts) & 1
            buf.write(np.packbits(low).tobytes())
        else:
            bias = read(dim, "<i2").astype("i4")
            high = read(size, "u1").astype("i4")
            hit = high == 255
            high[hit] = read(hit.sum(), "<u2")
            packed = read((size * bits + 7) // 8, "u1")
            low = np.unpackbits(packed, count=size * bits).reshape(-1, bits)
            codes = (high << bits) + (low << shifts).sum(axis=1, dtype="i4")
            mat = ((codes >> 1) ^ -(codes & 1)).reshape(dim, width)
            out.append(_residual(mat, count, bias, True))
    if inverse:
        values = np.stack(out)
        if values.min() < (-32767 if relative else -32768) or values.max() > 32767:
            raise ValueError("SAT residual overflow")
        if relative:
            sat._write_codes(buf, values.ravel())
        else:
            buf.write(values.astype("<i2").view("u1").reshape(-1, 2).T.tobytes())
    if stream.read(1):
        raise ValueError("Trailing SAT parameters")
    return buf.getvalue()


# GMC6/7 and PRD3 store their transition model and tree in an XZ header.
# Only repackage this header, leaving all entropy-coded parameter bits alone.
TOPOLOGY = b"KTP1"
STRUCTURED = (b"GMC6", b"GMC7", b"PRD3")


def _planes(data, width, inverse):
    shape = (width, -1) if inverse else (-1, width)
    return np.frombuffer(data, "u1").reshape(shape).T.tobytes()


def _leaves(tree, inverse):
    # Keep the repeated tree structure together. CE carries one int32 leaf.
    marker = b"CE \x04"
    if not inverse:
        first, *parts = tree.split(marker)
        leaves = b"".join(p[:4] for p in parts)
        if len(leaves) != 4 * len(parts):
            raise ValueError("Truncated decision tree")
        rest = first + b"".join(marker + p[4:] for p in parts)
        return sat._int(len(leaves)) + _planes(leaves, 4, False) + rest
    src = BytesIO(tree)
    leaves = _planes(sat._take(src, sat._size(src)), 4, True)
    first, *parts = src.read().split(marker)
    if len(leaves) != 4 * len(parts):
        raise ValueError("Invalid leaf count")
    return first + b"".join(marker + leaves[4 * i : 4 * i + 4] + p for i, p in enumerate(parts))


def _transitions(header, inverse):
    raw = bytearray(header)
    key = b"<Triples> \x04"
    start = raw.index(key) + len(key) + 4
    end = start + 15 * struct.unpack_from("<I", raw, start - 4)[0]
    if end > len(raw):
        raise ValueError("Truncated transition triples")
    raw[start:end] = _planes(raw[start:end], 15, inverse)
    key = b"<LogProbs> FV \x04"
    start = raw.index(key, end) + len(key) + 4
    n = struct.unpack_from("<I", raw, start - 4)[0]
    # Transition ID zero is unused. For each subsequent pair, predict a
    # self-loop's log complement and retain all signed float32 bit errors.
    # Other topologies are equally reversible, with more nonzero errors.
    words = np.frombuffer(raw, "<u4", n, start)
    pair = words[1 : n if n % 2 else n - 1].reshape(-1, 2)
    x, pos = np.unique(pair[:, 0].view("<f4"), return_inverse=True)
    # Decimal keeps the prediction independent of the platform's libm.
    with localcontext(Context(prec=22)):
        table = [
            float((1 - Decimal.from_float(float(p)).exp()).ln()) if -100 < p < -1e-12 else 0
            for p in x
        ]
    predicted = np.asarray(table, "<f4").view("<u4")[pos]
    target = pair[:, 1]
    if inverse:
        target[:] = predicted + ((target >> 1) ^ -(target & 1))
    else:
        delta = (target - predicted).view("<i4")
        target[:] = (delta << 1) ^ (delta >> 31)
    return raw


def _metadata(data, lattice, inverse):
    src, out = BytesIO(data), BytesIO()
    if lattice:
        out.write(sat._take(src, 4))
    for name in (*sat._SIDE, "header"):
        part = sat._take(src, sat._size(src))
        if name == "tree":
            part = _leaves(part, inverse)
        elif name == "final.mat" and part.startswith(b"\0BFM "):
            part = part[:15] + _planes(part[15:], 4, inverse)
        elif name == "header":
            part = _transitions(part, inverse)
        out.write(sat._int(len(part)) + part)
    if lattice:
        # Group similar mixture weights by PDF size without storing an index.
        _, pdfs = sat._shape(part)
        raw = sat._take(src, 2 * pdfs)
        counts = np.frombuffer(raw, "<u2").astype("i4")
        weights = np.frombuffer(sat._take(src, int(counts.sum()) * 2), "u1").reshape(2, -1)
        order = np.argsort(np.repeat(counts, counts), kind="stable")
        if inverse:
            order = np.argsort(order)
        out.write(raw + weights[:, order].tobytes())
    return out.getvalue() + src.read()


def topology(data, *, inverse=False):
    """Check the uncompressed header independently of the host's XZ encoder."""
    if inverse:
        if data[:4] != struct.pack("<I", zlib.crc32(data[4:])):
            raise ValueError("Corrupt topology storage")
        data = data[4:]
    elif data[4:8] != struct.pack("<I", zlib.crc32(data[8:])):
        raise ValueError("Acoustic seed checksum mismatch")
    if data[:4] not in STRUCTURED:
        raise ValueError("Unexpected acoustic metadata type")
    lattice = data.startswith(b"GMC")
    # After the tag and CRC, GMC stores a size marker and PRD three uint16s.
    start = 9 if lattice else 14
    try:
        length = struct.unpack_from("<I", data, start)[0]
        end = start + 4 + length
        raw = lzma.decompress(data[start + 4 : end])
        transformed = _metadata(raw, lattice, inverse)
        packed = lzma.compress(transformed, preset=6 if inverse and not lattice else 4)
    except (struct.error, lzma.LZMAError) as exc:
        raise ValueError("Corrupt acoustic metadata") from exc
    body = data[8:start] + struct.pack("<I", len(packed)) + packed + data[end:]
    if inverse:
        if data[4:8] != struct.pack("<I", zlib.crc32(transformed)):
            raise ValueError("Restored acoustic metadata checksum mismatch")
        return data[:4] + struct.pack("<I", zlib.crc32(body)) + body
    result = data[:4] + struct.pack("<I", zlib.crc32(raw)) + body
    return struct.pack("<I", zlib.crc32(result)) + result
