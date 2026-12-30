"""Lossless running-mean prediction for SAT1 and SAT2 fixed-point arrays.

Within each PDF, the preceding Gaussians give a useful predictor. A shared
feature mean counts as one prior observation. Encode signed residuals with
interleaved signs and split off nearly uniform low bits before XZ compression.
"""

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
