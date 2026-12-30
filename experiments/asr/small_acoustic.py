"""A fixed-point codec for matching Kaldi SAT and alignment GMMs.

Transitions, tree, feature transform and mixture weights stay bit-exact. Store
means and log precisions (not products), with the second model as integer
deltas. Kaldi's DiagGmm::Read recomputes the optional Gaussian constants.
"""

import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np

_SIDE = ("final.mat", "tree", "cmvn_opts", "splice_opts")
_MODELS = ("final.mdl", "final.alimdl")
_PDF = b"<DiagGMM> "
_WEIGHTS = b"<WEIGHTS> FV "
_MEANS = b"<MEANS_INVVARS> FM "
_INV = b"<INV_VARS> FM "
_END = b"</DiagGMM> "


def _take(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated SAT file")
    return data


def _int(n):
    return struct.pack("<Bi", 4, n)


def _size(stream):
    width, n = struct.unpack("<Bi", _take(stream, 5))
    if width != 4 or n < 0:
        raise ValueError("Expected Kaldi int32 size")
    return n


def _expect(stream, token):
    if _take(stream, len(token)) != token:
        raise ValueError("Unsupported Kaldi GMM format")


def _shape(header):
    tail = BytesIO(header[header.rindex(b"<DIMENSION> ") :])
    _expect(tail, b"<DIMENSION> ")
    dim = _size(tail)
    _expect(tail, b"<NUMPDFS> ")
    pdfs = _size(tail)
    if not dim or not pdfs or tail.read():
        raise ValueError("Invalid acoustic model header")
    return dim, pdfs


def _read(data):
    header = data[: data.index(_PDF)]
    dim, pdfs = _shape(header)
    stream = BytesIO(data)
    stream.seek(len(header))
    counts, weights, means, prec = [], [], [], []
    constants = b"<GCONSTS> FV "
    for _ in range(pdfs):
        _expect(stream, _PDF)
        if data.startswith(constants, stream.tell()):
            stream.read(len(constants))
            _take(stream, _size(stream) * 4)
        _expect(stream, _WEIGHTS)
        n = _size(stream)
        if not n:
            raise ValueError("Empty Gaussian mixture")
        counts.append(_int(n))
        weights.append(_take(stream, 4 * n))
        for name, rows in ((_MEANS, means), (_INV, prec)):
            _expect(stream, name + _int(n) + _int(dim))
            rows.append(_take(stream, n * dim * 4))
        _expect(stream, _END)
    if stream.read():
        raise ValueError("Trailing acoustic model data")
    m, p = (np.frombuffer(b"".join(parts), "<f4").reshape(-1, dim) for parts in (means, prec))
    if not np.all(p > 0):
        raise ValueError("Expected positive precisions")
    return header, b"".join(counts), b"".join(weights), np.stack((m / p, np.log(p)))


def _scale(bits):
    if type(bits) is not int or not 6 <= bits <= 13:
        raise ValueError("Expected integer precision parameter bits in [6, 13]")
    # An error of at most 2^(1-bits) in each mean, twice that in log precision.
    return np.array([2 ** (bits - 2), 2 ** (bits - 3)], dtype=np.float32)[:, None, None]


def pack(sat, bits=12):
    """Encode exp/sat into one self-contained byte string, excluding the graph."""
    scale = _scale(bits)
    sat = Path(sat)
    header, counts, weights, first = _read((sat / _MODELS[0]).read_bytes())
    h, c, w, second = _read((sat / _MODELS[1]).read_bytes())
    if (h, c) != (header, counts):
        raise ValueError("SAT alignment requires matching topology and mixture counts")
    pair = np.rint(np.stack((first, second)) * scale)
    pair[1] -= pair[0]
    if not np.all((pair >= -32768) & (pair <= 32767)):
        raise ValueError("SAT parameters out of range, reduce bits")
    # Separate the near-random low bytes from the small, repetitive high bytes.
    raw = pair.transpose(0, 1, 3, 2).astype("<i2", order="C").view(np.uint8)
    buf = BytesIO()
    buf.write(b"SAT1" + bytes([bits]))
    for part in [(sat / f).read_bytes() for f in _SIDE] + [header]:
        buf.write(_int(len(part)) + part)
    buf.write(counts + weights + w)
    buf.write(raw.reshape(-1, 2).T.tobytes())
    return zlib.compress(buf.getvalue())


def unpack(data, sat):
    """Materialize a new exp/sat without referring to any training files."""
    try:
        stream = BytesIO(zlib.decompress(data))
    except zlib.error as exc:
        raise ValueError("Invalid compressed SAT stream") from exc
    _expect(stream, b"SAT1")
    scale = _scale(_take(stream, 1)[0])
    files = {name: _take(stream, _size(stream)) for name in _SIDE}
    header = _take(stream, _size(stream))
    dim, pdfs = _shape(header)
    counts = [_size(stream) for _ in range(pdfs)]
    total = sum(counts)
    weights = [_take(stream, total * 4) for _ in _MODELS]
    raw = _take(stream, total * dim * 4 * 2)
    if stream.read() or not min(counts):
        raise ValueError("Invalid SAT payload")
    pair = np.frombuffer(raw, np.uint8).reshape(2, -1).T.copy().view("<i2")
    pair = pair.reshape(2, 2, dim, total).transpose(0, 1, 3, 2).astype(np.float32)
    pair[1] += pair[0]
    pair /= scale
    for name, w, (m, logp) in zip(_MODELS, weights, pair, strict=True):
        p = np.exp(logp)
        m *= p
        model = BytesIO()
        model.write(header)
        start = 0
        for n in counts:
            end = start + n
            model.write(_PDF + _WEIGHTS + _int(n) + w[4 * start : 4 * end])
            for tag, matrix in ((_MEANS, m), (_INV, p)):
                model.write(tag + _int(n) + _int(dim))
                model.write(matrix[start:end].astype("<f4", copy=False).tobytes())
            model.write(_END)
            start = end
        files[name] = model.getvalue()
    sat = Path(sat)
    sat.mkdir(parents=True, exist_ok=True)
    for name in files:
        if (sat / name).exists() or (sat / name).is_symlink():
            raise FileExistsError(sat / name)
    for name, content in files.items():
        with (sat / name).open("xb") as out:
            out.write(content)
