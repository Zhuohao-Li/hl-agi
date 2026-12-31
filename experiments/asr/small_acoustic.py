"""A fixed-point codec for matching Kaldi SAT and alignment GMMs.

Transitions, tree, feature transform and mixture weights stay bit-exact. Store
means and log precisions. SAT1 uses absolute fixed-point differences. SAT2
uses local standard deviations and residuals against the restored model.
Kaldi's DiagGmm::Read recomputes the optional Gaussian constants.
"""

import bz2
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


def _load(sat):
    sat = Path(sat)
    header, counts, weights, first = _read((sat / _MODELS[0]).read_bytes())
    h, c, w, second = _read((sat / _MODELS[1]).read_bytes())
    if (h, c) != (header, counts):
        raise ValueError("SAT alignment requires matching topology and mixture counts")
    return sat, header, counts, weights, w, first, second


def pack(sat, bits=12):
    """Encode exp/sat into one self-contained byte string, excluding the graph."""
    scale = _scale(bits)
    sat, header, counts, weights, w, first, second = _load(sat)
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


def _restore(codes, center, step):
    logp = center[1] + codes[1] * (np.sqrt(2.0) * step)
    if np.max(np.abs(logp)) > 80:
        raise ValueError("Invalid SAT2 precision")
    mean = center[0] + codes[0] * step * np.exp(-0.5 * logp)
    return np.stack((mean, logp))


def _relative(params, center, step):
    # Local Gaussian KL ~= (delta_mean / sigma)^2 / 2 + delta_logp^2 / 4.
    # Reconstruct log precision before coding the mean, so both sides use the
    # same scale and a narrow Gaussian gets a finer grid automatically.
    logp = np.rint((params[1] - center[1]) / (np.sqrt(2.0) * step))
    scale = np.exp(0.5 * (center[1] + logp * (np.sqrt(2.0) * step)))
    q = np.stack((np.rint((params[0] - center[0]) * scale / step), logp))
    if not np.all(np.abs(q) < 32768):
        raise ValueError("Out-of-range SAT2 coordinate")
    return q.astype("<i2")


def _grid_weights(counts, raw, bits):
    """Free mantissa bits for finer SI coordinates while preserving rare components."""
    if type(bits) is not int or bits not in (15, 16):
        raise ValueError("Expected a 15- or 16-bit probability grid")
    sizes = np.frombuffer(counts, "u1,<i4")["f1"]
    w = np.frombuffer(raw, "<f4")
    if not len(sizes) or sizes.min() < 1 or sizes.sum() != len(w) or not np.all(w > 0):
        raise ValueError("Invalid Gaussian weights")
    starts = np.cumsum(sizes) - sizes
    if not np.allclose(np.add.reduceat(w.astype("f8"), starts), 1):
        raise ValueError("Unnormalized Gaussian weights")
    grid = 1 << bits
    q = np.where(w < 8 / grid, w, np.rint(w * grid) / grid)
    # Absorb each state's rounding residual in its most probable component.
    peaks = [i + w[i : i + n].argmax() for i, n in zip(starts, sizes, strict=True)]
    q[peaks] += 1 - np.add.reduceat(q.astype("f8"), starts)
    if not np.all(q > 0):
        raise ValueError("Gaussian weight rounding underflow")
    return q.astype("<f4", copy=False).tobytes()


def pack_relative(sat, sat_step=24, si_step=48, *, weight_bits=None):
    """Quantize SAT and alignment means in thousandths of a standard deviation."""
    if any(type(v) is not int or not 1 <= v <= 500 for v in (sat_step, si_step)):
        raise ValueError("Expected integer SAT2 steps in [1, 500]")
    sat, header, counts, weights, w, first, second = _load(sat)
    if weight_bits is not None:
        weights = _grid_weights(counts, weights, weight_bits)
        w = _grid_weights(counts, w, weight_bits)
    qa = _relative(first.astype("f8"), (0, 0), sat_step / 1000)
    restored = _restore(qa, (0, 0), sat_step / 1000)
    # Residuals against decoded SAT avoid compounding the first rounding error.
    qb = _relative(second.astype("f8"), restored, si_step / 1000)
    buf = BytesIO()
    buf.write(b"SAT2" + struct.pack("<HHB", sat_step, si_step, 0))
    for part in [(sat / f).read_bytes() for f in _SIDE] + [header]:
        buf.write(_int(len(part)) + part)
    buf.write(counts + weights + w)
    # Dimension-major byte streams. Reserve -128 as an escape for wider codes.
    q = np.concatenate((qa, qb)).transpose(0, 2, 1).flatten()
    _write_codes(buf, q)
    return bz2.compress(buf.getvalue())


def _write_codes(buf, q):
    wide = np.abs(q) > 127
    buf.write(np.where(wide, -128, q).astype("i1").tobytes())
    buf.write(q[wide].astype("<i2").tobytes())


def _read_codes(stream, n):
    q = np.frombuffer(_take(stream, n), "i1").astype("i4")
    wide = q == -128
    q[wide] = np.frombuffer(_take(stream, 2 * int(wide.sum())), "<i2")
    if np.any(np.abs(q[wide]) < 128) or np.any(q[wide] == -32768):
        raise ValueError("Invalid SAT2 wide code")
    return q


def _unpack_relative(stream, total, dim, sat_step, si_step):
    q = _read_codes(stream, 4 * total * dim).astype("f8")
    qa, qb = q.reshape(2, 2, dim, total).transpose(0, 1, 3, 2)
    first = _restore(qa, (0, 0), sat_step / 1000)
    second = _restore(qb, first, si_step / 1000)
    return np.stack((first, second)).astype("f4")


def unpack(data, sat):
    """Materialize a new exp/sat without referring to any training files."""
    if data.startswith((b"GMC4", b"GMC5", b"GMC6", b"GMC7")):
        from . import small_lattice

        return small_lattice.unpack(data, sat)
    if data.startswith(b"GMC3"):
        from . import small_centroids

        return small_centroids.unpack(data, sat)
    if data[:4] in (b"PRD1", b"PRD2", b"PRD3"):
        from . import small_fidelity

        relative = True
        stream = BytesIO(small_fidelity.expand(data))
    else:
        relative = data.startswith(b"BZh")
        try:
            stream = BytesIO(bz2.decompress(data) if relative else zlib.decompress(data))
        except (ValueError, OSError, EOFError, zlib.error) as exc:
            raise ValueError("Invalid compressed SAT stream") from exc
    if relative:
        _expect(stream, b"SAT2")
        sa, sb, flags = struct.unpack("<HHB", _take(stream, 5))
        if not 1 <= sa <= 500 or not 1 <= sb <= 500 or flags:
            raise ValueError("Invalid SAT2 parameters")
    else:
        _expect(stream, b"SAT1")
        scale = _scale(_take(stream, 1)[0])
    files = {name: _take(stream, _size(stream)) for name in _SIDE}
    header = _take(stream, _size(stream))
    dim, pdfs = _shape(header)
    counts = [_size(stream) for _ in range(pdfs)]
    total = sum(counts)
    weights = [_take(stream, total * 4) for _ in _MODELS]
    if not min(counts):
        raise ValueError("Empty SAT mixture")
    if relative:
        pair = _unpack_relative(stream, total, dim, sa, sb)
    else:
        raw = _take(stream, total * dim * 4 * 2)
        pair = np.frombuffer(raw, np.uint8).reshape(2, -1).T.copy().view("<i2")
        pair = pair.reshape(2, 2, dim, total).transpose(0, 1, 3, 2).astype(np.float32)
        pair[1] += pair[0]
        pair /= scale
    if stream.read():
        raise ValueError("Invalid SAT payload")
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
