"""Compact paired GMMs. PRD1 preserves SAT2 codes and PRD2/PRD3 use E8.

Both modes predict quantized parameters from their own state and previous
coordinates. The rANS coder interleaves fixed-width state registers.
The decoder needs only this seed, NumPy and the existing SAT2 reader.
"""

import lzma
import struct
import zlib
from io import BytesIO

import numpy as np

from . import small_acoustic as sat
from . import small_sat_storage as storage

_LANES = 1024
_BITS = 12
_N = 1 << _BITS
_L = 1 << 16


def _table(hist, total=_N):
    # One slot for each nonzero symbol. Assign remaining slots by remainder.
    nz = (hist > 0).sum(axis=1, keepdims=True)
    base = hist * (total - nz) / hist.sum(axis=1, keepdims=True)
    freq = (hist > 0) + np.floor(base).astype("i4")
    rank = np.argsort(
        np.argsort(np.floor(base) - base, axis=1, kind="stable"), axis=1, kind="stable"
    )
    return (freq + (rank < (total - freq.sum(axis=1, keepdims=True)))).astype("<u2")


def encode(values):
    # Each signed residual becomes a byte with an escape for large values.
    d, n = values.shape
    zig = ((values << 1) ^ (values >> 31)).ravel()
    if zig.min() < 0 or zig.max() >= 65536:
        raise ValueError("Invalid residual")
    symbols = np.minimum(zig, 255).astype("u1")
    extra = zig[symbols == 255].astype("<u2").tobytes()
    f = _table(np.stack([np.bincount(row, minlength=256) for row in symbols.reshape(d, n)]))
    if not np.all(f.sum(axis=1) == _N):
        raise ValueError("Invalid entropy frequencies")
    header = zlib.compress(f.tobytes(), 9)
    freq = f.astype("u8")
    cdf = np.cumsum(freq, axis=1) - freq
    lanes = np.arange(_LANES)
    x = np.full(_LANES, _L, dtype="u8")
    out = []
    # Process batches back to front. Each lane can emit at most one word.
    for i in range((len(symbols) - 1) // _LANES * _LANES, -1, -_LANES):
        sym = symbols[i : i + _LANES]
        row = (i + lanes[: len(sym)]) // n
        s = x[: len(sym)]
        p = freq[row, sym]
        flush = s >= p * (_L * _L // _N)
        out.append(s[flush].astype("<u2").tobytes())
        s[flush] >>= 16
        s[:] = ((s // p) << _BITS) + (s % p) + cdf[row, sym]
    return (
        struct.pack("<II", len(header), len(extra))
        + header
        + extra
        + x.astype("<u4").tobytes()
        + b"".join(reversed(out))
    )


def decode(data, d, n):
    # Invert the ANS interval and consume 16 bits whenever a lane falls below L.
    buf = BytesIO(data)
    h, k = struct.unpack("<II", sat._take(buf, 8))
    freq = np.frombuffer(zlib.decompress(buf.read(h)), "<u2").reshape(d, 256).astype("u8")
    if not (freq.sum(axis=1) == _N).all():
        raise ValueError("Invalid CDF")
    extra = np.frombuffer(buf.read(k), "<u2")
    cdf = np.cumsum(freq, axis=1) - freq
    lookup = np.repeat(np.tile(np.arange(256, dtype="u1"), d), freq.ravel().astype("i4")).reshape(
        d, _N
    )
    x = np.frombuffer(sat._take(buf, 4 * _LANES), "<u4").astype("u8")
    lanes = np.arange(_LANES)
    out = np.empty(d * n, dtype="u1")
    for i in range(0, len(out), _LANES):
        sym = out[i : i + _LANES]
        row = (i + lanes[: len(sym)]) // n
        s = x[: len(sym)]
        idx = s & (_N - 1)
        sym[:] = lookup[row, idx]
        s[:] = freq[row, sym] * (s >> _BITS) + idx - cdf[row, sym]
        hit = s < _L
        s[hit] = (s[hit] << 16) + np.frombuffer(buf.read(2 * int(hit.sum())), "<u2")
    if not (x == _L).all() or buf.read(1) or np.count_nonzero(out == 255) != len(extra):
        raise ValueError("Invalid entropy payload")
    zig = out.astype("i4")
    zig[zig == 255] = extra
    return ((zig >> 1) ^ -(zig & 1)).reshape(d, n)


def nearest(x):
    """Nearest point in D8 or D8 + 1/2, folded back to 8 integers."""
    shape = x.shape
    if shape[-1] % 8:
        raise ValueError("Expected blocks of eight")
    x = x.reshape(-1, 8)

    def even(y):
        q = np.rint(y).astype("i4")
        residual = y - q
        bad = np.nonzero(q.sum(axis=1) & 1)[0]
        index = np.abs(residual[bad]).argmax(axis=1)
        q[bad, index] += np.where(residual[bad, index] < 0, -1, 1)
        cost = ((y - q) ** 2).sum(axis=1)
        return q, cost

    q, cost = even(x)
    alt, second = even(x - 0.5)
    use = second < cost
    q[use] = alt[use]
    # Sum parity carries the phase. No additional side information.
    q[use, 0] += 1
    if np.max(np.abs(q)) >= 16384:
        raise ValueError("Lattice point outside SAT2 range")
    return q.reshape(shape)


def doubled(q):
    """Expand to integer codes at half the nominal SAT2 step."""
    x = q.reshape(-1, 8)
    h = (x.sum(axis=1, dtype="i4") & 1).reshape(-1, 1)
    y = 2 * x + h
    y[:, 0] -= 2 * h[:, 0]
    return y.reshape(q.shape)


def params(head, center, step):
    lp = nearest((head[1] - center[1]) / (np.sqrt(2.0) * step))
    logp = center[1] + doubled(lp) * (np.sqrt(2.0) * (step / 2))
    mu = nearest((head[0] - center[0]) * np.exp(0.5 * logp) / step)
    return np.stack((mu, lp))


_MAGIC = b"PRD1"


def _regression(y):
    # Condition each coordinate on earlier symbols with a triangular predictor.
    x = y.astype("f8")
    cov = np.einsum("ik,jk->ij", x, x) / x.shape[1]
    factor = np.linalg.cholesky(cov + np.eye(len(cov)) * 0.01)
    w = np.eye(len(cov)) - factor.diagonal()[:, None] * np.linalg.inv(factor)
    return np.rint(1024 * w).clip(-32767, 32767).astype("<i2")


def _filter(mat, coef, inverse):
    # Keep integer arithmetic deterministic across Kaldi hosts.
    y = mat.copy()
    for j in range(1, len(coef)):
        src = y if inverse else mat
        c = coef[j, :j].astype("i8")
        pred = (np.einsum("i,ij->j", c, src[:j]) + 512) >> 10
        if inverse:
            y[j] += pred
        else:
            y[j] -= pred
    return y


def predictor(q, counts):
    # First remove predictable within-PDF variation, then cross-coordinate correlations.
    means = np.rint(q.mean(axis=1)).astype("<i2")
    centered = q - means.astype("i4")[:, None]
    centered = storage._residual(centered, counts, np.zeros(len(q), "i4"), False)
    coef = _regression(centered)
    return means, coef, _filter(centered, coef, False)


def unfilter(means, coef, values, counts):
    residual = _filter(values, coef, True)
    restored = storage._residual(residual, counts, np.zeros(len(means), "i4"), True)
    return restored + means.astype("i4")[:, None]


def _power(x):
    # Unsigned fixed-point approximation of 256 * 2 ** (x/256).
    x = (x + 2048).clip(0, 19 * 256)
    return ((256 + (x & 255)) << (x >> 8)) >> 8


def _lg(x):
    m, e = np.frexp(x)
    return np.rint(256 * (2 * m + e - 2)).astype("i4")


def _widths(values):
    amp = np.abs(values).mean(axis=1).clip(min=0.015625)
    return np.rint(256 * np.log2(amp)).clip(-1600, 4095).astype("<i2")


def _rows(values, counts, weights, profile):
    m, n = values.shape
    dim = m // 4
    c = np.repeat(counts, counts)
    p = np.arange(n) - np.repeat(np.cumsum(counts) - counts, counts)
    first = (p == 0).astype("i4")
    early = 128 // (p + 1)
    late = 256 * p // c
    size = _lg(c / 16) - 82
    mass = _lg(weights[1].astype("f8") * c)
    # Estimate the current row's width from its prior scale, PDF history
    # and the normalized absolute error of already decoded coordinates.
    # Fractional log widths use 8 bits. Each group uses 48 entropy tables.
    h = []
    for k in range(4):
        start = k * dim
        if k == 0:
            prior = -32 * first + early - late // 16 - size // 4 - 32
            shrink = 22
        elif k == 1:
            prior = -32 * first + early // 3 - late // 5 - size // 3 - mass // 8 + 24
            shrink = 30
        elif k == 2:
            prior = -32 * first + size // 4 + (h[0] + h[1]) // 3
            shrink = 18
        else:
            prior = -20 * first - size // 5 + h[0] // 8 + h[1] // 3 + h[2] // 4
            shrink = 80
        score = 0
        for j in range(dim):
            width = int(profile[start + j]) + prior
            estimate = width + score // (shrink + j)
            ctx = (k * 48 + (((estimate + 512) * 6 + 128) >> 8).clip(0, 47)).astype("u1")
            row = values[start + j]
            yield ctx, row
            # The decoder fills the row before resuming this generator.
            ratio = (_power(-width).clip(max=768) * abs(row)).clip(max=768)
            score = score + ((ratio - 256) * 4 // 3)
        h.append(prior + score // (dim + 8))


def _adaptive_encode(values, counts, w):
    bits = 15
    width = _widths(values)
    zig = (values << 1) ^ (values >> 31)
    if zig.min() < 0 or zig.max() >= 65536:
        raise ValueError("Invalid residual")
    # Large errors are mostly just beyond the escape threshold.
    extra = (zig[zig >= 255] - 255).astype("<u2")
    tails = zlib.compress(extra.view("u1").reshape(-1, 2).T.tobytes(), 6)
    symbols = zig.clip(max=255).astype("u1")
    rows = np.stack([ctx for ctx, _ in _rows(values, counts, w, width)])
    hist = np.bincount(((rows.astype("i4") << 8) + symbols).ravel(), minlength=192 * 256).reshape(
        192, 256
    )
    hist[hist.sum(1) == 0, 0] = 1
    freq = _table(hist, 1 << bits)
    head = zlib.compress(freq.tobytes(), 9)
    freq = freq.astype("u4")
    cdf = np.cumsum(freq, axis=1, dtype="u4") - freq
    x = np.full(_LANES, _L, "u4")
    out = []
    for row, sym in zip(rows[::-1], symbols[::-1], strict=True):
        for j in reversed(range(0, len(row), _LANES)):
            ctx = row[j : j + _LANES]
            y = sym[j : j + _LANES]
            state = x[: len(y)]
            p = freq[ctx, y]
            flush = (state >> (32 - bits)) >= p
            out.append(state[flush].astype("<u2").tobytes())
            state[flush] >>= 16
            state[:] = ((state // p) << bits) + (state % p) + cdf[ctx, y]
    return (
        width.tobytes()
        + struct.pack("<II", len(head), len(tails))
        + head
        + tails
        + x.astype("<u4").tobytes()
        + b"".join(reversed(out))
    )


def _adaptive_decode(data, d, counts, w):
    bits = 15
    src = BytesIO(data)
    width = np.frombuffer(sat._take(src, d * 2), "<i2")
    size, extra = struct.unpack("<II", sat._take(src, 8))
    freq = (
        np.frombuffer(zlib.decompress(sat._take(src, size)), "<u2").astype("u4").reshape(192, 256)
    )
    full = 1 << bits
    if not np.all(freq.sum(1) == full):
        raise ValueError("Corrupt probability table")
    cdf = np.cumsum(freq, axis=1, dtype="u4") - freq
    table = np.repeat(np.tile(np.arange(256, dtype="u1"), 192), freq.ravel().astype("i4")).reshape(
        192, full
    )
    tails = (
        np.frombuffer(zlib.decompress(sat._take(src, extra)), "u1")
        .reshape(2, -1)
        .T.copy()
        .view("<u2")
        .ravel()
        .astype("i4")
    )
    if np.any(tails > 65280):
        raise ValueError("Bad wide residuals")
    x = np.frombuffer(sat._take(src, 4 * _LANES), "<u4").copy()
    out = np.empty((d, int(counts.sum())), "i4")
    n = 0
    for row, z in _rows(out, counts, w, width):
        for j in range(0, len(row), _LANES):
            ctx = row[j : j + _LANES]
            s = x[: len(ctx)]
            slot = s & (full - 1)
            sym = table[ctx, slot]
            z[j : j + _LANES] = sym
            s[:] = (s >> bits) * freq[ctx, sym] + slot - cdf[ctx, sym]
            flush = s < _L
            s[flush] = (s[flush] << 16) + np.frombuffer(sat._take(src, 2 * int(flush.sum())), "<u2")
        ext = z == 255
        end = n + int(ext.sum())
        if end > len(tails):
            raise ValueError("Truncated residuals")
        z[ext] = 255 + tails[n:end]
        n = end
        z[:] = (z >> 1) ^ -(z & 1)
    if n != len(tails) or src.read(1) or np.any(x != _L):
        raise ValueError("Invalid residual data")
    return out


def _weight_options(weights, counts):
    # Keep non-grid values exactly, including each PDF's rounding correction.
    # When both rows are fully quantized, their sum determines the first entry.
    grid = np.rint(weights * 32768).astype("<u2")
    off = weights != grid.astype("f4") / 32768
    grid[off] = 0
    starts = np.cumsum(counts) - counts
    exact = np.add.reduceat(grid.astype("i8"), starts, axis=1) == 32768
    valid = (exact & ~np.logical_or.reduceat(off, starts, axis=1)).all(axis=0)
    keep = np.ones(grid.shape[1], bool)
    keep[starts] = ~valid
    tail = weights[off].astype("<f4").tobytes()
    values = grid[:, keep]
    for paired in (False, True):
        if paired:
            # SI and SAT usually track each other for unmodified ML weights.
            diff = (values[1] - values[0]).view("<i2")
            values[1] = ((diff << 1) ^ (diff >> 15)).astype("<u2")
        codes = values.ravel().view("u1").reshape(-1, 2).T.tobytes()
        yield bytes([paired]) + np.packbits(valid).tobytes() + codes + tail


def _weights(side, counts):
    n = int(counts.sum())
    starts = np.cumsum(counts) - counts
    flag = sat._take(side, 1)[0]
    if flag > 1:
        raise ValueError("Bad grid mode")
    raw = sat._take(side, (len(counts) + 7) // 8)
    valid = np.unpackbits(np.frombuffer(raw, "u1"), count=len(counts)).astype(bool)
    keep = np.ones(n, bool)
    keep[starts] = ~valid
    raw = sat._take(side, 4 * int(keep.sum()))
    small = np.frombuffer(raw, "u1").reshape(2, -1).T.copy().view("<u2").reshape(2, -1)
    if flag:
        d = small[1]
        small[1] = small[0] + ((d >> 1) ^ -(d & 1))
    q = np.zeros((2, n), "<u2")
    q[:, keep] = small
    missing = 32768 - np.add.reduceat(q.astype("i8"), starts, axis=1)[:, valid]
    if np.any(missing <= 0) or np.any(q > 32768):
        raise ValueError("Bad probability grid")
    q[:, starts[valid]] = missing
    w = q.astype("<f4") / 32768
    off = q == 0
    w[off] = np.frombuffer(sat._take(side, 4 * int(off.sum())), "<f4")
    if not np.all(np.isfinite(w) & (w > 0) & (w <= 1)):
        raise ValueError("Invalid prediction weights")
    return w


def _make_model(tag, a, b, k, aux, encoded):
    data = struct.pack("<HHHI", a, b, k, len(aux)) + aux + encoded
    return tag + struct.pack("<I", zlib.crc32(data)) + data


def _tighten(legacy, a, b, prefix, tail, weights, counts, values):
    aux = min((lzma.compress(prefix + v + tail) for v in _weight_options(weights, counts)), key=len)
    data = _adaptive_encode(values, counts, weights)
    return min(legacy, _make_model(b"PRD3", a, b, len(values), aux, data), key=len)


def encode_q(full, q, a, b, ww, *, lattice=False):
    base, header, counts = full[:3]
    n = np.frombuffer(counts, "u1,<i4")["f1"].astype("i4")
    bias, coeff, pred = predictor(q, n)
    k = len(q)
    side = BytesIO()
    for part in [(base / m).read_bytes() for m in sat._SIDE] + [header]:
        side.write(sat._int(len(part)) + part)
    side.write(counts)
    split = side.tell()
    side.write(np.asarray(ww, dtype="<f4").ravel().view("u1").reshape(-1, 4).T.tobytes())
    side.write(bias.tobytes())
    side.write(coeff[np.tril_indices(len(coeff), -1)].tobytes())
    aux = lzma.compress(side.getvalue())
    old = _make_model(b"PRD2" if lattice else _MAGIC, a, b, k, aux, encode(pred))
    if not lattice:
        return old
    payload = side.getvalue()
    weights = np.asarray(ww, dtype="<f4").reshape(2, -1)
    return _tighten(old, a, b, payload[:split], payload[split + weights.nbytes :], weights, n, pred)


def expand(data):
    """Return the precise uncompressed SAT2 seed for the existing reader."""
    stream = BytesIO(data)
    adaptive = data.startswith(b"PRD3")
    lattice = adaptive or data.startswith(b"PRD2")
    sat._expect(stream, data[:4] if lattice else _MAGIC)
    if int.from_bytes(stream.read(4), "little") != zlib.crc32(data[8:]):
        raise ValueError("Corrupt predictive seed")
    a, b, k, size = struct.unpack("<HHHI", sat._take(stream, 10))
    side = BytesIO(lzma.decompress(sat._take(stream, size)))
    for _ in range(len(sat._SIDE) + 1):
        part = sat._take(side, sat._size(side))
    dim, pdfs = sat._shape(part)
    d = 4 * dim
    counts = np.array([sat._size(side) for _ in range(pdfs)])
    n = int(counts.sum())
    if not 0 < d <= 1024 or n > 100_000_000 // d or k != d or min(counts) < 1:
        raise ValueError("Invalid model dimensions")
    if lattice:
        if a % 2 or b % 2 or dim % 8:
            raise ValueError("Bad lattice geometry")
        a, b = a // 2, b // 2
    main = b"SAT2" + struct.pack("<HHB", a, b, 0) + side.getvalue()[: side.tell()]
    if adaptive:
        weights = _weights(side, counts)
        ww = weights.astype("<f4", copy=False).tobytes()
    else:
        ww = np.frombuffer(sat._take(side, 8 * n), "u1").reshape(4, -1).T.tobytes()
    bias = np.frombuffer(sat._take(side, 2 * d), "<i2")
    coeff = np.zeros((d, d), dtype="i2")
    coeff[np.tril_indices(d, -1)] = np.frombuffer(sat._take(side, d * (d - 1)), "<i2")
    if side.read(1):
        raise ValueError("Invalid side payload")
    residuals = (
        _adaptive_decode(stream.read(), d, counts, weights)
        if adaptive
        else decode(stream.read(), d, n)
    )
    mat = unfilter(bias, coeff, residuals, counts)
    if lattice:
        mat = doubled(mat.reshape(4, dim, n).transpose(0, 2, 1)).transpose(0, 2, 1).reshape(d, n)
    if mat.max() > 32767 or mat.min() < -32767:
        raise ValueError("Overflow")
    buf = BytesIO()
    buf.write(main + ww)
    sat._write_codes(buf, mat.ravel())
    return buf.getvalue()


def pack(model, a=64, b=112, *, lattice=True):
    """Step sizes are thousandths of a standard deviation. Use even steps for E8."""
    if not all(type(x) is int and 1 <= x <= 500 for x in (a, b)) or (lattice and (a % 2 or b % 2)):
        raise ValueError("Expected steps in [1, 500] and even steps for E8")
    full = sat._load(model)
    _, _, count, wa, wb, x, y = full
    weights = [np.frombuffer(sat._grid_weights(count, w, 15), "<f4") for w in (wa, wb)]
    quant = params if lattice else sat._relative
    first = quant(x.astype("f8"), (0, 0), a / 1000)
    center = (
        sat._restore(doubled(first), (0, 0), a / 2000)
        if lattice
        else sat._restore(first, (0, 0), a / 1000)
    )
    second = quant(y.astype("f8"), center, b / 1000)
    n, d = first.shape[1:]
    q = np.concatenate((first, second)).transpose(0, 2, 1).reshape(4 * d, n).astype("i4")
    return encode_q(full, q, a, b, weights, lattice=lattice)
