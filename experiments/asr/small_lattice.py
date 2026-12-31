"""GMC4 through GMC7. Decorrelated SAT lattice coding and sparse SI residuals."""

import lzma
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np

from . import small_acoustic as c
from . import small_centroids as base

MAGIC = b"GMC4"
COMPACT = b"GMC5"
ADAPTIVE = b"GMC6"
PAIRED = b"GMC7"


def _contexts(logweights, counts, dim):
    # Sorted principal axes concentrate most log-precision variance in axis 0.
    # Give that axis its own entropy table. Group mixtures by expected occupancy.
    feature = np.arange(dim)
    bands = np.r_[
        np.searchsorted([5, 15, 30], feature, side="right"),
        4 + np.searchsorted([1, 5, 16], feature, side="right"),
    ].astype("u1")
    sat, si = logweights.astype("i4") * 2
    sizes = np.repeat(counts, counts)
    cells = []
    for side, rank in enumerate((sat + 4 * si - 17 * sizes, 4 * si - 13 * sizes)):
        order = np.argsort(rank, kind="stable")
        bucket = np.empty(len(rank), "u1")
        bucket[order] = 8 * np.arange(len(order)) // len(order) + side * 128
        bucket[np.cumsum(counts) - counts] += 8
        cells.append(bands[:, None] * 16 + bucket)
    return np.concatenate(cells).ravel()


def _basis(x):
    if not np.all(np.isfinite(x)):
        raise ValueError("Invalid Gaussian parameters")
    if len(x) == 1:
        return np.eye(x.shape[1], dtype="<i2") * 4096, np.ones(x.shape[1], "<f4")
    vals, axes = np.linalg.eigh(np.atleast_2d(np.cov(x, rowvar=False)))
    # Fix the sign ambiguity and transmit the rounded basis for exact replay.
    axes = axes[:, ::-1]
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(len(vals))])
    return np.rint(axes * 4096).astype("<i2"), vals[::-1].clip(min=1e-6).astype("<f4")


def _frame(first, counts):
    offsets = np.cumsum(counts) - counts
    centers = np.add.reduceat(first, offsets, axis=1) / counts[None, :, None]
    res = first - np.repeat(centers, counts, axis=1)
    res[0] *= np.exp(0.5 * first[1])
    res[1] /= np.sqrt(2)
    pairs = [_basis(row) for row in res]
    return tuple(np.stack(items) for items in zip(*pairs, strict=True))


def _even(x):
    q = np.rint(x)
    # Make the integer sum even by moving the coordinate closest to a tie.
    rows = np.flatnonzero(q.sum(1).astype("i8") & 1)
    residual = x[rows] - q[rows]
    columns = np.abs(residual).argmax(1)
    q[rows, columns] += np.where(residual[np.arange(len(rows)), columns] >= 0, 1, -1)
    return q, ((x - q) ** 2).sum(1)


def _lattice(x, *, decode=False):
    """Encode E8 groups. The parity bit of coordinate eight carries the half shift."""
    if x.shape[-1] % 8:
        return x if decode else np.rint(x)
    if decode:
        q = x.reshape(-1, 8).astype("i4")
        shift = q[:, 7] & 1
        q[:, 7] = (q[:, 7] & ~1) + (q[:, :7].sum(1) & 1)
        return (q + 0.5 * shift[:, None]).reshape(x.shape)
    a = x.reshape(-1, 8)
    whole, cost = _even(a)
    half, other = _even(a - 0.5)
    use = other < cost
    whole[use] = half[use]
    whole[:, 7] = 2 * np.floor(whole[:, 7] / 2) + use
    return whole.reshape(x.shape)


def _transform(x, rotation):
    return np.einsum("ij,jk->ik", x, rotation)


def _exposure(w, counts, levels):
    if levels is None:
        return w
    return w * np.repeat(np.exp(levels.astype("f8") / 16), counts)


def _primary(x, counts, w, step, frame, *, decode=False, levels=None):
    # In the training paths, alignment weights predict occupancy more directly
    # than the discriminatively adjusted final-model weights.
    mass = np.repeat(counts.astype("f8") ** 4, counts) * w[0] ** 0.2 * w[1] ** 0.8
    mass = _exposure(mass, counts, levels)
    factor = (mass / np.exp(np.log(mass).mean())).clip(0.1, 30.0) ** (-0.4)
    steps = (step / 1000 * factor / np.exp(np.log(factor).mean()))[:, None]
    basis, var = frame
    rotation = basis.astype("f8") / 4096
    offsets = np.cumsum(counts) - counts
    sums = np.zeros((2, len(counts), x.shape[2]))
    reconstructed = np.empty(x.shape, "f8")
    codes = x if decode else np.empty(x.shape, "<i2")
    # Squared training gradients are larger along the leading log-precision
    # directions. Allocate a little more resolution there than in the means.
    rank = np.arange(x.shape[2])
    sensitivity = (np.sqrt(0.91), np.sqrt(1.03 + 0.66 * np.exp(-rank / 4.5))[None, :])
    for i in range(counts.max()):
        active = np.flatnonzero(counts > i)
        idx = offsets[active] + i
        center = sums[:, active] / (i + 0.5)
        # E8 has normalized second moment 0.07168. A partial Wiener correction
        # damps noise along low-variance axes without over-smoothing the fit.
        noise = 0.07168 * 0.6 * steps[idx] ** 2 * (i / (1 + i))
        for k in (1, 0):
            gain = sensitivity[k]
            scale = steps[idx] * (np.sqrt(2.0) if k else np.exp(-0.5 * reconstructed[1, idx]))
            if not decode:
                q = _lattice(_transform((x[k, idx] - center[k]) / scale, rotation[k]) * gain)
                if not np.all(np.abs(q) < 32768):
                    raise ValueError("Out-of-range principal code")
                codes[k, idx] = q
            block = _lattice(codes[k, idx], decode=True)
            result = _transform(
                block * (var[k] / (var[k] + noise / (gain * gain))) / gain, rotation[k].T
            )
            reconstructed[k, idx] = center[k] + result * scale
        if not np.all(np.abs(reconstructed[1, idx]) <= 80):
            raise ValueError("Invalid principal precision")
        sums[:, active] += reconstructed[:, idx]
    return reconstructed, codes


def _correction(x, pred, weights, counts, step, *, axes=None):
    mass = counts.astype("f8") ** 5
    importance = np.repeat(mass / mass.mean(), counts) * weights * counts.mean()
    steps = ((step / 1000) * importance.clip(min=0.001) ** (-0.4)).clip(0.06, 5.0)[:, None]
    decode = axes is not None
    result = np.empty(pred.shape, "f8")
    codes = x if decode else np.empty(pred.shape, "<i2")
    if not decode:
        axes = np.empty((2, x.shape[2], x.shape[2]), "<i2")
    for k in (1, 0):
        scale = np.sqrt(2.0) if k else np.exp(-0.5 * result[1])
        if not decode:
            res = (x[k] - pred[k]) / scale
            axes[k] = _basis(res)[0]
            diff = _transform(res, axes[k].astype("f8") / 4096) / steps
            q = np.sign(diff) * np.ceil((np.abs(diff) - 0.5).clip(min=0) * 3)
            if not np.all(np.abs(q) < 32768):
                raise ValueError("Out-of-range alignment correction")
            codes[k] = q
        value = np.sign(codes[k]) * ((np.abs(codes[k]) + 1.0) / 3) * steps
        result[k] = pred[k] + _transform(value, axes[k].T.astype("f8") / 4096) * scale
        if k and not np.all(np.abs(result[k]) <= 80):
            raise ValueError("Invalid alignment precision")
    return result if decode else (codes, axes)


def pack(
    sat,
    step=185,
    correction=420,
    *,
    full_shrink=False,
    gaussians=None,
    share=0.0,
    occupancy=None,
    boundaries=None,
):
    """Encode a topology-compatible GMM pair from a local exp/sat directory."""
    model = c._load(sat)
    if gaussians is not None:
        from . import small_merge

        model = small_merge.merge(model, gaussians)
    sat, header, raw, first_w, second_w, first, second = model
    counts = np.frombuffer(raw, "u1,<i4")["f1"].astype("i4")
    base._validate(step, correction, counts)
    w = np.frombuffer(first_w + second_w, "<f4").reshape(2, -1)
    if not np.all(w > 0) or not np.allclose(
        np.add.reduceat(w.astype("f8"), np.cumsum(counts) - counts, axis=1), 1
    ):
        raise ValueError("Invalid Gaussian weights")
    logweights = np.rint(-8 * np.log(w)).clip(0, 255).astype("u1")
    weights = base._normalize(logweights.astype("u2") * 2, counts)
    frame = _frame(first.astype("f8"), counts)
    if full_shrink:
        # The decoder applies a 0.6 noise multiplier. Scaling the transmitted
        # prior variance by the same factor restores the full Wiener estimate
        # without changing the GMC4 stream format or its original reader.
        frame = frame[0], (0.6 * frame[1]).astype("<f4", copy=False)
    levels = None
    if share or occupancy is not None or boundaries is not None:
        from . import small_pair

        levels = small_pair.allocation(counts, occupancy, boundaries)
        if levels is not None and first.shape[2] % 8:
            raise ValueError("Expected complete E8 blocks")
        first = small_pair.share(first, second, weights, counts, share)
    restored, qa = _primary(first, counts, weights, step, frame, levels=levels)
    _, coef = base._predict(restored, weights, counts, target=second)
    # Store ten fractional bits and predict from the transmitted coefficients.
    coef = np.rint(coef.astype("f8") / 4).astype("<i2")
    pred, _ = base._predict(restored, weights, counts, coef=coef.astype("i4") * 4)
    si = _exposure(weights[1], counts, levels)
    qb, axes = _correction(second, pred, si, counts, correction)
    meta = BytesIO()
    meta.write(struct.pack("<HH", step, correction))
    for part in [(sat / f).read_bytes() for f in c._SIDE] + [header]:
        meta.write(c._int(len(part)) + part)
    meta.write(counts.astype("<u2").tobytes())
    meta.write(logweights.tobytes())
    codes = np.concatenate((qa, qb)).transpose(0, 2, 1).copy()
    if levels is not None:
        meta.write(levels.tobytes())
        return _encode(PAIRED, meta.getvalue(), counts, logweights, coef, (*frame, axes), codes)
    return _pack(meta.getvalue(), counts, logweights, coef, (*frame, axes), codes)


def _pack(prefix, counts, logweights, coef, arrays, codes):
    args = prefix, counts, logweights, coef, arrays, codes
    legacy = _encode(MAGIC, *args)
    if codes.shape[1] % 8:
        return legacy
    return min(legacy, _encode(COMPACT, *args), _encode(ADAPTIVE, *args), key=len)


def _encode(tag, prefix, counts, logweights, coef, arrays, codes):

    meta = BytesIO()
    meta.write(prefix)
    if tag == MAGIC:
        meta.write(coef.tobytes())
    else:
        # Zigzag, then separate high bytes to group small regression terms.
        raw = ((coef << 1) ^ (coef >> 15)).astype("<u2").ravel().view("u1")
        meta.write(raw.reshape(-1, 2).T.tobytes())
    for part in arrays:
        meta.write(part.tobytes())
    if tag == MAGIC:
        context = _contexts(logweights, counts, codes.shape[1])
        encoded = base._encode(meta, codes.ravel(), context)
    else:
        encoded = _compact(meta, counts, logweights, codes, adaptive=tag in (ADAPTIVE, PAIRED))
    info = lzma.compress(meta.getvalue(), preset=4)
    body = c._int(len(info)) + info + encoded
    return tag + struct.pack("<I", zlib.crc32(body)) + body


def _profile(codes):
    # Empirical axis scale or occupancy. These small signed codes are
    # transmitted so decoder arithmetic is entirely integer-valued.
    d, n = codes.shape[1:]
    primary = codes[:2].reshape(2, d // 8, 8, n)
    shift = primary[:, :, 7:8] & 1
    values = primary.astype("i4")
    values[:, :, 7] = (values[:, :, 7] & ~1) + (values[:, :, :7].sum(2) & 1)
    scale = np.minimum(30, np.abs(values + shift * 0.5)).mean(-1).reshape(2, d)
    p = np.mean(codes[2:] != 0, axis=-1)
    logit = np.log((p + 1e-4) / (1 - p + 1e-4))
    return (
        np.rint(16 * np.vstack((np.log(scale.clip(min=0.005)), logit))).clip(-128, 127).astype("i1")
    )


def _prior(counts, logweights):
    size = np.repeat(counts, counts)
    pos = np.arange(len(size), dtype="i4") - np.repeat(np.cumsum(counts) - counts, counts)
    # Approximate 128 * log2(size / 20) by linearly interpolating powers of two.
    bits = np.array([int(x).bit_length() - 1 for x in counts], dtype="i4")
    lg = np.repeat(128 * bits + ((128 * counts) >> bits) - 672, counts)
    # The previous components predict the PDF center more accurately as
    # their count grows. Approximate the log width correction in 1/1024
    # units, separately for SAT means, precisions and their SI residuals.
    a, b = logweights.astype("i4") - 24
    return (
        7 * lg - 6 * a - 48 * b + 552 // (1 + pos) - 82,
        6 * lg - 12 * a - 22 * b - 307 * pos // size + 143,
        28 * lg + 18 * a - 140 * b - 307,
        28 * lg + 6 * a - 134 * b - 307,
    )


def _cells(counts, logweights, width, shift):
    d = width.shape[1]
    cells = np.empty((4, d, shift.shape[-1]), "u1")
    for k, prior in enumerate(_prior(counts, logweights)):
        level = width[k, :, None].astype("i4") * 64 + prior
        if k < 2:
            h = np.repeat(shift[k], 8, axis=0)
            group = ((11 * level + 21504) >> 11).clip(0, 23)
            cells[k] = 48 * k + 24 * h + group
            low = ((level[7::8] + 1920) >> 8).clip(0, 15)
            cells[k, 7::8] = 96 + 16 * shift[k] + low
        else:
            group = ((5 * level + 38400) >> 10).clip(0, 63)
            cells[k] = 128 + (k - 2) * 64 + group
    return cells.ravel()


def _mirror(codes, shift, inverse):
    # The eighth coordinate is restored with parity from the first seven.
    # If both bits are set, reflect around -1/2 to center its distribution.
    blocks = codes[:2].reshape(2, -1, 8, codes.shape[-1])
    tail = blocks[:, :, 7]
    mask = -(blocks[:, :, :7].sum(2) & shift)
    tail[:] = ((tail ^ mask) * 2 + shift) if inverse else ((tail >> 1) ^ mask)


def _compact(meta, counts, logweights, codes, *, adaptive=False):
    profile = _profile(codes)
    meta.write(profile.tobytes())
    shift = (codes[:2, 7::8] & 1).astype("u1")
    q = codes.copy()
    _mirror(q, shift, False)
    if adaptive:
        body = _adaptive(meta, counts, logweights, profile, shift, q)
    else:
        body = base._encode(meta, q.ravel(), _cells(counts, logweights, profile, shift))
    return np.packbits(shift).tobytes() + body


def _amp(level):
    # Linearly interpolate adjacent powers of two for 256 * exp(level / 1024).
    u = (8192 + ((1477 * level) >> 10)).clip(0, 19 * 1024)
    return ((1024 + (u & 1023)) << (u >> 10)) >> 10


def _rows(counts, logweights, profile, shift, codes):
    """A row of contexts uses only previous coordinates of the same component."""
    n = codes.shape[2]
    # Reserve context 255 for deterministic zero padding. Each decoded row
    # must be complete before its values can guide the following row.
    size = n + (-n) % base._LANES
    for k, prior in enumerate(_prior(counts, logweights)):
        score = np.zeros(n, "i4")
        mass = np.zeros(n, "i4")
        seen = 0
        for j, row in enumerate(codes[k]):
            level = prior + int(profile[k, j]) * 64
            cell = np.full(size, 255, "u1")
            if k < 2:
                bit = shift[k, j // 8].astype("i4")
                x = level + (3 * score) // (seen + 10)
                if j % 8 == 7:
                    odd = codes[k, j - 7 : j].sum(0) & 1
                    group = 96 + 16 * bit + 8 * odd + ((x + 1792) >> 9).clip(0, 7)
                else:
                    group = 48 * k + 24 * bit + ((11 * x + 21504) >> 11).clip(0, 23)
            else:
                x = level + (2048 * (score - mass)) // (1280 + score + mass)
                group = (128 + (k - 2) * 64 + ((5 * x + 38400) >> 10).clip(0, 63)).clip(max=254)
            cell[:n] = group
            yield cell, row
            # During decoding the caller has now filled this row. The first
            # seven coordinates suggest a scale by their absolute magnitude.
            # For sparse corrections use the excess count of nonzero terms.
            if k < 2 and j % 8 != 7:
                amp = (_amp(-level) // 2).clip(max=16384)
                score += (amp * np.abs(2 * row.astype("i4") + bit)).clip(max=768) - 256
                seen += 1
            if k >= 2:
                score += 256 * (row != 0)
                mass += 65536 // (256 + _amp(-level))


def _adaptive(meta, counts, logweights, profile, shift, codes):
    ctx = np.stack([row for row, _ in _rows(counts, logweights, profile, shift, codes)])
    n = codes.shape[2]
    tokens = np.zeros(ctx.shape, "i2")
    tokens[:, :n] = codes.reshape(-1, n)
    return base._encode(meta, tokens.ravel(), ctx.ravel())


def _expand(meta, stream, counts, logweights, dim, *, adaptive=False):
    if dim % 8:
        raise ValueError("Expected complete E8 blocks")
    n = int(counts.sum())
    width = np.frombuffer(c._take(meta, 4 * dim), "i1").reshape(4, dim)
    size = n * dim // 4
    bits = np.frombuffer(c._take(stream, (size + 7) // 8), "u1")
    if size % 8 and bits[-1] & ((1 << (8 - size % 8)) - 1):
        raise ValueError("Invalid shift padding")
    shift = np.unpackbits(bits, count=size).reshape(2, dim // 8, n)
    if adaptive:
        q = np.empty((4, dim, n), "i4")
        base._decode_parts(meta, stream, _rows(counts, logweights, width, shift, q))
    else:
        cells = _cells(counts, logweights, width, shift)
        q = base._decode(meta, stream, cells).reshape(4, dim, n)
    _mirror(q, shift, True)
    if np.any(np.abs(q) >= 32768):
        raise ValueError("Invalid compact lattice codes")
    return q


def unpack(data, sat):
    """Restore both DiagGMMs, original transition model, tree and transforms."""
    if not data.startswith((MAGIC, COMPACT, ADAPTIVE, PAIRED)) or data[4:8] != struct.pack(
        "<I", zlib.crc32(data[8:])
    ):
        raise ValueError("Invalid centroid header or checksum")
    stream = BytesIO(data[8:])
    try:
        meta = BytesIO(lzma.decompress(c._take(stream, c._size(stream))))
    except lzma.LZMAError as exc:
        raise ValueError("Corrupt centroid metadata") from exc
    step, correction = struct.unpack("<HH", c._take(meta, 4))
    files = {name: c._take(meta, c._size(meta)) for name in c._SIDE}
    header = c._take(meta, c._size(meta))
    dim, pdfs = c._shape(header)
    counts = np.frombuffer(c._take(meta, pdfs * 2), "<u2").astype("i4")
    base._validate(step, correction, counts)
    n = int(counts.sum())
    logweights = np.frombuffer(c._take(meta, 2 * n), "u1").reshape(2, n)
    weights = base._normalize(logweights.astype("u2") * 2, counts)
    shape = (7 * dim + 1, 2 * dim)
    packed = data.startswith((COMPACT, ADAPTIVE, PAIRED))
    levels = None
    if data.startswith(PAIRED):
        levels = np.frombuffer(c._take(meta, pdfs), "i1")
        if np.any((levels < -40) | (levels > 40)):
            raise ValueError("Invalid PDF exposure")
    raw = c._take(meta, 2 * shape[0] * shape[1])
    if packed:
        u = np.frombuffer(raw, "u1").reshape(2, -1).T.copy().view("<u2").reshape(shape)
        coef = ((u >> 1) ^ -(u & 1)).view("<i2")
    else:
        coef = np.frombuffer(raw, "<i2").reshape(shape)
    main = np.frombuffer(c._take(meta, 4 * dim * dim), "<i2").reshape(2, dim, dim)
    var = np.frombuffer(c._take(meta, 8 * dim), "<f4").reshape(2, dim)
    axes = np.frombuffer(c._take(meta, 4 * dim * dim), "<i2").reshape(2, dim, dim)
    if packed:
        q = _expand(
            meta, stream, counts, logweights, dim, adaptive=data.startswith((ADAPTIVE, PAIRED))
        )
    else:
        q = base._decode(meta, stream, _contexts(logweights, counts, dim))
    qa, qb = q.reshape(2, 2, dim, n).transpose(0, 1, 3, 2)
    if not np.all(np.isfinite(var) & (var > 0)):
        raise ValueError("Invalid centroid variance")
    first, _ = _primary(qa, counts, weights, step, (main, var), decode=True, levels=levels)
    pred, _ = base._predict(first, weights, counts, coef=coef.astype("i4") * 4)
    si = _exposure(weights[1], counts, levels)
    second = _correction(qb, pred, si, counts, correction, axes=axes)
    for name, w, params in zip(c._MODELS, weights, (first, second), strict=True):
        files[name] = base._model(header, counts, w, params)
    sat = Path(sat)
    sat.mkdir(parents=True, exist_ok=True)
    if any((sat / name).exists() or (sat / name).is_symlink() for name in files):
        raise FileExistsError(sat)
    for name, body in files.items():
        with (sat / name).open("xb") as f:
            f.write(body)
