"""GMC4. Decorrelated SAT lattice coding and sparse SI residuals."""

import lzma
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np

from . import small_acoustic as c
from . import small_centroids as base

MAGIC = b"GMC4"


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


def _primary(x, counts, w, step, frame, *, decode=False):
    # In the training paths, alignment weights predict occupancy more directly
    # than the discriminatively adjusted final-model weights.
    mass = np.repeat(counts.astype("f8") ** 4, counts) * w[0] ** 0.2 * w[1] ** 0.8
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


def pack(sat, step=185, correction=420, *, full_shrink=False, gaussians=None):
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
    restored, qa = _primary(first, counts, weights, step, frame)
    _, coef = base._predict(restored, weights, counts, target=second)
    # Store ten fractional bits and predict from the transmitted coefficients.
    coef = np.rint(coef.astype("f8") / 4).astype("<i2")
    pred, _ = base._predict(restored, weights, counts, coef=coef.astype("i4") * 4)
    qb, axes = _correction(second, pred, weights[1], counts, correction)
    meta = BytesIO()
    meta.write(struct.pack("<HH", step, correction))
    for part in [(sat / f).read_bytes() for f in c._SIDE] + [header]:
        meta.write(c._int(len(part)) + part)
    for part in (counts.astype("<u2"), logweights, coef, *frame, axes):
        meta.write(part.tobytes())
    context = _contexts(logweights, counts, first.shape[2])
    q = np.concatenate((qa, qb)).transpose(0, 2, 1).ravel()
    encoded = base._encode(meta, q, context)
    info = lzma.compress(meta.getvalue(), preset=4)
    body = c._int(len(info)) + info + encoded
    return MAGIC + struct.pack("<I", zlib.crc32(body)) + body


def unpack(data, sat):
    """Restore both DiagGMMs, original transition model, tree and transforms."""
    if not data.startswith(MAGIC) or data[4:8] != struct.pack("<I", zlib.crc32(data[8:])):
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
    coef = np.frombuffer(c._take(meta, 2 * shape[0] * shape[1]), "<i2").reshape(shape)
    main = np.frombuffer(c._take(meta, 4 * dim * dim), "<i2").reshape(2, dim, dim)
    var = np.frombuffer(c._take(meta, 8 * dim), "<f4").reshape(2, dim)
    axes = np.frombuffer(c._take(meta, 4 * dim * dim), "<i2").reshape(2, dim, dim)
    context = _contexts(logweights, counts, dim)
    qa, qb = base._decode(meta, stream, context).reshape(2, 2, dim, n).transpose(0, 1, 3, 2)
    if not np.all(np.isfinite(var) & (var > 0)):
        raise ValueError("Invalid centroid variance")
    first, _ = _primary(qa, counts, weights, step, (main, var), decode=True)
    pred, _ = base._predict(first, weights, counts, coef=coef.astype("i4") * 4)
    second = _correction(qb, pred, weights[1], counts, correction, axes=axes)
    for name, w, params in zip(c._MODELS, weights, (first, second), strict=True):
        files[name] = base._model(header, counts, w, params)
    sat = Path(sat)
    sat.mkdir(parents=True, exist_ok=True)
    if any((sat / name).exists() or (sat / name).is_symlink() for name in files):
        raise FileExistsError(sat)
    for name, body in files.items():
        with (sat / name).open("xb") as f:
            f.write(body)
