"""Compact SAT/SI DiagGMM pairs with a polynomial alignment predictor.

Keep the transition topology and every Gaussian. Predict each SAT component
from the previous components in its PDF. Reconstruct the SI means and log
precisions from decoded SAT and only send large prediction errors.
"""

import lzma
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np

from . import small_acoustic as c

MAGIC = b"GMC3"
_LANES = 1024
_TOTAL = 1 << 14
_LIMIT = 1 << 16
_CAP = 40
_SIZE = 2 * _CAP + 2
_GROUPS = 256


def _contexts(logweights, counts, dim):
    # Weights and component counts predict the width of each code distribution.
    # Use integer arithmetic so decoding does not depend on floating-point ties.
    cells = []
    features = (np.arange(2 * dim) * 4 // dim).astype("u1")
    for side, codes in enumerate(logweights):
        rank = 4 * codes.astype("i4") - 13 * np.repeat(counts, counts)
        order = np.argsort(rank, kind="stable")
        bucket = np.empty(len(codes), "u1")
        bucket[order] = 8 * np.arange(len(order)) // len(order) + side * 128
        # The first component has no prediction history.
        bucket[np.cumsum(counts) - counts] += 8
        cells.append(features[:, None] * 16 + bucket)
    return np.concatenate(cells).ravel()


def _blocks(items):
    return np.pad(items, (0, -len(items) % _LANES)).reshape(-1, _LANES)


def _encode(meta, codes, context):
    """A parallel rANS stream. Each lane has a 32-bit state and 16-bit refills."""
    tokens = np.where(np.abs(codes) <= _CAP, codes + _CAP, _SIZE - 1).astype("u1")
    cells, symbols = _blocks(context), _blocks(tokens)
    counts = np.bincount(
        (cells.astype("i4") * _SIZE + symbols).ravel(), minlength=_GROUPS * _SIZE
    ).reshape(_GROUPS, _SIZE)
    # Reserve a count for every observed symbol. Put rounding slack on the mode.
    used = counts > 0
    pool = _TOTAL - used.sum(1, keepdims=True)
    freq = (counts * pool // counts.sum(1, keepdims=True).clip(min=1) + used).astype("u4")
    freq[np.arange(_GROUPS), counts.argmax(1)] += _TOTAL - freq.sum(1, dtype="u4")
    base = np.cumsum(freq, axis=1, dtype="u4") - freq
    meta.write(freq.astype("<u2").tobytes())
    meta.write(codes[tokens == _SIZE - 1].astype("<i2").tobytes())
    state = np.full(_LANES, _LIMIT, "u4")
    tails = []
    for row, group in zip(symbols[::-1], cells[::-1], strict=True):
        f = freq[group, row]
        cut = (state >> 18) >= f
        tails.append(state[cut].astype("<u2").tobytes())
        state[cut] >>= 16
        state = ((state // f) << 14) + (state % f) + base[group, row]
    return state.astype("<u4").tobytes() + b"".join(reversed(tails))


def _decode(meta, stream, context):
    out = np.empty(len(context), "i4")
    _decode_parts(meta, stream, ((context, out),))
    return out


def _decode_parts(meta, stream, parts):
    """Decode each context block before the caller constructs the next one."""
    freq = (
        np.frombuffer(c._take(meta, 2 * _GROUPS * _SIZE), "<u2")
        .astype("u4")
        .reshape(_GROUPS, _SIZE)
    )
    if not np.all(freq.sum(1) == _TOTAL):
        raise ValueError("Invalid centroid symbol table")
    base = np.cumsum(freq, axis=1, dtype="u4") - freq
    lookup = np.repeat(np.tile(np.arange(_SIZE, dtype="u1"), _GROUPS), freq.ravel()).reshape(
        _GROUPS, _TOTAL
    )
    state = np.frombuffer(c._take(stream, 4 * _LANES), "<u4").astype("u4")
    for context, dest in parts:
        cells = _blocks(context)
        out = np.empty_like(cells)
        for row, group in zip(out, cells, strict=True):
            idx = state & (_TOTAL - 1)
            row[:] = lookup[group, idx]
            state = (state >> 14) * freq[group, row] + idx - base[group, row]
            cut = state < _LIMIT
            words = np.frombuffer(c._take(stream, 2 * int(cut.sum())), "<u2")
            state[cut] = (state[cut] << 16) + words
        q = out.ravel()[: len(context)].astype("i4")
        wide = q == _SIZE - 1
        q -= _CAP
        q[wide] = np.frombuffer(c._take(meta, 2 * int(wide.sum())), "<i2")
        if np.any(q[len(dest) :]):
            raise ValueError("Invalid centroid padding")
        dest[:] = q[: len(dest)]
    if stream.read(1) or meta.read(1) or np.any(state != _LIMIT):
        raise ValueError("Trailing or corrupt centroid data")


def _normalize(logweights, counts):
    weights = np.exp(-logweights.astype("f8") / 16)
    starts = np.cumsum(counts) - counts
    return weights / np.repeat(np.add.reduceat(weights, starts, axis=1), counts, axis=1)


def _primary(x, counts, w, step, *, decode=False):
    # Count is a proxy for PDF occupation. Give more bits to common Gaussians.
    mass = np.repeat(counts.astype("f8") ** 4, counts) * (0.8 * w[0] + 0.2 * w[1])
    factor = (mass / np.exp(np.log(mass).mean())).clip(0.1, 30.0) ** -0.35
    steps = (step / 1000 * factor / np.exp(np.log(factor).mean()))[:, None]

    offsets = np.cumsum(counts) - counts
    sums = np.zeros((2, len(counts), x.shape[2]))
    reconstructed = np.empty(x.shape, "f8")
    codes = x if decode else np.empty(x.shape, "<i2")
    for i in range(counts.max()):
        active = np.flatnonzero(counts > i)
        idx = offsets[active] + i
        center = sums[:, active] / (i + 0.5)
        if not decode:
            codes[:, idx] = c._relative(x[:, idx], center, steps[idx])
        current = c._restore(codes[:, idx], center, steps[idx])
        sums[:, active] += current
        reconstructed[:, idx] = current
    return reconstructed, codes


def _predict(params, w, counts, *, target=None, coef=None):
    # A weighted least-squares correction shared across all PDFs. No utterances
    # or transcripts are needed to estimate it from the two existing GMMs.
    m, lp = params
    local = np.column_stack(params)
    group = np.add.reduceat(w[0, :, None] * local, np.cumsum(counts) - counts, axis=0)
    x = np.column_stack(
        (local, np.repeat(group, counts, axis=0), np.ones(len(m)), m * m, lp * lp, m * lp)
    )
    if coef is None:
        y = np.column_stack(target - params)
        mass = w[1] * np.repeat((counts / counts.mean()) ** 2.5, counts)
        xt = (x * mass[:, None]).T
        with np.errstate(all="ignore"):
            fit = np.linalg.solve(xt @ x + np.eye(x.shape[1]) * 0.01, xt @ y)
        if not np.all(np.isfinite(fit)):
            raise ValueError("Non-finite alignment predictor")
        coef = np.rint(fit * 4096).clip(-32767, 32767).astype("<i2")
    diff = np.einsum("ij,jk->ik", x, coef.astype("f8") / 4096)
    return params + np.stack(np.hsplit(diff, 2)), coef


def _correction(x, pred, weights, counts, step, *, decode=False):
    mass = counts.astype("f8") ** 5
    importance = np.repeat(mass / mass.mean(), counts) * weights * counts.mean()
    steps = ((step / 1000) * importance.clip(min=0.001) ** -0.4).clip(0.06, 5.0)[:, None]

    # A wider cell around zero makes most corrections disappear. Outside it
    # reconstruct at the bin center instead of overshooting a small outlier.
    def coordinate(k, scale):
        if decode:
            q = x[k]
        else:
            err = (x[k] - pred[k]) / scale
            q = np.sign(err) * np.ceil((np.abs(err) - 0.5).clip(min=0) * 3)
            if not np.all(np.abs(q) < 32768):
                raise ValueError("Out-of-range alignment correction")
        value = pred[k] + np.sign(q) * ((np.abs(q) + 1) / 3) * scale
        return value, q

    logp, ql = coordinate(1, np.sqrt(2.0) * steps)
    if not np.all(np.abs(logp) <= 80):
        raise ValueError("Invalid alignment precision")
    mean, qm = coordinate(0, np.exp(-0.5 * logp) * steps)
    if decode:
        return np.stack((mean, logp))
    return np.stack((qm, ql)).astype("<i2")


def _validate(step, correction, counts):
    if any(type(v) is not int or not 10 <= v <= 2000 for v in (step, correction)):
        raise ValueError("Expected integer steps in [10, 2000]")
    if not np.all((counts > 0) & (counts <= 65535)):
        raise ValueError("Invalid Gaussian counts")


def pack(sat, step=185, correction=475):
    """Pack an exp/sat directory. Both steps are in thousandths of a local sigma."""
    sat, header, raw, first_w, second_w, first, second = c._load(sat)
    counts = np.frombuffer(raw, "u1,<i4")["f1"].astype("i4")
    _validate(step, correction, counts)
    w = np.frombuffer(first_w + second_w, "<f4").reshape(2, -1)
    if not np.all(w > 0) or not np.allclose(
        np.add.reduceat(w.astype("f8"), np.cumsum(counts) - counts, axis=1), 1
    ):
        raise ValueError("Invalid Gaussian weights")
    logweights = np.rint(-16 * np.log(w)).clip(0, 255).astype("u1")
    weights = _normalize(logweights, counts)
    restored, qa = _primary(first.astype("f8"), counts, weights, step)
    pred, coef = _predict(restored, weights, counts, target=second)
    qb = _correction(second, pred, weights[1], counts, correction)

    meta = BytesIO()
    meta.write(struct.pack("<HH", step, correction))
    for part in [(sat / f).read_bytes() for f in c._SIDE] + [header]:
        meta.write(c._int(len(part)) + part)
    meta.write(counts.astype("<u2").tobytes())
    meta.write(logweights.tobytes())
    meta.write(coef.tobytes())
    context = _contexts(logweights, counts, first.shape[2])
    q = np.concatenate((qa, qb)).transpose(0, 2, 1).ravel()
    encoded = _encode(meta, q, context)
    info = lzma.compress(meta.getvalue(), preset=4)
    body = c._int(len(info)) + info + encoded
    return MAGIC + struct.pack("<I", zlib.crc32(body)) + body


def _model(header, counts, weights, params):
    out = BytesIO()
    out.write(header)
    mean, logp = params.astype("f4")
    inv = np.exp(logp)
    mean *= inv
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(inv) & (inv > 0)):
        raise ValueError("Invalid Gaussian")
    start = 0
    for n in counts:
        stop = start + n
        out.write(c._PDF + c._WEIGHTS + c._int(n) + weights[start:stop].astype("<f4").tobytes())
        for tag, matrix in ((c._MEANS, mean), (c._INV, inv)):
            out.write(
                tag + c._int(n) + c._int(mean.shape[1]) + matrix[start:stop].astype("<f4").tobytes()
            )
        out.write(c._END)
        start = stop
    return out.getvalue()


def unpack(data, sat):
    """Restore both DiagGMMs and exact graph inputs without the training model."""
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
    _validate(step, correction, counts)
    n = int(counts.sum())
    logweights = np.frombuffer(c._take(meta, 2 * n), "u1").reshape(2, n)
    weights = _normalize(logweights, counts)
    shape = (7 * dim + 1, 2 * dim)
    coef = np.frombuffer(c._take(meta, 2 * shape[0] * shape[1]), "<i2").reshape(shape)
    context = _contexts(logweights, counts, dim)
    qa, qb = _decode(meta, stream, context).reshape(2, 2, dim, n).transpose(0, 1, 3, 2)
    first, _ = _primary(qa, counts, weights, step, decode=True)
    pred, _ = _predict(first, weights, counts, coef=coef)
    second = _correction(qb, pred, weights[1], counts, correction, decode=True)
    for name, w, params in zip(c._MODELS, weights, (first, second), strict=True):
        files[name] = _model(header, counts, w, params)
    sat = Path(sat)
    sat.mkdir(parents=True, exist_ok=True)
    if any((sat / name).exists() or (sat / name).is_symlink() for name in files):
        raise FileExistsError(sat)
    for name, body in files.items():
        with (sat / name).open("xb") as f:
            f.write(body)
