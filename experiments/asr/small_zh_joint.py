"""Losslessly store a speech trigram graph together with a sparse Mandarin LM.

Only the deployment representation changes. The restored graph, suffix indexes
and quantized Kneser-Ney masses are checked together before installation.
"""

import hashlib
import lzma
import struct
import zlib
from io import BytesIO

import numpy as np

from . import small_en_entropy as ans
from . import small_graph, small_zh

NAMES = ("zh_graph/graph.xz", "zh_lm/suffix.kn", "zh_lm/prior.xz")
MAGIC = b"GSH3"


def _take(f, n):
    data = f.read(n)
    if len(data) != n:
        raise ValueError("Truncated joint Mandarin model")
    return data


def _write(f, part):
    f.write(struct.pack("<I", len(part)) + part)


def _read(f):
    return _take(f, struct.unpack("<I", _take(f, 4))[0])


def _degree(n):
    return np.floor(np.log2(np.maximum(n, 1))).astype("i4")


def _codes(f, context, values=None, *, wide=False):
    return ans._field(f, context, values, 256, bits=3 if wide else 0)


def _level(kf, mf, base, prev, prob, older, order, keys=None, masses=None, *, relative=False):
    """The shorter suffix's probabilities predict the next set of successor IDs."""
    # Position of the suffix's candidate list in the previous level.
    suffix = prev % (base ** (order - 1))
    offset = prev.searchsorted(suffix * base)
    limit = prev.searchsorted((suffix + 1) * base) - offset
    history = prev // base
    siblings = prev.searchsorted((history + 1) * base) - prev.searchsorted(history * base)
    if relative and order > 1:
        # Within a row, negative log masses have a common normalization.
        # The difference from the least probable sibling approximates log
        # count, even when pruning removed some original left contexts.
        first = np.r_[True, history[1:] != history[:-1]]
        maxima = np.maximum.reduceat(prob, np.flatnonzero(first))
        strength = np.repeat(maxima, siblings[first]) - prob
        ctx = 10 * _degree(siblings if order == 2 else limit) + (strength // 5).clip(max=9)
        width = 2 if order == 2 else 6
    else:
        strength = prob if older is None else prob + older[1][older[0].searchsorted(history)]
        ctx = 12 * _degree(siblings) + (strength // 12).clip(max=11)
        width = 6
    count = None
    if keys is not None:
        count = np.bincount(prev.searchsorted(keys // base), minlength=len(prev))
    count = _codes(kf, ctx, count, wide=True)
    if np.any(count > limit) or not count.sum():
        raise ValueError("Invalid Mandarin branching factor")
    active = count > 0
    start = np.cumsum(count) - count
    parent = np.repeat(np.arange(len(prev)), count)
    # Rank within each sibling group by mass and continuation diversity.
    if relative and order > 1:
        # Dead ends, including sentence boundaries, have no outgoing
        # diversity but can still be common destinations.
        priority = prob - _degree(count + 1) - 4 * (limit == 0)
        perm = np.lexsort((-count, priority, history))
    else:
        priority = prob if order == 1 else prob - 2 * _degree(count)
        perm = np.lexsort((priority, history))
    if relative:
        # Gaps start short and grow near the end of the probability-ranked
        # row. The candidate-to-successor ratio sets their typical scale.
        buckets = 8 if order < 3 else 2
        position = np.arange(len(parent)) - start[parent]
        ctx = _degree(limit[parent] // count[parent]) * buckets
        ctx += position * buckets // count[parent]
    else:
        ctx = (_degree(limit) * 16 + _degree(count))[parent]
    if keys is not None:
        child = prev.searchsorted(keys % (base**order))
        inverse = np.empty(len(perm), "i4")
        inverse[perm] = np.arange(len(perm))
        local = inverse[child] - offset[parent]
        ranked = np.sort((parent << 16) + local) & 65535
        gaps = np.diff(ranked, prepend=-1) - 1
        gaps[start[active]] = ranked[start[active]]
        _codes(kf, ctx, gaps, wide=True)
    else:
        gaps = _codes(kf, ctx, wide=True)
        sums = np.r_[0, np.cumsum(gaps + 1)]
        ranked = sums[1:] - sums[start[parent]] - 1
        if np.any(ranked >= limit[parent]):
            raise ValueError("Invalid Mandarin suffix rank")
        slots = perm[offset[parent] + ranked]
        keys = np.sort(prev[parent] * base + prev[slots] % base)
        child = prev.searchsorted(keys % (base**order))

    # Singleton histories need only their maximum. Other histories often have
    # repeated singleton counts, hence many zero residuals from this maximum.
    ctx = _degree(count[active]) * 24 + (strength[active] // width).clip(max=23)
    peak = None if masses is None else np.maximum.reduceat(masses, start[active])
    ceiling = np.repeat(_codes(mf, ctx, peak), count[active])
    keep = count[parent] > 1
    groups, width = (10, 5) if relative and order < 3 else (12, 8)
    ctx = (ceiling[keep] // 5) * groups + (prob[child[keep]] // width).clip(max=groups - 1)
    delta = None if masses is None else ceiling[keep] - masses[keep]
    ceiling[keep] -= _codes(mf, ctx, delta)
    if np.any(ceiling < 0):
        raise ValueError("Invalid Mandarin mass")
    return keys, ceiling


def _forest(keys, pairs, q, words):
    """One omitted edge per selected interior bigram, directed toward higher degree."""
    b = len(words)
    left = pairs.searchsorted(keys // b)
    right = pairs.searchsorted(keys % (b * b))
    out = np.bincount(left, minlength=len(pairs))
    degree = _degree(out[left])
    ctx = 20 * degree + (q // 4).clip(max=19)
    priority = out + np.bincount(right, minlength=len(pairs))
    boundary = (pairs // b == words["<s>"]) | (pairs % b == words["</s>"])
    keep, forest = _omit(left, right, priority, boundary, 4 * degree + 255 - q)
    return keep, ctx[keep], forest


def _omit(left, right, priority, boundary, score):
    """Select one edge per non-root history, preferring high estimated coding costs."""
    # The strict total order precludes cycles. Ties use the lexical ID,
    # and sentence boundaries are always roots (their flow is open).
    size, n = len(priority), len(left)
    priority = priority.astype("i8") * size + np.arange(size)
    priority[boundary] = np.iinfo("i8").max
    incoming = priority[left] > priority[right]
    source = np.where(incoming, right, left)
    target = np.where(incoming, left, right)
    legal = (source != target) & ~boundary[source]
    # Prefer omitting edges whose counts would be expensive to code.
    rank = (score.astype("i8") - score.min(initial=0)) * n + np.arange(n)
    best = np.full(size, -1, "i8")
    np.maximum.at(best, source[legal], rank[legal])
    rows = np.flatnonzero(best >= 0)
    edges = best[rows] % n
    keep = np.ones(n, bool)
    keep[edges] = False
    return keep, (left, right, rows, edges, target[edges], np.where(incoming[edges], -1, 1))


def _balance(counts, n, forest):
    # At each interior history, incoming and outgoing counts are equal.
    # Accumulate the known imbalances up the forest by pointer doubling.
    left, right, rows, edges, parents, sign = forest
    incoming = np.bincount(right, weights=counts, minlength=n)
    outgoing = np.bincount(left, weights=counts, minlength=n)
    delta = (incoming - outgoing).astype("i8")
    up = np.full(n, -1, "i4")
    up[rows] = parents
    while np.any(up >= 0):
        ix = np.flatnonzero(up >= 0)
        delta += np.bincount(up[ix], weights=delta[ix], minlength=n).astype("i8")
        up[ix] = up[up[ix]]
    missing = sign * delta[rows]
    if np.any((missing < 0) | (missing > 65535)):
        raise ValueError("Invalid speech flow")
    counts[edges] = missing


def _trigrams(raw, words, keys, pairs, q, inverse):
    keep, ctx, forest = _forest(keys, pairs, q, words)
    b = len(words)
    counts = np.zeros(len(keys), "<u2")
    if not inverse:
        y, z, x, n = np.frombuffer(raw, "<u2").reshape(4, -1).astype("i8")
        ids = (x * b + y) * b + z
        ix = keys.searchsorted(ids)
        if np.any(ix >= len(keys)) or not np.array_equal(keys[ix], ids):
            raise ValueError("Missing speech trigram")
        counts[ix] = n
        stream = BytesIO()
        _codes(stream, ctx, counts[keep].astype("i4"), wide=True)
        return stream.getvalue()
    stream = BytesIO(raw)
    values = _codes(stream, ctx, wide=True)
    if stream.read(1) or np.any(values > 65535):
        raise ValueError("Invalid speech counts")
    counts[keep] = values
    _balance(counts, len(pairs), forest)
    x, rem = np.divmod(keys[counts > 0], b * b)
    y, z = np.divmod(rem, b)
    original = np.argsort(rem * b + x)
    return np.array([y, z, x, counts[counts > 0]], "<u2")[:, original].tobytes()


def _graph(raw, seed):
    stream = BytesIO(raw)
    if _take(stream, 38)[:6] != b"HLG1ZH":
        raise ValueError("Unexpected Mandarin graph")
    labels = _read(stream)
    if seed[:36] != small_zh.MAGIC + hashlib.sha256(labels).digest():
        raise ValueError("Wrong Mandarin vocabulary")
    words = {w: int(i) for w, i in (line.split() for line in labels.decode().splitlines())}
    if len(words) ** 4 >= 2**63 or set(words.values()) != set(range(len(words))):
        raise ValueError("Invalid sparse vocabulary")
    for _ in small_graph._FILES[1:-1]:
        _read(stream)
    _take(stream, 4)
    return words, raw[: stream.tell()], stream.read()


def _digest(graph, seed, prior):
    h = hashlib.sha256(graph)
    h.update(seed[:36] + zlib.decompress(seed[36:]))
    h.update(prior[:37] + lzma.decompress(prior[37:]))
    return h.digest()


def pack(graph, seed, prior, *, relative=True):
    """Encode three ordinary deployment seeds. No dictionaries or training files."""
    from . import small_zh_prior

    raw = lzma.decompress(graph)
    words, head, counts = _graph(raw, seed)
    if len(prior) < 38 or not prior.startswith(small_zh_prior.MAGIC + small_zh_prior._digest(seed)):
        raise ValueError("Mismatched sparse prior")
    levels = small_zh._decode(seed[36:], words)
    keys = [x.astype("i8") for x, _ in levels]
    if any(not len(x) for x in keys) or levels[-1][1].any():
        raise ValueError("Expected sparse four-gram indexes")
    sizes = [len(x) for x in keys]
    codes = np.frombuffer(lzma.decompress(prior[37:]), "u1").astype("i4")
    if len(codes) != sum(sizes):
        raise ValueError("Mismatched prior length")
    scores = np.split(codes, np.cumsum(sizes)[:-1])
    kf, mf = BytesIO(), BytesIO()
    kf.write((b"JKS3" if relative else b"JKS1") + seed[:36])
    mf.write((b"JMS3" if relative else b"JMS1") + prior[:37])
    _write(kf, zlib.compress(np.diff(keys[0], prepend=0).astype("<u2").tobytes()))
    mf.write(scores[0].astype("u1").tobytes())
    for i in (1, 2, 3):
        older = None if i == 1 else (keys[i - 2], scores[i - 2])
        _level(
            kf,
            mf,
            len(words),
            keys[i - 1],
            scores[i - 1],
            older,
            i,
            keys[i],
            scores[i],
            relative=relative,
        )
    speech = _trigrams(counts, words, keys[2], keys[1], scores[2], False)
    digest = _digest(raw, seed, prior)
    return MAGIC + digest + lzma.compress(head + speech), kf.getvalue(), mf.getvalue()


def unpack(graph, seed, prior):
    """Recover all three original byte streams from the shared records."""
    relative = seed.startswith(b"JKS3") and prior.startswith(b"JMS3")
    legacy = seed.startswith(b"JKS1") and prior.startswith(b"JMS1")
    if not graph.startswith(MAGIC) or not (relative or legacy):
        raise ValueError("Mismatched Mandarin streams")
    words, head, counts = _graph(lzma.decompress(graph[36:]), seed[4:])
    kf, mf = BytesIO(seed[40:]), BytesIO(prior[41:])
    key0 = np.cumsum(np.frombuffer(zlib.decompress(_read(kf)), "<u2"), dtype="i8")
    if not len(key0) or key0[-1] >= len(words) or np.any(np.diff(key0) <= 0):
        raise ValueError("Invalid Mandarin word IDs")
    keys = [key0]
    scores = [np.frombuffer(_take(mf, len(key0)), "u1").astype("i4")]
    for i in (1, 2, 3):
        older = None if i == 1 else (keys[i - 2], scores[i - 2])
        x, q = _level(kf, mf, len(words), keys[i - 1], scores[i - 1], older, i, relative=relative)
        keys.append(x)
        scores.append(q)
    if kf.read(1) or mf.read(1):
        raise ValueError("Trailing joint Mandarin data")
    tables = [(x, np.zeros(len(x), "i8")) for x in keys]
    lm = seed[4:40] + small_zh._encode(tables, words)
    mass = prior[4:41] + lzma.compress(np.concatenate(scores).astype("u1").tobytes())
    raw = head + _trigrams(counts, words, keys[2], keys[1], scores[2], True)
    if _digest(raw, lm, mass) != graph[4:36]:
        raise ValueError("Joint Mandarin checksum mismatch")
    return lzma.compress(raw), lm, mass


def store(assets):
    """Keep the legacy path for ordinary or non-reversible model combinations."""
    from . import small_zh_prior

    paths = [assets / name for name in NAMES]
    if any(p.parent.is_symlink() or p.is_symlink() or not p.is_file() for p in paths):
        return {}
    original = tuple(p.read_bytes() for p in paths)
    if not original[2].startswith(small_zh_prior.MAGIC):
        return {}
    try:
        encoded = pack(*original)
        if sum(map(len, encoded)) < sum(map(len, original)) and unpack(*encoded) == original:
            return dict(zip(NAMES, encoded, strict=True))
    except ValueError:
        # A graph may include events pruned by the LM, or use nonconserving
        # counts. The independent graph and language codecs support both.
        pass
    return {}


def restore(assets):
    """Validate all three streams before replacing any one of them."""
    paths = [assets / name for name in NAMES]
    original = unpack(*(p.read_bytes() for p in paths))
    for path, content in zip(paths, original, strict=True):
        path.write_bytes(content)
