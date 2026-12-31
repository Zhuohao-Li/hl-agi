"""Lossless Mandarin n-gram flow for the speech plus news tables.

A four-gram is an edge linking two three-character histories. All interior
histories have the same total incoming and outgoing count. The same holds
for the speech-only trigram graph one level down. Do not apply this to
discounted probabilities, pruned histories or sparse quantized masses.
"""

import hashlib
import lzma
import zlib
from io import BytesIO

import numpy as np

from . import small_zh
from . import small_zh_joint as joint

MAGIC = b"GSH4"
SEED = b"JKS2"


def _level(stream, words, prev, order, keys=None):
    """Encode nonempty continuation sets as sorted ranks in the shorter suffix."""
    base, end = len(words), words["</s>"]
    history = prev // base
    suffix = prev % (base ** (order - 1))
    offset = prev.searchsorted(suffix * base).astype("i4")
    limit = (prev.searchsorted((suffix + 1) * base) - offset).astype("i4")
    width = prev.searchsorted((history + 1) * base) - prev.searchsorted(history * base)
    ctx = joint._degree(limit) * 16 + joint._degree(width)
    # No history other than a sentence end has zero outgoing edges. A
    # single possible successor needs neither an explicit count nor a tag.
    count = (prev % base != end).astype("i4")
    rows = (count > 0) & (limit > 1)
    if keys is not None:
        observed = np.bincount(prev.searchsorted(keys // base), minlength=len(prev))
        if len(observed) != len(prev) or np.any((observed > 0) != count):
            raise ValueError("Incomplete four-gram histories")
        counts = observed[rows] - 1
    else:
        counts = None
    count[rows] += joint._codes(stream, ctx[rows], counts, wide=True)
    if np.any(count > limit) or not count.sum():
        raise ValueError("Invalid continuation count")

    # Continuation diversity is a proxy for frequency known before decoding
    # any of these events. Break equal ranks by the original lexical order.
    priority = np.where(prev % base == end, base + 1, count)
    perm = np.lexsort((-priority, history))
    left = np.repeat(np.arange(len(prev), dtype="i4"), count)
    first = np.r_[True, left[1:] != left[:-1]]
    ctx = (joint._degree(limit) * 16 + joint._degree(count))[left] + 256 * first
    need = limit[left] > count[left]
    if keys is not None:
        right = prev.searchsorted(keys % (base**order)).astype("i4")
        rank = np.empty(len(prev), "i4")
        rank[perm] = np.arange(len(prev))
        positions = (left.astype("i8") << 16) + rank[right] - offset[left]
        local = (np.sort(positions) & 65535).astype("i4")
        gaps = np.diff(local, prepend=np.int32(-1)) - 1
        gaps[first] = local[first]
        joint._codes(stream, ctx[need], gaps[need], wide=True)
    else:
        steps = np.ones(len(left), "i4")
        steps[need] += joint._codes(stream, ctx[need], wide=True)
        prefix = np.r_[0, np.cumsum(steps)]
        first_index = np.cumsum(count) - count
        ranks = prefix[1:] - prefix[first_index[left]] - 1
        if np.any(ranks >= limit[left]):
            raise ValueError("Invalid continuation rank")
        right = perm[offset[left] + ranks]
        # The direct suffix list is already in lexical order. Restore it
        # within each history and retain the endpoints for count recovery.
        right = (np.sort((left.astype("i8") << 32) + right) & 0xFFFFFFFF).astype("i4")
        keys = prev[left] * base + prev[right] % base
    return keys, left, right


def _frequencies(stream, words, history, left, right, counts=None):
    """Omit a forest of high-information four-gram counts and solve by conservation."""
    base, n = len(words), len(history)
    incoming = np.bincount(right, minlength=n)
    outgoing = np.bincount(left, minlength=n)
    prior = joint._degree(incoming[left]) + joint._degree(outgoing[right])
    size = joint._degree(outgoing[left]) + joint._degree(incoming[right])
    boundary = (history // base**2 == words["<s>"]) | (history % base == words["</s>"])
    keep, forest = joint._omit(left, right, outgoing + incoming, boundary, prior - size)
    ctx = (32 * size + prior)[keep]
    if counts is not None and (np.any(counts < 1) or np.any(counts > 65535)):
        raise ValueError("Expected positive 16-bit counts")
    values = None if counts is None else counts[keep] - 1
    explicit = joint._codes(stream, ctx, values, wide=True)
    result = np.zeros(len(left), "i4")
    result[keep] = explicit + 1
    joint._balance(result, n, forest)
    if (
        np.any(result <= 0)
        or np.any(result > 65535)
        or (counts is not None and not np.array_equal(counts, result))
    ):
        raise ValueError("Nonconserving four-gram counts")
    return result


def _prefixes(stream, words, keys, left, right, final, levels=None):
    """Recover initial spans and the speech graph's priors by summing suffixes."""
    base, bos, eos = len(words), words["<s>"], words["</s>"]
    tables = [(keys[-1], final)]
    prior = None
    for i in (2, 1):
        size = len(keys[i])
        ends = keys[i] % base == eos
        initial = keys[i] // base**i == bos
        # Initial histories are raw counts. A complete short utterance
        # has no extension so its multiplicity must be sent separately.
        short = initial & ends
        total = np.bincount(left[i], weights=final, minlength=size).astype("i8")
        if i == 2:
            other = np.bincount(right[i], weights=final, minlength=size).astype("i8")
            total[ends] = other[ends]
        value = None if levels is None else levels[i][1][short]
        total[short] = joint._codes(stream, np.zeros(short.sum(), "i4"), value, wide=True)
        if i == 2:
            # Speech-only counts are bounded by the speech+news totals.
            prior = 4 * (15 - joint._degree(total).clip(max=15))
        final = total
        tables.append((keys[i], total))
    tables.append((keys[0], np.zeros(len(keys[0]), "i4")))
    return tables[::-1], prior


def _tables(stream, words, source=None):
    if source is None:
        k = np.cumsum(np.frombuffer(zlib.decompress(joint._read(stream)), "<u2"), dtype="i8")
        if not len(k) or k[-1] >= len(words) or np.any(np.diff(k) <= 0):
            raise ValueError("Invalid character IDs")
    else:
        k = source[0][0].astype("i8")
        joint._write(stream, zlib.compress(np.diff(k, prepend=0).astype("<u2").tobytes()))
    keys, left, right = [k], [], []
    for i in (1, 2, 3):
        data = None if source is None else source[i][0].astype("i8")
        nxt, a, b = _level(stream, words, keys[-1], i, data)
        keys.append(nxt)
        left.append(a)
        right.append(b)
    final = _frequencies(
        stream, words, keys[2], left[2], right[2], None if source is None else source[3][1]
    )
    return _prefixes(stream, words, keys, left, right, final, source)


def _digest(graph, seed):
    h = hashlib.sha256(graph)
    h.update(seed[:36])
    h.update(zlib.decompress(seed[36:]))
    return h.digest()


def pack(graph, seed):
    raw = lzma.decompress(graph)
    words, head, speech = joint._graph(raw, seed)
    stream = BytesIO()
    levels = small_zh._decode(seed[36:], words)
    tables, prior = _tables(stream, words, levels)
    counts = joint._trigrams(speech, words, tables[2][0], tables[1][0], prior, False)
    return MAGIC + _digest(raw, seed) + lzma.compress(head + counts), SEED + seed[
        :36
    ] + stream.getvalue()


def unpack(graph, seed):
    if not (graph.startswith(MAGIC) and seed.startswith(SEED)):
        raise ValueError("Mismatched Mandarin full streams")
    words, head, counts = joint._graph(lzma.decompress(graph[36:]), seed[4:])
    stream = BytesIO(seed[40:])
    tables, prior = _tables(stream, words)
    if stream.read(1):
        raise ValueError("Trailing full four-gram data")
    lm = seed[4:40] + small_zh._encode(tables, words)
    raw = head + joint._trigrams(counts, words, tables[2][0], tables[1][0], prior, True)
    if _digest(raw, lm) != graph[4:36]:
        raise ValueError("Mandarin full model checksum mismatch")
    return lzma.compress(raw), lm


def store(assets):
    """Fall back for sparse, unrecognized or nonconserving combinations."""
    if (assets / joint.NAMES[2]).exists():
        return {}
    paths = [assets / name for name in joint.NAMES[:2]]
    if any(p.parent.is_symlink() or p.is_symlink() or not p.is_file() for p in paths):
        return {}
    original = tuple(p.read_bytes() for p in paths)
    graph, seed = original
    if not graph.startswith(b"\xfd7zXZ\0") or not seed.startswith(small_zh.MAGIC):
        return {}
    try:
        encoded = pack(graph, seed)
        if sum(map(len, encoded)) < sum(map(len, original)) and unpack(*encoded) == original:
            return dict(zip(joint.NAMES[:2], encoded, strict=True))
    except ValueError:
        # The original independent formats also handle partial coverage.
        pass
    return {}


def restore(assets):
    paths = [assets / name for name in joint.NAMES[:2]]
    original = unpack(*(p.read_bytes() for p in paths))
    for path, data in zip(paths, original, strict=True):
        path.write_bytes(data)
