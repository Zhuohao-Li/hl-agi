"""Lossless conditional ranks for the quantized English four-gram.

A new history often reuses the same words as its shorter suffix. Number
suffix words by decreasing conditional probability. Sort the resulting
positions and code their gaps. The decoder reconstructs all ranks from the
earlier levels. Every stream uses the same small integer entropy coder.
"""

import struct
import zlib
from copy import copy
from functools import partial
from io import BytesIO

import numpy as np


def _owners(count):
    return np.repeat(np.arange(len(count), dtype="i4"), count)


_BITS = 12
_MASK = (1 << _BITS) - 1
_LOW = 1 << 16
_BLOCK = 4096


def _groups(context):
    if not len(context):
        raise ValueError("Empty entropy stream")
    n = int(context.max()) + 1
    if n > 4096 or np.any(context < 0):
        raise ValueError("Invalid entropy model context")
    return n


def _cdf(freq):
    if np.any(freq.sum(axis=1) != (1 << _BITS)):
        raise ValueError("Unnormalized block table")
    return (np.cumsum(freq, axis=1, dtype="u4") - freq).reshape(-1)


def _encode(values, context, *, block=_BLOCK):
    """Quantize conditional frequencies and push symbols onto parallel rANS stacks.

    Every symbol that occurs gets at least one slot. Distribute the remaining
    slots in proportion to empirical counts. A 16-bit refill renormalizes any
    32-bit lane, so even a one-slot symbol needs at most one emitted word.
    """
    n = len(values)
    if len(context) != n or not n or values.min() < 0 or values.max() > 255:
        raise ValueError("Invalid English entropy symbols")
    count = _groups(context)
    indices = (context.astype("i4") << 8) + values
    hits = np.bincount(indices, minlength=count << 8).reshape(count, 256)
    hits[hits.sum(axis=1) == 0, 0] = 1
    active = hits > 0
    avail = (1 << _BITS) - active.sum(axis=1)
    cdf = np.cumsum(hits, axis=1) * avail[:, None] / hits.sum(axis=1)[:, None]
    freq = np.diff(np.rint(cdf).astype("i4"), prepend=0, axis=1) + active
    freq = freq.astype("u4")
    packed = zlib.compress(freq.astype("<u2").tobytes(), 6)
    out = [struct.pack("<I", len(packed)), packed]
    starts = _cdf(freq)
    weights = freq.reshape(-1)
    x = np.full(min(n, block), _LOW, "u4")
    extra = []
    for offset in reversed(range(0, n, block)):
        index = indices[offset : offset + block]
        state = x[: len(index)]
        f = weights[index]
        large = (state >> (32 - _BITS)) >= f
        extra.append(state[large].astype("<u2").tobytes())
        state[large] >>= 16
        state[:] = ((state // f) << _BITS) + (state % f) + starts[index]
    return b"".join(out + [x.astype("<u4").tobytes()] + extra[::-1])


def _decode(data, context, *, block=_BLOCK):
    """Pop the interleaved stacks in forward order and verify the initial states."""
    n = len(context)
    count = _groups(context)
    f = BytesIO(data)
    size = struct.unpack("<I", f.read(4))[0]
    freq = np.frombuffer(zlib.decompress(f.read(size)), "<u2").astype("u4").reshape(count, 256)
    starts = _cdf(freq)
    weights = freq.reshape(-1)
    lookup = np.repeat(np.tile(np.arange(256, dtype="u1"), count), weights.astype("i4"))
    x = np.frombuffer(f.read(4 * min(n, block)), "<u4").copy()
    low = np.frombuffer(f.read(), "<u2")
    out = np.empty(n, "u1")
    cursor = 0
    for offset in range(0, n, block):
        ctx = context[offset : offset + block].astype("i4")
        state = x[: len(ctx)]
        slot = state & _MASK
        chars = lookup[(ctx << _BITS) + slot]
        out[offset : offset + len(ctx)] = chars
        ids = (ctx << 8) + chars
        state[:] = weights[ids] * (state >> _BITS) + slot - starts[ids]
        missing = state < _LOW
        end = cursor + int(np.count_nonzero(missing))
        state[missing] = (state[missing] << 16) + low[cursor:end]
        cursor = end
    if cursor != len(low) or np.any(x != _LOW):
        raise ValueError("Incomplete entropy block")
    return out


def _bucket(n):
    return np.log2(n + 1).astype("i4")


def _ordered(parent, local, bits):
    # Stable ordering is essential for ties in quantized costs.
    return np.argsort((parent.astype("i8") << bits) + local, kind="stable").astype("i4")


class _Context:
    """Number words first by suffix cost and then by frequency.

    After AB, use the conditional rank under B. After ABC, use BC.
    A missing suffix contributes an empty list. Each level is restored
    in global rank order for the next suffix lookup and Kaldi conversion.
    """

    def __init__(self, unigrams, ranked, q=4):
        ids, scores = unigrams[:2]
        by_id = np.zeros(65536, "i4")
        by_id[ids] = np.arange(len(ids))
        self.uid = by_id[ranked]
        self.unigram = np.rint(-q * scores[self.uid]).astype("i4")
        self.previous = np.rint(-q * scores).astype("i4")
        self.row = None
        self.q = q

    def index(self, count, owner, rank, cost, suffix):
        # Order children by conditional cost, then by the global rank already
        # present in the stream. Next time the row will be the longest suffix.
        self.row = self.uid[rank] if self.row is None else suffix
        self.words = rank
        self.previous = cost
        self.count = count
        self.starts = np.cumsum(count, dtype="i4") - count
        self.order = _ordered(owner, cost, 8)
        self.owner = owner

    def degree(self):
        if self.row is None:
            return np.zeros(len(self.previous), "i4")
        return np.where(self.row >= 0, self.count[self.row], 0)

    def coordinates(self, owner, rank, degree):
        if self.row is None:
            return rank.astype("i4"), self.unigram[rank], None
        # Locate each continuation in its suffix's *global-rank sorted* row,
        # then change the absolute position to a probability rank.
        keys = (self.owner.astype("i8") << 16) + self.words
        target = (self.row[owner].astype("i8") << 16) + rank
        where = keys.searchsorted(target).clip(max=len(keys) - 1).astype("i4")
        hit = keys[where] == target
        del keys, target
        local = np.empty(len(self.order), "i4")
        local[self.order] = np.arange(len(self.order), dtype="i4") - self.starts[self.owner]
        index = np.where(hit, local[where], degree[owner] + rank)
        lower = np.where(hit, self.previous[where], self.unigram[rank])
        return index, lower, np.where(hit, where, -1)

    def recover(self, owner, degree, x):
        if np.any(x < 0):
            raise ValueError("Invalid English rank")
        if self.row is None:
            if np.any(x >= len(self.unigram)):
                raise ValueError("Unknown English rank")
            return x, self.unigram[x], None
        pos = degree[owner]
        hit = x < pos
        suffix = np.full(len(owner), -1, "i4")
        suffix[hit] = self.order[self.starts[self.row[owner[hit]]] + x[hit]]
        rank = x - pos
        rank[hit] = self.words[suffix[hit]]
        if np.any(rank >= len(self.unigram)):
            raise ValueError("Unknown English rank")
        lower = np.where(hit, self.previous[suffix], self.unigram[rank])
        return rank, lower, suffix


def _posclass(owner, pos, count, degree):
    n = count[owner]
    rank = (pos * 8) // n
    return (((_bucket(degree) // 2) * 16 + _bucket(count))[owner] << 3) + rank


def _scoreclass(lower, owner, count, bow):
    return ((_bucket(count) * 4 + np.minimum(np.maximum(bow, 0) // 2, 3))[owner] << 6) + lower.clip(
        0, 63
    )


def _pack(context, level, final, encode=_encode):
    rank, prob, count, bow = level
    cost = np.rint(-context.q * prob).clip(0, 255).astype("i4")
    bo = np.rint(-4 * bow).clip(-16, 239).astype("i4")
    owner = _owners(count)
    starts = np.cumsum(count, dtype="i4") - count
    pos = np.arange(len(owner), dtype="i4") - starts[owner]
    degree = context.degree()
    index, lower, suffix = context.coordinates(owner, rank, degree)
    if context.row is not None:
        index = index[_ordered(owner, index, 17)]
    delta = np.diff(index, prepend=np.int32(0))
    active = starts[count > 0]
    delta[active] = index[active]
    c = _posclass(owner, pos, count, degree)
    del index, degree, pos
    parent = np.minimum(context.previous, 63)
    take = count > 0
    hi = delta >> 8
    parts = [
        encode(np.minimum(255, count), parent),
        zlib.compress(count[count >= 255].astype("<u2").tobytes()),
        encode(bo[take] + 16, (parent[take] // 4) * 16 + _bucket(count[take])),
        encode(hi.clip(max=255), c),
        zlib.compress((hi[hi >= 255] - 255).astype("u1").tobytes()),
        encode(delta & 255, 2 * c + (hi > 0)),
        encode(cost, _scoreclass(lower, owner, count, bo)),
    ]
    if not final:
        context.index(count, owner, rank, cost, suffix)
    return struct.pack("<7I", *(len(x) for x in parts)) + b"".join(parts)


def _unpack(context, src, final, decode=_decode):
    parts = [src.read(n) for n in struct.unpack("<7I", src.read(28))]
    parent = np.minimum(context.previous, 63)
    count = decode(parts[0], parent).astype("i4")
    count[count == 255] = np.frombuffer(zlib.decompress(parts[1]), "<u2")
    if not 0 < int(count.sum()) <= 100_000_000:
        raise ValueError("Invalid English level size")
    take = count > 0
    bo = np.zeros_like(count)
    bo[take] = decode(parts[2], (parent[take] // 4) * 16 + _bucket(count[take])).astype("i4") - 16
    owner = _owners(count)
    starts = np.cumsum(count, dtype="i4") - count
    pos = np.arange(len(owner), dtype="i4") - starts[owner]
    degree = context.degree()
    c = _posclass(owner, pos, count, degree)
    hi = decode(parts[3], c).astype("i4")
    hi[hi == 255] += np.frombuffer(zlib.decompress(parts[4]), "u1")
    low = decode(parts[5], 2 * c + (hi > 0))
    x = np.cumsum((hi << 8) + low, dtype="i4")
    x -= np.repeat(np.where(starts, x[starts - 1], 0), count)
    del c, pos, hi, low
    rank, lower, suffix = context.recover(owner, degree, x)
    del x
    if context.row is not None:
        order = _ordered(owner, rank, 16)
        rank, lower, suffix = rank[order], lower[order], suffix[order]
    cost = decode(parts[6], _scoreclass(lower, owner, count, bo)).astype("i4")
    if not final:
        context.index(count, owner, rank, cost, suffix)
    if np.any((rank[1:] <= rank[:-1]) & (owner[1:] == owner[:-1])):
        raise ValueError("Repeated English continuation")
    return rank.astype("u2"), -cost.astype("f4") / context.q, count, (-bo).astype("f4") / 4


def encode_body(levels, ranked, q=4, *, compact=False, lanes=512):
    """Store three levels after the legacy unigram header and rank permutation."""
    context = _Context(levels[0], ranked, q)
    if len(levels) != 4 or not 1 <= q <= 8:
        raise ValueError("Expected three higher-order English levels")
    # A small package spends more bytes on independent coder states than on some streams.
    # The high bit of the quantizer selects a smaller lane count without changing scores.
    encode = partial(_encode, block=lanes) if compact else _encode
    body = bytearray([q | (128 if compact else 0)])
    for k, level in enumerate(levels[1:], 2):
        packed = _pack(context, level, k == 4, encode)
        body.extend(packed)
    return bytes(body)


def decode_body(f, unigrams, ranked, *, lanes=512):
    """Restore the levels needed for Kaldi's breadth-first state layout."""
    q = struct.unpack("<B", f.read(1))[0]
    if q & _FOLDED:
        if not 1 <= q & 31 <= 8:
            raise ValueError("Invalid English quantization")
        context = _Context(unigrams, ranked, q & 31)
        lanes = 256 if q & 128 else 1024
        levels = (_fold(context, f, k, lanes, ladder=q & _LADDER) for k in (2, 3, 4))
        return [unigrams, *levels]
    decode = partial(_decode, block=lanes) if q & 128 else _decode
    q &= 127
    if not 1 <= q <= 8:
        raise ValueError("Invalid English quantization")
    context = _Context(unigrams, ranked, q)
    levels = [unigrams]
    for k in range(2, 5):
        levels.append(_unpack(context, f, k == 4, decode))
    return levels


# Bit 6 of the quantizer selects the deployment-only predictive integer stream.
# The original encoder determines phrase capacity before any of these changes.
_FOLDED = 64
_LADDER = 32  # Use the bigram if the trigram suffix lacks this continuation.


def _width(x):
    return np.log2(np.maximum(x, 1)).astype("i4")


def _field(stream, context, value, lanes, *, bits=0):
    """Keep the leading one and a few mantissa bits. Pack the remainder by plane."""
    if not len(context):
        return np.empty(0, "i4")
    if value is not None:
        if bits:
            shift = (_width(value) - bits).clip(min=0)
            token = (value >> shift) + (shift << bits)
        else:
            token = value
        block = _encode(token, context, block=lanes)
        stream.write(struct.pack("<I", len(block)) + block)
        if bits:
            for i in range(shift.max()):
                stream.write(np.packbits((value[shift > i] >> i) & 1).tobytes())
        return value

    n = int.from_bytes(stream.read(4), "little")
    block = stream.read(n)
    if n < 4 or len(block) != n:
        raise ValueError("Truncated entropy block")
    token = _decode(block, context, block=lanes).astype("i4")
    if not bits:
        return token
    shift = ((token >> bits) - 1).clip(min=0)
    # A ladder can index three lists of up to 65,535 words. Only
    # its one-bit mantissa needs 18-bit ranks. Keep legacy bounds.
    limit = 16 if bits == 1 else 12 if bits == 3 else 14
    if shift.max() > limit:
        raise ValueError("Oversized rank")
    value = (token - (shift << bits)) << shift
    for i in range(shift.max()):
        mask = shift > i
        size = int(mask.sum())
        data = stream.read((size + 7) // 8)
        if len(data) * 8 < size:
            raise ValueError("Truncated rank")
        value[mask] += np.unpackbits(np.frombuffer(data, "u1"), count=size).astype("i4") << i
    return value


def _fold(context, stream, order, lanes, level=None, *, ladder=False):
    """Fold counts and rank gaps, keeping all original costs and backoffs."""
    encode = level is not None
    compact = lanes == 256
    if compact and ladder:
        lanes = 128
    count = None
    if encode:
        rank, prob, count, bow = level
    # An inexpensive history frequency proxy combines conditional surprisal
    # with the log number of continuations at the preceding level.
    degree = context.degree()
    d = _width(degree)
    parent = context.previous * 4 // context.q
    if order == 2:
        bucket = parent.clip(0, 63)
    else:
        bucket = (parent - 3 * _width(context.count)[context.owner] + 48).clip(0, 127) // 2
        if not compact:
            bucket = bucket * 4 + d // 4
    count = _field(stream, bucket, count, lanes, bits=2)
    if count.max() > len(context.unigram) or not 0 < int(count.sum()) <= 100_000_000:
        raise ValueError("Invalid English level size")
    active = count > 0
    c = _width(count)
    bucket = 8 * c + d // 2
    bo = np.zeros_like(count)
    backoff = np.rint(-4 * bow[active]).astype("i4") + 16 if encode else None
    bo[active] = _field(stream, bucket[active], backoff, lanes) - 16

    owner = _owners(count)
    starts = np.cumsum(count, dtype="i4") - count
    pos = np.arange(len(owner), dtype="i4") - starts[owner]
    # Suffix lists shrink with order. Condition on the available list and
    # progress through the row without transmitting each 16-bit gap as two bytes.
    if compact:
        groups = (c, (d // 3) * 8 + c // 2, d)[order - 2]
        bins = 8 if order == 2 else 4
    else:
        groups = (d // 2) * 16 + c
        bins = 8
    bucket = groups[owner] * bins + pos * bins // count[owner]
    gap = None
    fallback = ladder and order == 4
    if fallback:
        # At ABC, first try the list after BC. If it misses, use the list
        # after C. Both lists already exist, so no word IDs need to be added.
        pair = context.pair
        pair.row = pair.uid[context.words]
    if encode:
        index, lower, suffix = context.coordinates(owner, rank, degree)
        if fallback:
            missing = suffix < 0
            x, low, _ = pair.coordinates(owner[missing], rank[missing], pair.degree())
            index[missing] = degree[owner[missing]] + x
            lower[missing] = low
            del x, low, missing
        if order > 2:
            index = index[_ordered(owner, index, 18)]
        gap = np.diff(index, prepend=np.int32(0)) - 1
        gap[starts[active]] = index[starts[active]]
        del index
    gap = _field(stream, bucket, gap, lanes, bits=1 if ladder else 2)
    if not encode:
        x = np.cumsum(gap + 1, dtype="i4")
        x -= np.repeat(np.where(starts, x[starts - 1], 0), count) + 1
        if fallback:
            missing = x >= degree[owner]
            row = owner[missing]
            limit = degree[row]
            y, low, _ = pair.recover(row, pair.degree(), x[missing] - limit)
            x[missing] = limit + y
            del y, row, limit
        rank, lower, suffix = context.recover(owner, degree, x)
        if fallback:
            lower[missing] = low
            del low, missing
        del x
        if order > 2:
            by_word = _ordered(owner, rank, 16)
            rank, lower, suffix = rank[by_word], lower[by_word], suffix[by_word]
        if np.any((rank[1:] <= rank[:-1]) & (owner[1:] == owner[:-1])):
            raise ValueError("Repeated English continuation")
    del pos, gap, bucket, degree
    # Merging sparse bins avoids spending more on frequency tables than we
    # gain by distinguishing tiny changes in the suffix cost.
    if compact:
        band = c if order == 2 else c * 4 + (bo // 2).clip(0, 3)
        bucket = band[owner] * 16 + (lower // 4).clip(0, 15)
    else:
        band = c * 8 + bo.clip(0, 7)
        bucket = band[owner] * 32 + lower.clip(0, 31)
    cost = np.rint(-context.q * prob).astype("i4") if encode else None
    cost = _field(stream, bucket, cost, lanes)
    if order < 4:
        context.index(count, owner, rank, cost, suffix)
        if order == 2 and ladder:
            context.pair = copy(context)
    if not encode:
        return rank.astype("u2"), -cost.astype("f4") / context.q, count, (-bo).astype("f4") / 4


def repack(data):
    """Re-encode only a complete entropy LM, after pruning and quantization."""
    import bz2

    from . import small_en

    if data[:4] not in (b"EN4D", b"EN4J") or len(data) < 65536:
        return data
    implicit = data.startswith(b"EN4J")
    source = BytesIO(data)
    source.seek(36)
    info = source.read(small_en._INFO.size)
    source.read(4)
    first = small_en._decode(source, 0, bz2.decompress)
    ranked = (
        small_en._implicit_rank(info, *first[:2])
        if implicit
        else np.frombuffer(source.read(2 * len(first[0])), "<u2")
    )
    head = data[: source.tell()]
    tag = data[len(head)]
    ladder = implicit
    if tag & _FOLDED and (not ladder or tag & _LADDER):
        return data
    levels = decode_body(source, first, ranked, lanes=128 if implicit else 512)
    if source.read(1):
        raise ValueError("Trailing English model data")
    context = _Context(first, ranked, tag & 31)
    body = BytesIO()
    body.write(bytes([tag | _FOLDED | (_LADDER if ladder else 0)]))
    lanes = 256 if tag & 128 else 1024
    for order in (2, 3, 4):
        _fold(context, body, order, lanes, levels[order - 1], ladder=ladder)
    encoded = head + body.getvalue()
    if len(encoded) >= len(data):
        return data
    # Extra graph costs are bound to G.carpa, including the float sign bits.
    body.seek(0)
    check = decode_body(body, first, ranked)
    for old, new in zip(levels[1:], check[1:], strict=True):
        for x, y in zip(old, new, strict=True):
            if not np.array_equal(x.view("u1"), y.view("u1")):
                raise ValueError("English storage changed the language model")
    return encoded
