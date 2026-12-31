"""Preserve quantized English trigram arcs using the installed 4-gram's order.

The two models usually agree on the available histories. Model only the
rank gaps and small cost discrepancies. Missing suffixes fall back to a
complete word list, so the grammar is not pruned a second time.
"""

import bz2
import hashlib
import struct
from functools import partial
from io import BytesIO

import numpy as np

from . import small_en, small_graph_compact, small_graph_en
from . import small_en_entropy as ans

MAGIC = b"EGP1"


def _context(data):
    """Read only the first two phrase levels. Preserve the LM's rank ties."""
    if not data.startswith(b"EN4D"):
        raise ValueError("Expected a ranked English four-gram")
    f = BytesIO(data)
    f.seek(36)
    info = f.read(small_en._INFO.size)
    bos, eos = small_en._INFO.unpack(info)[1:4:2]
    f.read(4)
    first = small_en._decode(f, 0, bz2.decompress)
    ids, prior = first[:2]
    ranked = np.frombuffer(f.read(2 * len(ids)), "<u2")
    if not np.array_equal(np.sort(ranked), ids):
        raise ValueError("Invalid English vocabulary")
    tag = int.from_bytes(f.read(1), "little")
    q = tag & 63
    if not 1 <= q <= 8:
        raise ValueError("Unknown cost grid")
    if not np.any(ids == bos) or not np.any(ids == eos) or bos == eos:
        raise ValueError("Missing sentence boundaries")
    ctx = ans._Context(first, ranked, q)

    def rows(order):
        if tag & ans._FOLDED:
            ans._fold(ctx, f, order, 256 if tag & 128 else 1024)
        else:
            decode = partial(ans._decode, block=512) if tag & 128 else ans._decode
            ans._unpack(ctx, f, False, decode)
        return ctx

    return ids, prior, ranked, bos, eos, rows


def _order(ctx, stream, history, count, lexical, arc=None):
    # The grammar uses its own global word ranks. Number continuations by
    # conditional LM cost, placing missing words after the LM's candidate list.
    if not count.sum():
        return (np.empty(0, "i4"),) * 3
    owner = ans._owners(count)
    starts = np.cumsum(count, dtype="i4") - count
    position = np.arange(len(owner), dtype="i4") - starts[owner]
    bucket = ans._width(count)[owner] * 8 + position * 8 // count[owner]
    old = ctx.row
    ctx.row = history
    degree = ctx.degree()
    if arc is not None:
        rank, cost = arc
        index, lower, where = ctx.coordinates(owner, lexical[rank], degree)
        ordered = index[ans._ordered(owner, index, 17)]
        gaps = np.diff(ordered, prepend=np.int32(0)) - 1
        gaps[position == 0] = ordered[position == 0]
        ans._field(stream, bucket, gaps, 256, bits=2)
    else:
        gaps = ans._field(stream, bucket, None, 256, bits=2)
        x = np.cumsum(gaps + 1, dtype="i4")
        x -= np.repeat(np.where(starts, x[starts - 1], 0), count) + 1
        ids, low, slots = ctx.recover(owner, degree, x)
        lmrank = np.full(len(ctx.unigram), -1, "i4")
        lmrank[lexical] = np.arange(len(lexical))
        mapped = lmrank[ids]
        if np.any(mapped < 0):
            raise ValueError("Sentence marker cannot be a grammar word")
        order = ans._ordered(owner, mapped, 16)
        rank, lower, where = mapped[order], low[order], slots[order]
        if np.any((np.diff(rank) <= 0) & (np.diff(owner) == 0)):
            raise ValueError("Invalid grammar rank order")
    ctx.row = old
    # Condition the exact byte on a half-nat cost group of the LM. There is
    # no quantization of the transmitted values in this step.
    bucket = (2 * lower // ctx.q).clip(0, 63)
    cost = ans._field(stream, bucket, None if arc is None else cost, 256)
    return rank, cost, where


def _convert(payload, model, inverse):
    magic = small_graph_compact.QUANTIZED
    if payload[:4] != (MAGIC if inverse else magic):
        raise ValueError("Unsupported quantized grammar")
    ids, prior, ranked, bos, eos, rows = _context(model)
    # Root arcs correspond to every LM entry except the sentence boundaries.
    keep = (ids != bos) & (ids != eos)
    words = ids[keep]
    header = 7 + small_graph_en._HEADER
    # The folded record can be shorter than VectorFst's per-state headers.
    if len(payload) < header or not payload.startswith(small_graph_en._PREFIX, 7):
        raise ValueError("Invalid English grammar header")
    start_id, n = struct.unpack_from("<qq", payload, header - 24)
    if not 0 < start_id < n <= (len(payload) - header) // 4:
        raise ValueError("Invalid English grammar state count")
    counts = np.frombuffer(payload, "<u2", n, header)
    if int(counts[0]) != len(words) or np.any(counts == 0):
        raise ValueError("Mismatched grammar word list")
    bits = (int(counts.sum()) + 7) // 8
    offset = header + 2 * n
    fresh = np.unpackbits(np.frombuffer(payload, "u1", bits, offset)).astype(bool)
    start = offset + bits + 2 * n - 1
    head = payload[4:start]
    u = len(words)
    # The root log probabilities use a finer scale. Keep every residual modulo 256.
    estimate = np.rint(-payload[4] * prior[keep]).astype("i4")
    if inverse:
        residual = np.frombuffer(payload, "u1", u, start).astype("i4")
        root = (residual + estimate).astype("u1")
        stream = BytesIO(payload[start + u : -32])
    else:
        if payload[start : start + 2 * u] != words.tobytes():
            raise ValueError("Mismatched grammar word IDs")
        root = np.frombuffer(payload, "u1", u, start + 2 * u)
        stream = BytesIO()
    count = counts[1:].astype("i4") - 1
    size = int(count.sum())
    cap = 1 + int(fresh[:u].sum())
    if not start_id <= cap <= len(count) or fresh.sum() != n - 2:
        raise ValueError("Inconsistent grammar histories")
    stop = int(count[:cap].sum())
    # The preallocated BOS state may interrupt the sequence of fresh
    # unigram IDs. All other destinations are allocated in arc order.
    history = np.insert(np.flatnonzero(keep)[fresh[:u]], start_id - 1, ids.searchsorted(bos))
    by_rank = words[np.argsort(root, kind="stable")]
    lookup = np.empty(65536, "i4")
    lookup[ranked] = np.arange(len(ranked))
    lexical = lookup[by_rank]
    if not inverse:
        a, b, cost = np.frombuffer(payload, "u1", offset=start + 3 * u).reshape(3, size)
        cumulative = np.cumsum((a.astype("i4") << 8) + b, dtype="i4")
        first = np.cumsum(count, dtype="i4") - count
        rank = cumulative - np.repeat(np.where(first, cumulative[first - 1], 0), count)
        if np.any((rank < 0) | (rank >= u)):
            raise ValueError("Unknown grammar rank")
    output = []
    for k, s, t in (
        (2, slice(None, cap), slice(None, stop)),
        (3, slice(cap, None), slice(stop, None)),
    ):
        if len(count[s]) != len(history):
            raise ValueError("Wrong number of English grammar states")
        arc = None if inverse else (rank[t], cost[t])
        r, x, where = _order(rows(k), stream, history, count[s], lexical, arc)
        if k == 2:
            # First-visit flags are in original FST word-ID order, not rank
            # order. Their destinations enumerate the trigram histories.
            owner = ans._owners(count[s])
            original = ans._ordered(owner, by_rank[r], 16)
            active = fresh[u + owner + np.arange(stop)]
            history = where[original[active]]
        if inverse:
            output.append((r, x))
    if not inverse:
        return (
            MAGIC
            + head
            + (root - estimate).astype("u1").tobytes()
            + stream.getvalue()
            + hashlib.sha256(payload).digest()
        )
    if stream.read(1):
        raise ValueError("Trailing English grammar data")
    rank, cost = (np.concatenate(x) for x in zip(*output, strict=True))
    gaps = np.diff(rank, prepend=np.int32(0))
    starts = (np.cumsum(count) - count)[count > 0]
    gaps[starts] = rank[starts]
    fields = np.array([gaps >> 8, gaps & 255, cost], "u1")
    data = magic + head + words.tobytes() + root.tobytes() + fields.tobytes()
    if hashlib.sha256(data).digest() != payload[-32:]:
        raise ValueError("English grammar checksum mismatch")
    return data


def transform(payload, path, inverse):
    """Use only explicit-rank 4-grams. Legacy grammars remain independent."""
    if inverse:
        return _convert(payload, path.read_bytes(), True)
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        return payload
    with path.open("rb") as f:
        if f.read(4) != b"EN4D":
            return payload
        f.seek(0)
        # A graph with a different unigram list can still use legacy storage.
        try:
            packed = _convert(payload, f.read(), False)
        except ValueError:
            return payload
    return packed if len(packed) < len(payload) else payload
