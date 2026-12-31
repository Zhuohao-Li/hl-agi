"""Tiny first-pass English grammars for the compact recognizer."""

import hashlib
import struct
from io import BytesIO

import numpy as np

from . import small_graph_en

QUANTIZED = b"EGQ1"
SHARED = b"EGL1"


def _order(owner, rank):
    return np.argsort((owner.astype("i8") << 16) + rank, kind="stable")


def _grid(values, scale):
    q = np.rint(values * scale)
    if not 1 <= scale <= 15 or np.any(~np.isfinite(q) | (q < 0) | (q >= 255)):
        raise ValueError("Invalid grammar cost or precision")
    return q.astype("u1")


def quantize(data, scale):
    """Keep all arcs, number continuations by unigram cost, and code rank gaps."""
    if type(scale) is not int or not 1 <= scale <= 15:
        raise ValueError("Invalid grammar cost or precision")
    _, n = small_graph_en._shape(data)
    header = small_graph_en._HEADER
    count = np.frombuffer(data, "<u2", n, header)
    total = int(count.sum())
    final = np.frombuffer(data, "<f4", n, header + 2 * n)
    valid = ~np.isposinf(final)
    end = np.full(n, 255, "u1")
    end[valid] = _grid(final[valid], scale)
    begin = header + 6 * n
    slots = begin + (total + 7) // 8
    labels = np.frombuffer(data, "<u2", total, slots)
    cost = _grid(np.frombuffer(data, "<f4", total, slots + 2 * total), scale)
    # State zero lists admissible words; every other state ends with #0.
    u = int(count[0])
    backoff = np.cumsum(count, dtype="i4")[1:] - 1
    take = labels != labels.max()
    if not np.array_equal(backoff, np.flatnonzero(~take)):
        raise ValueError("Expected one backoff at every non-root state")
    take[:u] = False
    owner = np.repeat(np.arange(1, n, dtype="i4"), count[1:].astype("i4") - 1)
    words = labels[:u][np.argsort(cost[:u], kind="stable")]
    rank = np.full(65536, -1, "i4")
    rank[words] = np.arange(u)
    index = rank[labels[take]]
    if np.any(index < 0):
        raise ValueError("Word absent from unigram arcs")
    order = _order(owner, index)
    position = index[order]
    delta = np.diff(position, prepend=0)
    starts = np.flatnonzero(np.r_[True, np.diff(owner) > 0]) if len(owner) else []
    delta[starts] = position[starts]
    return b"".join(
        (
            QUANTIZED,
            struct.pack("<BH", scale, int(labels.max())),
            data[: header + 2 * n],
            data[begin:slots],
            end.tobytes(),
            cost[backoff].tobytes(),
            labels[:u].tobytes(),
            cost[:u].tobytes(),
            (delta >> 8).astype("u1").tobytes(),
            delta.astype("u1").tobytes(),
            cost[take][order].tobytes(),
        )
    )


def expand(payload):
    """Undo the rank permutation before rebuilding suffix destinations."""
    if payload[:4] != QUANTIZED or len(payload) < 7:
        raise ValueError("Unknown English grammar")
    scale, disambig = struct.unpack_from("<BH", payload, 4)
    body = payload[7:]
    _, n = small_graph_en._shape(body)
    f = BytesIO(body)
    header = f.read(small_graph_en._HEADER)

    def stream(length, dtype="u1"):
        return np.frombuffer(f.read(length * np.dtype(dtype).itemsize), dtype, length)

    count = stream(n, "<u2")
    total = int(count.sum())
    u = int(count[0])
    m = total - u - (n - 1)
    if (
        not 1 <= scale <= 15
        or np.any(count == 0)
        or len(body) != len(header) + 4 * n - 1 + (total + 7) // 8 + 3 * (u + m)
    ):
        raise ValueError("Invalid quantized grammar")
    fresh = f.read((total + 7) // 8)
    end = stream(n)
    final = np.where(end == 255, np.inf, end.astype("<f4") / scale)
    labels = np.full(total, disambig, "<u2")
    cost = np.empty(total, "u1")
    cost[np.cumsum(count, dtype="i4")[1:] - 1] = stream(n - 1)
    labels[:u] = stream(u, "<u2")
    cost[:u] = stream(u)
    words = labels[:u][np.argsort(cost[:u], kind="stable")]
    gaps = (stream(m).astype("i4") << 8) + stream(m)
    # Reset at every history. The global sum can overflow 32 bits.
    degree = count[1:].astype("i4") - 1
    owner = np.repeat(np.arange(1, n, dtype="i4"), degree)
    cumulative = np.cumsum(gaps, dtype="i8")
    index = cumulative - np.repeat(np.r_[0, cumulative][np.cumsum(degree) - degree], degree)
    if np.any(index >= u):
        raise ValueError("Invalid unigram rank")
    arc = words[index]
    order = _order(owner, arc)
    destinations = np.arange(m) + u + owner - 1
    labels[destinations] = arc[order]
    cost[destinations] = stream(m)[order]
    return b"".join(
        (
            header,
            count.tobytes(),
            final.tobytes(),
            fresh,
            labels.tobytes(),
            (cost.astype("<f4") / scale).tobytes(),
        )
    )


def shared_seed(data):
    """Bind the shared recipe to the original list of reachable word IDs."""
    _, n = small_graph_en._shape(data)
    counts = np.frombuffer(data, "<u2", n, small_graph_en._HEADER)
    offset = small_graph_en._HEADER + 6 * n + (int(counts.sum()) + 7) // 8
    words = data[offset : offset + 2 * int(counts[0])]
    return SHARED + hashlib.sha256(words).digest()


def _phrases(states, address, history, limit):
    from . import small_en

    owner, word, prob, child = small_en._children(states, address)
    if len(word) > limit:
        # For larger LMs, cap the local search graph at the original scale.
        # Favor likely continuations and temper the prior on the history.
        value = prob + 0.625 * history[owner]
        keep = np.argsort(-value, kind="stable")[:limit]
        keep.sort()
        owner, word, prob, child = (x[keep] for x in (owner, word, prob, child))
    return owner, word, prob, child


def _rows(states, address, phrases, history, eos, disambig):
    """Write one backoff (#0) per history and convert EOS arcs to finals."""
    owner, word, prob, _ = phrases
    valid = word != eos
    count = 1 + np.bincount(owner[valid], minlength=len(address))
    final = np.full(len(count), np.inf, "<f4")
    final[owner[~valid]] = -prob[~valid]
    labels = np.full(count.sum(), disambig, "<u2")
    cost = np.empty(len(labels), "<f4")
    fresh = np.zeros(len(labels), bool)
    index = np.arange(valid.sum()) + owner[valid]
    labels[index] = word[valid]
    cost[index] = -prob[valid]
    fresh[index] = history[valid]
    # Histories losing all continuations should back off with zero penalty.
    bow = -states[address + 1].view("f4")
    cost[np.cumsum(count) - 1] = np.where((count > 1) | np.isfinite(final), bow, 0)
    return count, final, fresh, labels, cost


def _guide(root, second, third, prior, eos, disambig, *, blend_bos=None):
    """Reuse class statistics to protect paths through pruned histories."""
    _, _, active, words, cost = root
    if blend_bos is not None:
        # Save the unmodified unigrams for missing bigram continuations.
        base = np.zeros(len(prior.group), dtype="f4")
        base[words] = cost
        base[eos] = root[1][0]
    common = prior.rank[words] > 0
    # Blend the continuation prior with word frequency for common words.
    cost[common] = (cost[common] - prior.unigram[words[common]]) / 2

    # The first row belongs to BOS. Other rows follow active unigrams
    # in vocabulary order. Preserve any stronger explicit sentence ending.
    final = second[1][1:]
    classes = prior.group[words[active]]
    estimate = 3.25 - prior.pair[classes, prior.group[eos]]
    np.minimum(final, estimate.clip(min=0.125), out=final)

    if blend_bos is not None:
        from . import small_graph_mix

        histories = np.r_[blend_bos, words[active]].astype("i4")
        small_graph_mix.adjust(second, third, prior, base, histories, disambig)
        return

    # A deleted continuation also pays #0, sometimes twice. Retain most
    # of the penalty while giving the acoustic match more room in the beam.
    for _, _, _, labels, costs in (second, third):
        costs[labels == disambig] *= 0.75


def from_lm(seed, path, disambig, *, guide=None, interpolate=False):
    """Make the first-pass trigram from an unexpanded ConstArpa four-gram."""
    from . import small_en

    info, states, addr = small_en._read(path)
    bos, eos = small_en._INFO.unpack(info)[1:4:2]
    vocab = np.arange(len(addr))
    words = np.flatnonzero((addr >= 0) & (vocab != bos) & (vocab != eos)).astype("<u2")
    if (
        seed != SHARED + hashlib.sha256(words.tobytes()).digest()
        or min(addr[bos], addr[eos]) < 0
        or not words.size
        or words[-1] >= disambig
    ):
        raise ValueError("Inconsistent shared word IDs")
    fresh = states[addr[words] + 2] > 0
    # State zero backs off to the unigram, state one is the BOS history.
    root = (
        [len(words)],
        [-states[addr[eos]].view("f4")],
        fresh,
        words,
        -states[addr[words]].view("f4"),
    )
    uni = np.r_[addr[bos], addr[words[fresh]]]
    visit = states[uni].view("f4")
    visit[0] = states[addr[eos]].view("f4")
    bi = _phrases(states, uni, visit, 850_000)
    owner, word, prob, child = bi
    pair = np.flatnonzero((child >= 0) & (word != eos))
    bigram = child[pair]
    visit = visit[owner[pair]] + prob[pair]
    tri = _phrases(states, bigram, visit, 1_200_000 - len(word))
    # The FST compiler visits new states in arc order. After pruning,
    # drop empty histories so later occurrences use the preceding unigram.
    active = np.bincount(tri[0], minlength=len(pair)) > 0
    keep = np.zeros(len(word), bool)
    keep[pair[active]] = True
    tri = (np.cumsum(active, dtype="i4")[tri[0]] - 1, *tri[1:])
    second = _rows(states, uni, bi, keep, eos, disambig)
    third = _rows(states, bigram[active], tri, np.zeros(len(tri[0]), bool), eos, disambig)
    if interpolate:
        if guide is None:
            raise ValueError("Missing class table for interpolated grammar")
        _guide(root, second, third, guide, eos, disambig, blend_bos=bos)
    elif guide is not None:
        _guide(root, second, third, guide, eos, disambig)
    count, final, fresh, labels, cost = (
        np.concatenate(x) for x in zip(root, second, third, strict=True)
    )
    header = small_graph_en._PREFIX + struct.pack("<Qqqq", 3, 1, len(count), 0)
    payload = b"".join(
        (
            header,
            count.astype("<u2").tobytes(),
            final.astype("<f4").tobytes(),
            np.packbits(fresh).tobytes(),
            labels.tobytes(),
            cost.tobytes(),
        )
    )
    return small_graph_en.decode(payload)
