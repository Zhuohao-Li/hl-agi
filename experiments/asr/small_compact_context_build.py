"""Build-time only budgeted OpenSLR CTX5 tables. Inference needs only the compact decoder."""

import hashlib
import lzma
import struct

import numpy as np

from . import small_en
from . import small_extended as ext
from . import small_extended_build as full
from .small_compact_context import splits


def _mask(words, compounds):
    valid = set(
        map(tuple, np.frombuffer(lzma.decompress(compounds), "<i4").reshape(3, -1).T.tolist())
    )
    keep = np.fromiter((path in valid for path in splits(words)), dtype="u1")
    if keep.sum() != len(valid):
        raise ValueError("Unrepresentable compound")
    return lzma.compress(struct.pack("<I", len(keep)) + np.packbits(keep).tobytes())


def _top(score, count):
    if count < 1:
        raise ValueError("Invalid selection amount")
    available = np.isfinite(score)
    if available.sum() <= count:
        if not available.any():
            raise ValueError("No available English neighbours")
        return np.flatnonzero(available)
    threshold = np.partition(score, -count)[-count]
    keep = np.flatnonzero(score > threshold)
    tied = np.flatnonzero(score == threshold)[: count - len(keep)]
    return np.r_[keep, tied]


def _pairs(stats, uni, bo, count):
    freq, pairs = stats[:2]
    a, b, lp = pairs["f0"], pairs["f1"], pairs["f2"]
    gain = lp - uni[b] - bo[a]
    score = freq[a] + lp + np.log(np.maximum(gain, 1e-5))
    score[(gain <= 0) | ~np.isfinite(score)] = -np.inf
    keep = _top(score, count)
    return a[keep], b[keep], lp[keep]


def _accessible(core, width, left, right, a, b):
    """A missing bigram prefix makes every stored trigram with that prefix unusable."""
    _, states, offsets = core
    old = (a < len(offsets)) & (b < len(offsets))
    owner = offsets[a[old]]
    keep = np.zeros(len(a), bool)
    valid = np.flatnonzero(old)[owner >= 0]
    keep[valid] = ext._lookup(states, offsets[a[valid]], b[valid]) >= 0
    labels = np.r_[np.sort(left.astype("i8") * width + right), np.iinfo("i8").max]
    qry = a[~old].astype("i8") * width + b[~old]
    keep[~old] = labels[np.searchsorted(labels, qry)] == qry
    return keep


def _triples(stats, core, pairs, count):
    freq, _, rows, prefix, backup = stats
    a, b, c, lp = rows["f0"], rows["f1"], rows["f2"], rows["f3"]
    score = (
        np.log(rows["f4"].astype("f4"))
        - prefix
        + lp
        + np.log(np.maximum(lp - prefix - backup, 0.01))
    )
    common = np.stack([freq[a], freq[b], freq[c]], axis=1)
    score += 0.15 * (common.sum(1) - common.min(1))
    usable = _accessible(core, len(freq), pairs[0], pairs[1], a, b)
    score[~usable | ~np.isfinite(score)] = -np.inf
    keep = _top(score, count)
    return a[keep], b[keep], c[keep], lp[keep]


def _plan(net):
    # Fixed terminations cost more per entry in short streams. Start
    # with one triple per ten pairs, rising to about one per six.
    if net < 10_000:
        return net * 5 // 24, net // 48
    return net * 20 // 47, net * 17 // 235


def encode(model, words, costs, stats, aliases, compounds, *, budget=1_200_000):
    """Return a CTX5 body. The byte ceiling includes the 36-byte vocabulary binding."""
    core = small_en._read(model)
    if len(core[2]) + len(costs) != len(words):
        raise ValueError("Unexpected English word order")
    mask = _mask(words, compounds)
    rank, uni, bo = ext.rank_words(core, costs)
    digest = hashlib.sha256(rank.tobytes()).digest()
    net = budget - 36 - ext.HEADER.size - len(aliases) - len(mask)
    if net < 1200:
        raise ValueError("Insufficient compound/context budget")
    n, t = _plan(net)
    for _ in range(5):
        pairs = _pairs(stats, uni, bo, n)
        raw = full._encode_pairs(*pairs, rank)
        triples = _triples(stats, core, pairs, t)
        tri = lzma.compress(full._encode_trigrams(triples, rank, len(costs)), preset=2)
        used = len(raw) + len(tri)
        if used <= net:
            head = ext.HEADER.pack(b"CTX5", digest, len(raw), len(tri), len(aliases))
            return head + raw + tri + aliases + mask
        scale = min(0.97, (net / used) ** 1.15 * 0.99)
        n, t = max(1, int(n * scale)), max(1, int(t * scale))
    raise ValueError("Unable to meet the requested context budget")


def pack(archive, model, words, costs, symbols, phones, lexicon, *, budget=1_200_000):
    paths, readings = full._readings(lexicon, words, symbols, phones)
    joined = full._compounds(paths, readings, words)
    stats, pair_lp = full._train(archive, words, len(words) - len(costs), joined)
    aliases = full._aliases(paths, readings, words, stats[0])
    compounds = full._dominant(joined, stats[0], pair_lp)
    return encode(model, words, costs, stats, aliases, compounds, budget=budget)
