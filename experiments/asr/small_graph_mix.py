"""Adjust existing search costs using the compact English reranker's class statistics."""

import numpy as np


def adjust(second, third, prior, base, one, disambig):
    """Interpolate an explicit trigram with its bigram or unigram fallback in place."""
    bos = one[0]
    group, rank = prior.group, prior.rank

    def lexical(src, dst):
        u, v = group[src], group[dst]
        neighbors = prior.left[rank[dst], u].astype("f4") + prior.right[rank[src], v]
        return -prior.unigram[dst] - prior.pair[u, v], neighbors / 8

    def members(rows):
        count, _, _, target, _ = rows
        owner = np.repeat(np.arange(len(count)), count)
        stop = np.cumsum(count) - 1
        active = target != disambig
        return owner, stop, active

    i2, stop2, emit2 = members(second)
    labels2, cost2 = second[3:]
    source = one[i2]
    before, prev = source[second[2]], labels2[second[2]]
    bigram = cost2[second[2]]
    i3, stop3, emit3 = members(third)
    labels3, cost3 = third[3:]
    a, b, c = before[i3[emit3]], prev[i3[emit3]], labels3[emit3]
    current = cost3[emit3]

    # Retrieve the shorter continuation price without embedding another lookup table.
    key = source.astype("i8") * len(group) + labels2
    # BOS can be the largest label. Sort state starts before the key lookup.
    index = key.argsort()
    wanted = b.astype("i8") * len(group) + c
    match = index[key.searchsorted(wanted, sorter=index).clip(max=len(key) - 1)]
    backoff = np.zeros_like(base)
    backoff[one] = cost2[stop2]
    suffix = np.where(key[match] == wanted, cost2[match], base[c] + backoff[b])
    bo = cost3[stop3][i3[emit3]]

    # A frequent three-word sequence with a large gap to the shorter context
    # warrants a stronger discount. A weak one should approach the suffix.
    freq = np.where(a == bos, 5.0, -prior.unigram[a])
    gain = np.log(np.maximum(suffix + bo - current, 0.125))
    evidence = 13.625 - 0.6 * freq - 1.125 * bigram[i3[emit3]] - current + 0.5 * gain
    keep = 1 / (1 + np.exp(np.clip(-2.5 * evidence, -30, 30)))
    direct = np.maximum(current - 0.875 + 0.375 * bo, 0.125)
    mix = -np.log(keep * np.exp(-direct) + (1 - keep) * np.exp(-suffix - 0.4 * bo))

    cls, neighbor = lexical(b, c)
    high = prior.triple[group[a], group[b], group[c]]
    value = current + 0.625 * (mix - current) + 0.08 * (cls - current)
    cost3[emit3] = np.maximum(value - 0.12 * (neighbor + high) - 0.125, 0.01)
    cls, neighbor = lexical(source[emit2], labels2[emit2])
    current = cost2[emit2]
    cost2[emit2] = np.maximum(current + 0.08 * (cls - current) - 0.12 * neighbor - 0.0625, 0.01)
    cost2[stop2] *= 0.875
    cost3[stop3] *= 0.875
