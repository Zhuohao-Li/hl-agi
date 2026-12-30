"""Restore a CTX4 English extension using the active core and word order.

The three state blocks are the new unigram states, a compact set of changed
bigram histories, and the original subtrees. Only the first two are writable.
No training resources or full-size intermediate model are needed at runtime.
"""

import bz2
import hashlib
import lzma
import struct
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import small_context, small_en

# Rank digest and byte lengths for pairs, trigrams and aliases. Compounds
# occupy the remaining bytes. small_lex additionally binds the core and lexicon.
HEADER = struct.Struct("<4s32sIII")


def rank_words(core, costs):
    info, state, off = core
    bos, eos = small_en._INFO.unpack(info)[1:4:2]
    uni, bo = small_context._probabilities(state, off, costs)
    freq = np.full(len(uni), -np.inf, "f4")
    ok = np.flatnonzero(off >= 0)
    # Binary exponents and mantissas give a deterministic approximation to
    # log frequency even when the training and deployment libm differ.
    mantissa, exponent = np.frexp(1 + state[off[ok] + 2])
    freq[ok] = np.rint(256 * (exponent + 2 * mantissa - 2)) - 368 * bo[ok] + 128 * uni[ok]
    freq[len(off) :] = 128 * uni[len(off) :]
    freq[eos] = freq[bos]
    order = np.argsort(-freq, kind="stable")
    return np.argsort(order).astype("<i4"), uni, bo


def _decode_pairs(payload, rank, start):
    data = bz2.decompress(payload)
    counts = np.frombuffer(data, "<u4", len(rank)).astype("i8")
    n = int(counts.sum())
    offset = len(rank) * 4
    if n <= 0 or len(data) != offset + 4 * n:
        raise ValueError("Invalid sparse pair count")
    low = np.frombuffer(data, "u1", n, offset)
    high = np.frombuffer(data, "<u2", n, offset + n).astype("i4")
    cost = np.frombuffer(data, "u1", n, offset + 3 * n)
    a = np.repeat(np.arange(len(rank)), counts)
    cum = np.cumsum(low + (high << 8))
    index = cum - np.r_[0, cum][(np.cumsum(counts) - counts)[a]]
    if index.max() >= len(rank):
        raise ValueError("Invalid bigram rank")
    b = np.argsort(rank)[index]
    if np.any((a < start) & (b < start)) or np.any((np.diff(a) == 0) & (np.diff(b) == 0)):
        raise ValueError("Unexpected old or repeated bigram")
    order = np.lexsort((b, a))
    return a[order], b[order], -cost[order].astype("f8") / 4


def _decode_trigrams(data, rank, nwords):
    counts = np.frombuffer(data, "<u4", nwords).astype("i8")
    size = int(counts.sum())
    if size < 1 or len(data) != 4 * nwords + 7 * size:
        raise ValueError("Malformed trigram table")

    def read(offset):
        low = np.frombuffer(data, "u1", size, offset)
        high = np.frombuffer(data, "<u2", size, offset + size).astype("i4")
        return low + (high << 8)

    owner = np.repeat(np.arange(nwords, dtype="i4"), counts)
    cum = np.cumsum(read(4 * nwords))
    first = cum - np.r_[0, cum][(np.cumsum(counts) - counts)[owner]]
    second = read(4 * nwords + 3 * size)
    flags = np.frombuffer(data, "u1", size, 4 * nwords + 6 * size)
    where = flags >> 6
    if max(first.max(), second.max()) >= len(rank) or np.any(where > 2):
        raise ValueError("Invalid neighbour rank")
    rev = np.argsort(rank).astype("i4")
    x, y = rev[first], rev[second]
    anchor = owner + len(rank) - nwords
    return (
        np.where(where == 0, anchor, x),
        np.where(where == 0, x, np.where(where == 1, anchor, y)),
        np.where(where == 2, anchor, y),
        -(flags & 63).astype("f4") / 4,
    )


def _lookup(state, pos, token):
    # Kaldi stores every state's sorted (label, value) array after its first 3 fields.
    size = state[pos + 2]
    left = np.zeros_like(size)
    right = size.copy()
    while np.any(left < right):
        mid = (left + right) // 2
        lower = (left < right) & (state[np.minimum(pos + 3 + 2 * mid, len(state) - 1)] < token)
        right = np.where(lower, right, mid)
        left = np.where(lower, mid + 1, left)
    edge = pos + 3 + 2 * left
    exists = (left < size) & (state[np.minimum(edge, len(state) - 1)] == token)
    return np.where(exists, edge + 1, -1)


def _scores(code, node, tail):
    # A code is either an inline float or an odd relative pointer. The input
    # node address is measured from the start of the original subtree block.
    result = code.copy()
    link = (code & 1) != 0
    result[link] = tail[node[link] + (code[link] >> 1)]
    return result.view("f4")


def _trigram_block(head, tail, addr, triples):
    """Insert changed histories while preserving their old longer continuations."""
    a, b, c, lp = triples
    if any(np.any(addr[x] < 0) for x in (a, b, c)):
        raise ValueError("Unknown trigram word")
    pos = _lookup(head, addr[a], b)
    # An unattached triple cannot be reached once its lower order prefix is pruned.
    keep = np.flatnonzero(pos >= 0)
    if not len(keep):
        return np.empty(0, "<i4")
    keep = keep[np.lexsort((c[keep], pos[keep]))]
    slot, first, count = np.unique(pos[keep], return_index=True, return_counts=True)
    parent = addr[a[keep[first]]]
    owner = small_en._owners(count)
    label = c[keep]
    if np.any((np.diff(owner) == 0) & (np.diff(label) <= 0)):
        raise ValueError("Repeated trigram")

    # Locate the old histories. A previously terminal bigram has no child list.
    tag = head[slot]
    active = (tag & 1) != 0
    prior = np.where(active, parent + (tag >> 1) - len(head), 0)
    before = np.zeros(len(slot), "i4")
    backoff = np.zeros(len(slot), "f4")
    before[active] = tail[prior[active] + 2]
    backoff[active] = tail[prior[active] + 1].view("f4")
    old = before > 0
    if np.any(label[first[old]] <= tail[prior[old] + 1 + 2 * before[old]]):
        raise ValueError("Unexpected old trigram")

    # Calibrate the remaining backoff after adding the new edges. Floors handle
    # near-unit retained mass after rounding conditional costs to quarter nats.
    previous = small_en._owners(before)
    src = small_en._arcs(prior, before, previous)
    old_lp = _scores(tail[src + 1], prior[previous], tail)
    old_mass = np.bincount(previous, weights=np.exp(old_lp.astype("f8")), minlength=len(slot))
    short = addr[b[keep]]
    lower = _lookup(head, short, label)
    low = head[short + 1].view("f4") + head[addr[label]].view("f4")
    found = lower >= 0
    low[found] = _scores(head[lower[found]], short[found] - len(head), tail)
    prob = lp[keep].astype("f4")
    lost = np.bincount(owner, weights=np.exp((low + backoff[owner]).astype("f8")))
    fresh = np.bincount(owner, weights=np.exp(prob.astype("f8")))
    ratio = (1 - old_mass - fresh).clip(min=0.001) / (1 - old_mass - lost).clip(min=0.001)
    bow = (backoff + np.log(ratio.clip(0.01, 1))).astype("<f4")

    # Move all old subtrees as a unit. Only links that cross the insertion move.
    sizes = 3 + 2 * (count + before)
    extra = int(sizes.sum())
    if len(head) + len(tail) + extra >= 1 << 30:
        raise ValueError("Expanded table too large")
    for p in addr[addr >= 0]:
        code = head[p + 4 : p + 3 + 2 * head[p + 2] : 2]
        code[(code & 1) != 0] += 2 * extra
    out = np.zeros(extra, "<i4")
    new = (np.cumsum(sizes) - sizes).astype("i4")
    head[slot] = 2 * (len(head) + new - parent) + 1
    out[new] = tag
    out[new[active]] = tail[prior[active]]
    out[new + 1] = bow.view("i4")
    out[new + 2] = before + count
    dst = small_en._arcs(new, before, previous)
    out[dst] = tail[src]
    code = tail[src + 1]
    links = (code & 1) != 0
    changed = previous[links]
    code[links] += 2 * (prior[changed] + extra - new[changed])
    out[dst + 1] = code
    slots = small_en._arcs(new + 2 * before, count, owner)
    out[slots] = label
    out[slots + 1] = prob.view("i4") & -2
    return out


def _compile_graph(payload, size, output, fstcompile, compounds):
    """Always keep the original word. Give each alternative a cost of one nat."""
    pairs = np.frombuffer(lzma.decompress(payload), "<u4").reshape(2, -1)
    if np.any(pairs == 0) or np.any(pairs >= size) or np.any(pairs[0] == pairs[1]):
        raise ValueError("Invalid pronunciation alias")
    labels = defaultdict(list)
    for source, target in pairs.T.tolist():
        labels[source].append(target)
    merge = defaultdict(list)
    edges = np.frombuffer(lzma.decompress(compounds), "<u4").reshape(3, -1)
    if np.any(edges == 0) or np.any(edges >= size):
        raise ValueError("Invalid compound label")
    for a, b, c in edges.T.tolist():
        merge[a].append((b, c))
    n = 0
    rows = []
    tails = []
    for word in range(1, size):
        rows.append(f"0 0 {word} {word}\n")
        for target in labels.get(word, ()):
            rows.append(f"0 0 {word} {target} 1\n")
        if word in merge:
            n += 1
            rows.append(f"0 {n} {word} 0 1\n")
            for right, target in merge[word]:
                tails.append(f"{n} 0 {right} {target}\n")
    rows.extend(tails)
    rows.append("0\n")
    subprocess.run([fstcompile, "-", output], input="".join(rows), text=True, check=True)


def restore(core, output, costs, data, bin_dir):
    """Reconstruct the grammar and its pronunciation transducer in the same cache."""
    if len(data) < HEADER.size:
        raise ValueError("Truncated CTX4 header")
    version, digest, pairs_size, triples_size, aliases_size = HEADER.unpack_from(data)
    rank, _, _ = rank_words(core, costs)
    if version != b"CTX4" or hashlib.sha256(rank.tobytes()).digest() != digest:
        raise ValueError("Mismatched context seed")
    p = HEADER.size + pairs_size
    q = p + triples_size
    r = q + aliases_size
    if not HEADER.size < p < q < r < len(data):
        raise ValueError("Truncated CTX4 payload")
    pairs = _decode_pairs(data[HEADER.size : p], rank, len(core[2]))
    head, tail, addr = small_context._pair_blocks(core, costs, pairs)
    del pairs
    triples = _decode_trigrams(lzma.decompress(data[p:q]), rank, len(costs))
    extra = _trigram_block(head, tail, addr, triples)
    fstcompile = Path(bin_dir) / "fstcompile" if bin_dir is not None else "fstcompile"
    with TemporaryDirectory(dir=output.parent) as tmp:
        aliases = Path(tmp) / "aliases.fst"
        _compile_graph(data[q:r], len(rank), aliases, fstcompile, data[r:])
        small_context._write(output, core[0], addr, head, extra, tail)
        aliases.replace(output.parent / "aliases.fst")
