"""Build CTX4 from a training four-gram and the current restored English core.

This module is used only at package build time. It shares one pass over the
training grammar for the rare bigrams, trigrams, pronunciations and compounds.
"""

import bz2
import gzip
import hashlib
import lzma
import math
import struct
from collections import defaultdict
from tempfile import TemporaryFile

import numpy as np

from . import kaldi_variants, small_en, small_extended, small_lex


def _train(archive, words, start, compounds):
    ids = {k.lower().encode(): v for k, v in words.items()}
    sz = len(words)
    uni = np.full((sz, 2), np.nan, "f4")
    count = [0] * sz
    one = math.log(10)
    pair = struct.Struct("<IIff").pack
    tri = struct.Struct("<IIIfI").pack
    with gzip.open(archive) as f, TemporaryFile() as pairs, TemporaryFile() as triples:
        for line in f:
            if line.startswith(b"\\1-grams:"):
                break
        for line in f:
            if line.startswith(b"\\2-grams:"):
                break
            if len(line) < 3:
                continue
            p, w, *bow = line.lower().split()
            k = ids.get(w)
            if k is not None:
                uni[k] = float(p) * one, float(bow[0] if bow else 0) * one
        for line in f:
            if line.startswith(b"\\3-grams:"):
                break
            if len(line) < 3:
                continue
            fields = line.lower().split()
            a = ids.get(fields[1])
            if a is None:
                continue
            count[a] += 1
            b = ids.get(fields[2])
            if b is not None:
                bow = float(fields[3]) * one if len(fields) == 4 else 0.0
                pairs.write(pair(a, b, float(fields[0]) * one, bow))
        # OpenSLR groups all followers of the same history, even after filtering.
        h = k = -1
        pending = []
        total = 0
        for line in f:
            if line.startswith(b"\\4-grams:"):
                break
            if len(line) < 3:
                continue
            fields = line.lower().split()
            a, b, c = ids.get(fields[1]), ids.get(fields[2]), ids.get(fields[3])
            if a is None or b is None or c is None:
                continue
            if h != a or k != b:
                for w, p in pending:
                    triples.write(tri(h, k, w, p, total))
                h, k, total = a, b, 0
                pending.clear()
            total += 1
            if a >= start or b >= start or c >= start:
                pending.append((c, float(fields[0]) * one))
        for w, p in pending:
            triples.write(tri(h, k, w, p, total))
        count = np.log(np.maximum(1, np.asarray(count, dtype="f4"))) - uni[:, 1]
        triples.seek(0)
        rows = np.fromfile(triples, "<i4,<i4,<i4,<f4,<i4")
        a, b, c = rows["f0"], rows["f1"], rows["f2"]

        def key(x, y):
            return x.astype("i8") * sz + y

        query = np.r_[key(a, b), key(b, c)]
        query = np.r_[query, key(compounds[:, 0], compounds[:, 1])]
        keys, indices = np.unique(query, return_inverse=True)
        del query
        keys = np.r_[keys, np.iinfo("i8").max]
        match = np.full((len(keys), 2), np.nan, "f4")
        pairs.seek(0)
        chunks = []
        while len(part := np.fromfile(pairs, "<i4,<i4,<f4,<f4", 1 << 20)):
            src, dst = part["f0"], part["f1"]
            ix = key(src, dst)
            j = np.searchsorted(keys, ix)
            use = keys[j] == ix
            match[j[use], 0] = part["f2"][use]
            match[j[use], 1] = part["f3"][use]
            chunks.append(part[(src >= start) | (dst >= start)])
        suffix = match[indices[len(a) : 2 * len(a)], 0]
        backup = np.where(np.isfinite(suffix), suffix, uni[b, 1] + uni[c, 0])
        prefix = match[indices[: len(a)], 1]
        if not np.isfinite(prefix).all():
            raise ValueError("Missing trigram prefix")
        stats = count, np.concatenate(chunks), rows, prefix, backup
        return stats, match[indices[2 * len(a) :], 0]


def _select(score, n):
    if not 0 < n <= np.isfinite(score).sum():
        raise ValueError("Insufficient English neighbours")
    return np.argsort(-score, kind="stable")[:n]


def _encode_pairs(a, b, lp, rank):
    # Group by history so the labels have small gaps and similar scores cluster.
    counts = np.bincount(a, minlength=len(rank)).astype("<u4")
    order = np.lexsort((rank[b], a))
    label = rank[b[order]]
    delta = np.diff(label, prepend=0)
    begin = np.r_[True, np.diff(a[order]) != 0]
    delta[begin] = label[begin]
    cost = np.rint(-4 * lp[order]).clip(0, 127).astype("u1")
    return bz2.compress(
        counts.tobytes()
        + delta.astype("u1").tobytes()
        + (delta >> 8).astype("<u2").tobytes()
        + cost.tobytes()
    )


def _encode_trigrams(rare, rank, nwords):
    a, b, c, lp = rare
    start = len(rank) - nwords
    right = c >= start
    middle = (~right) & (b >= start)
    anchor = np.where(right, c, np.where(middle, b, a)) - start
    first = rank[np.where(right | middle, a, b)]
    second = rank[np.where(right, b, c)]
    order = np.lexsort((second, first, anchor))
    counts = np.bincount(anchor, minlength=nwords).astype("<u4")
    j = first[order]
    delta = np.diff(j, prepend=0)
    begin = np.r_[True, np.diff(anchor[order]) != 0]
    delta[begin] = j[begin]
    flags = (
        np.rint(-4 * lp).clip(0, 63).astype("u1")
        + (middle.astype("u1") << 6)
        + (right.astype("u1") << 7)
    )

    def split(v):
        return v.astype("u1").tobytes() + (v >> 8).astype("<u2").tobytes()

    return counts.tobytes() + split(delta) + split(second[order]) + flags[order].tobytes()


def _aliases(paths, readings, words, visits):
    # No evaluation utterances or frequencies are needed. The selected primary
    # pronunciations and alternate readings come from the two training lexicons.
    by_phone = defaultdict(list)
    for word, seq in paths.items():
        if not word.startswith("<"):
            by_phone[seq].append(words[word])
    labels = defaultdict(set)
    for word, seq in paths.items():
        dest = words[word]
        if not np.isfinite(visits[dest]):
            continue
        for alt in readings.get(word, ()):
            if alt != seq:
                for source in by_phone.get(alt, ()):
                    if not np.isfinite(visits[source]) or visits[dest] >= visits[source]:
                        labels[source].add(dest)
    pairs = [
        (source, target)
        for source in sorted(labels)
        for target in sorted(labels[source], key=lambda j: (-visits[j], j))[:3]
    ]
    return lzma.compress(np.asarray(pairs, dtype="<u4").reshape(-1, 2).T.copy().tobytes())


def _readings(lexicon, words, symbols, phones):
    """Read the same training lexicon and primary phone paths used by small_lex."""
    source = lexicon.read_bytes()
    if hashlib.sha256(source).hexdigest() != small_lex.SHA256:
        raise ValueError("Unexpected LibriSpeech dictionary checksum")
    names = {i: label.rsplit("_", 1)[0] for label, i in phones.items() if not label.startswith("#")}
    keys = sorted(words.keys() - {"<eps>", "<s>", "</s>", "#0"})
    paths = {
        word: " ".join(names[j] for j in seq if j in names)
        for word, seq in zip(keys, symbols.split(b"\0"), strict=True)
    }
    readings = kaldi_variants.readings(source.decode().splitlines(), set(names.values()))
    return paths, readings


def _compounds(paths, readings, words):
    """Require both spelling and exact concatenated phone sequence to agree."""
    variants = {w: set(readings.get(w, ())) | {seq} for w, seq in paths.items()}
    result = set()
    for word, forms in variants.items():
        if word.startswith("<") or len(word) < 4:
            continue
        for cut in range(1, len(word)):
            left, right = word[:cut], word[cut:]
            if left not in variants or right not in variants:
                continue
            if any(a + " " + b in forms for a in variants[left] for b in variants[right]):
                result.add((words[left], words[right], words[word]))
    return np.asarray(sorted(result), dtype="<i4").reshape(-1, 3)


def _dominant(compounds, visits, logprob):
    """Keep a merge if the single word is over ten times as common as the split."""
    left, _, combined = compounds.T
    split = np.where(np.isfinite(logprob), visits[left] + logprob, 0.0)
    keep = visits[combined] - split > np.log(10.0)
    return lzma.compress(compounds[keep].T.copy().tobytes())


def pack(archive, model, words, costs, symbols, phones, lexicon, *, amount, trigrams):
    """Derive all four parts from the actual seed, never a previous model's statistics."""
    core = small_en._read(model)
    if len(words) != len(core[2]) + len(costs):
        raise ValueError("Wrong expansion size")
    rank, uni, bo = small_extended.rank_words(core, costs)
    paths, readings = _readings(lexicon, words, symbols, phones)
    compounds = _compounds(paths, readings, words)
    stats, logprob = _train(archive, words, len(core[2]), compounds)
    aliases = _aliases(paths, readings, words, stats[0])
    merges = _dominant(compounds, stats[0], logprob)
    count, pairs, rows, prefix, backup = stats
    a, b, lp = pairs["f0"], pairs["f1"], pairs["f2"]
    gain = lp - uni[b] - bo[a]
    priority = count[a] + lp + np.log(np.maximum(gain, 1e-5))
    priority[(gain <= 0) | ~np.isfinite(priority)] = -np.inf
    keep = _select(priority, amount)
    a, b, lp = a[keep], b[keep], lp[keep]
    table = _encode_pairs(a, b, lp, rank)
    a, b, c, lp = rows["f0"], rows["f1"], rows["f2"], rows["f3"]
    # Discount-based history count and positive information gain. Use the
    # two more frequent words to reward contexts likely to occur again.
    power = np.log(rows["f4"].astype("f4")) - prefix
    priority = power + lp + np.log(np.maximum(lp - prefix - backup, 0.01))
    frequency = np.stack([count[a], count[b], count[c]], axis=1)
    priority += 0.15 * (frequency.sum(axis=1) - frequency.min(axis=1))
    keep = _select(priority, trigrams)
    tri = _encode_trigrams((a[keep], b[keep], c[keep], lp[keep]), rank, len(costs))

    tri = lzma.compress(tri, preset=2)
    header = small_extended.HEADER.pack(
        b"CTX4", hashlib.sha256(rank.tobytes()).digest(), len(table), len(tri), len(aliases)
    )
    return header + table + tri + aliases + merges
