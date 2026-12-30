"""Estimate the class of the preceding word using OpenSLR 11 only."""

import hashlib
import lzma
from pathlib import Path

import numpy as np

from . import kaldi_syntax


def _counts(path, rank, group, k, limit, block=1 << 20):
    # Zero IDs in kaldi_topic_fit.cpp mark sentence boundaries. Carry just
    # the previous ID across chunks; never remove an interior unknown word.
    classes = np.asarray(group, dtype="i4")
    words = np.zeros((limit, k), "i8")
    pairs = np.zeros((k, k), "i8")
    last = 0
    with Path(path).open("rb") as f:
        while len(ids := np.fromfile(f, "i4", block)):
            if ids.min() < 0 or ids.max() >= len(classes):
                raise ValueError("Invalid training token")
            previous = np.empty_like(ids)
            previous[0] = last
            previous[1:] = ids[:-1]
            last = ids[-1]
            valid = (previous != 0) & (ids != 0)
            before = classes[previous[valid]]
            current = ids[valid]
            labels = classes[current] * k + before
            pairs += np.bincount(labels, minlength=k * k).reshape(k, k)
            positions = rank[current]
            keep = positions < limit
            rows = positions[keep] * k + before[keep]
            words += np.bincount(rows, minlength=k * limit).reshape(limit, k)
    return pairs, words


def _encode(pairs, words, rank, group, digest):
    # Each word's previous class distribution shrinks towards its class's
    # distribution. The log ratio contributes only the word-specific residual.
    n, k = words.shape
    order = np.argsort(rank)[:n]
    marginal = pairs.sum(axis=0) + 1.0
    marginal /= marginal.sum()
    model = (pairs + 50 * marginal) / (pairs.sum(axis=1, keepdims=True) + 50)
    prior = model[group[order]]
    score = np.log((words + 10000 * prior) / (words.sum(axis=1, keepdims=True) + 10000) / prior)
    score[:, :2] = 0  # sentence boundaries are not observed in this corpus
    values = np.rint(score * 4).clip(-127, 127).astype("i1")
    key = hashlib.sha256(digest + group.tobytes()).digest()
    header = kaldi_syntax.PREVIOUS.pack(b"PRE1", key, n, k)
    raw = order.astype("<u4").tobytes() + values.tobytes()
    return header + lzma.compress(raw, preset=3)


def from_tokens(tokens, rank, syntax, wordfile):
    """Reuse temporary tokens and ranks during the topic-table build."""
    magic, digest, n, k, bos, eos = kaldi_syntax.HEADER.unpack_from(syntax)
    if (
        magic != kaldi_syntax.MAGIC
        or len(rank) != n
        or n <= 4096
        or not np.array_equal(np.sort(rank), np.arange(n))
        or rank[0] < 4096
        or hashlib.sha256(Path(wordfile).read_bytes()).digest() != digest
    ):
        raise ValueError("Mismatched class grammar and vocabulary")
    raw = lzma.decompress(syntax[kaldi_syntax.HEADER.size :])
    group = np.frombuffer(raw, "u1", n)
    if group.max() >= k or (group[bos], group[eos]) != (0, 1):
        raise ValueError("Mismatched class labels")
    pairs, words = _counts(tokens, rank, group, k, 4096)
    return _encode(pairs, words, rank, group, digest)
