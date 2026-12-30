"""Estimate the English class fallback from existing English training assets only."""

import gzip
import math
import struct
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from experiments.asr.kaldi_syntax import encode


def _inputs(archive, ids, temp_dir=None):
    # The unpruned two-word section supplies grammatical context features.
    # Keep only integer word pairs and one score on temporary storage.
    bow = np.zeros(len(ids), "f8")
    fanout = np.zeros(len(ids), "i8")
    vocabulary = {w.upper().encode(): i for w, i in ids.items()}
    record = struct.Struct("<IIf").pack
    log10 = math.log(10.0)
    with TemporaryFile(dir=temp_dir) as tmp, gzip.open(archive) as f:
        for row in f:
            if row.startswith(b"\\1-grams:"):
                break
        for row in f:
            if row.startswith(b"\\2-grams:"):
                break
            if not row.strip():
                continue
            _, key, *value = row.split()
            i = vocabulary.get(key.upper())
            if i is not None and value:
                bow[i] = np.float32(float(value[0]) * log10)
        for row in f:
            if row.startswith(b"\\3-grams:"):
                break
            if not row.strip():
                continue
            lp, a, b, *_ = row.split()
            i = vocabulary.get(a.upper())
            if i is None:
                continue
            fanout[i] += 1
            j = vocabulary.get(b.upper())
            if j is not None:
                tmp.write(record(i, j, float(lp) * log10))
        else:
            raise ValueError("Incomplete ARPA bigram section")
        # Absolute discounting leaves backoff mass roughly proportional to
        # distinct successors divided by the history frequency.
        count = np.maximum(1, fanout) * np.exp(-bow)
        count[ids["</s>"]] = count[ids["<s>"]]
        tmp.seek(0)

        def batches():
            while len(batch := np.fromfile(tmp, dtype="<i4,<i4,<f4", count=2000000)):
                yield batch

        return count, _contexts(count, batches())


def _contexts(count, batches, top=128):
    rank = np.full(len(count), -1, "i4")
    rank[count.argsort()[::-1][:top]] = np.arange(top)
    out = np.zeros((len(count), top * 2), "f4")
    for rows in batches:
        left, right = rows["f0"], rows["f1"]
        mass = count[left] * np.exp(rows["f2"])
        x, y = rank[left], rank[right]
        before, after = x >= 0, y >= 0
        out[right[before], x[before]] = mass[before]
        out[left[after], top + y[after]] = mass[after]
    return out


def _similarity(a, b):
    # Accelerate can set a floating-point flag for finite products.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        result = a @ b
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite class similarity")
    return result


def _seed(x, weights, k):
    rng = np.random.default_rng(43)
    centers = []
    nearest = np.full(len(x), -np.inf, "f4")
    i = 0
    for _ in range(k):
        centers.append(x[i])
        nearest = np.maximum(nearest, _similarity(x, x[i]))
        distance = np.maximum(0, 2 - np.sqrt(2) * nearest) * weights
        i = rng.choice(len(x), p=distance / distance.sum())
    return np.array(centers) / np.sqrt(np.float32(2))


def _classes(x, count, bos, eos):
    # Each word is represented by the distributions of its frequent left
    # and right neighbors. Square roots give a Hellinger geometry.
    for side in np.split(x, 2, axis=1):
        marginal = side.sum(axis=0, dtype="f8")
        side += 3 * (marginal / marginal.sum())
        side /= side.sum(axis=1, keepdims=True)
    x = np.sqrt(x)
    # Keep the most frequent function words separate. Learn the remaining
    # 88 classes by weighted spherical k-means, then assign the long tail.
    popular = np.argsort(-count)
    singleton = [bos, eos] + [i for i in popular if i not in (bos, eos)][:70]
    fit = popular[~np.isin(popular, singleton)][:50000]
    y = x[fit]
    weight = (count[fit] ** 0.25).astype("f4")
    centers = _seed(y, weight, 88)
    old = None
    for _ in range(22):
        label = np.argmax(_similarity(y, centers.T), axis=1).astype("i4")
        if np.array_equal(label, old):
            break
        old = label
        sums = np.zeros_like(centers)
        np.add.at(sums, label, weight[:, None] * y)
        centers = sums / np.linalg.norm(sums, axis=1, keepdims=True).clip(min=0.01)
    group = np.argmax(_similarity(x, centers.T), axis=1) + len(singleton)
    group[singleton] = np.arange(len(singleton))
    if len(np.unique(group)) != 160:
        raise ValueError("Empty word class")
    return group.astype("i4")


def _grammar(ids, group, texts):
    # Count each training utterance separately, with sentence boundaries.
    k = int(group.max()) + 1
    sentences = [
        group[[ids["<s>"], *(ids.get(w, ids["<unk>"]) for w in t.lower().split()), ids["</s>"]]]
        for t in texts
    ]
    w = np.concatenate(sentences)
    start = np.zeros(len(w), "i4")
    start[np.cumsum([len(row) for row in sentences])[:-1]] = 1
    sentence = start.cumsum()
    pairs = (w[:-1] * k + w[1:])[sentence[:-1] == sentence[1:]]
    triples = ((w[:-2] * k + w[1:-1]) * k + w[2:])[sentence[:-2] == sentence[2:]]
    bi = np.bincount(pairs, minlength=k * k).reshape(k, k)
    tri = np.bincount(triples, minlength=k**3).reshape(k, k, k)
    # A conditional class score is a residual relative to a class unigram.
    prior = bi.sum(axis=0) + 1.0
    prior /= prior.sum()
    pair = (bi + 100 * prior) / (bi.sum(axis=1, keepdims=True) + 100)
    three = (tri + 50 * pair) / (tri.sum(axis=2, keepdims=True) + 50)
    return np.log(pair / prior), np.log(three / pair)


def build(archive, wordfile, texts, *, temp_dir=None):
    """Use the original ARPA, expanded Kaldi vocabulary and training transcripts."""
    ids = {w: int(idx) for w, idx in map(str.split, Path(wordfile).read_text().splitlines())}
    count, x = _inputs(archive, ids, temp_dir)
    group = _classes(x, count, ids["<s>"], ids["</s>"])
    pair, tri = _grammar(ids, group, texts)
    return encode(wordfile, group, np.log(count / count.sum()), pair, tri)
