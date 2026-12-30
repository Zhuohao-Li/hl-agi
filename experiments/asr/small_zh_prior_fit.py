"""Prepare low-rate Mandarin rescoring seeds from the two pinned training corpora."""

from pathlib import Path

import numpy as np

from . import kaldi_charlm as lm
from . import kaldi_news, small_zh
from . import small_zh_prior as prior


def estimate(full, vocab):
    """Score full-model transitions by positive log gain over their suffixes."""
    base = len(vocab)
    prev, c1 = full[0]
    p = c1 / c1.sum()
    stats = [(prev, p.astype("f4"), None)]
    for n, (keys, c) in enumerate(full[1:], 1):
        hist = keys // base
        starts = np.r_[0, np.flatnonzero(hist[1:] != hist[:-1]) + 1]
        degree = np.diff(np.r_[starts, len(hist)])
        total = np.add.reduceat(c, starts)
        del hist
        d = lm._discount(c)
        backoff = (np.add.reduceat(d, starts) / total).astype("f4")
        direct = ((c - d) / np.repeat(total, degree)).astype("f4")
        del d, total
        nxt = np.empty(len(keys), "f4")
        gain = np.empty(len(keys), "f4")
        scaled = np.repeat(backoff, degree)
        for start in range(0, len(keys), 262144):
            sl = slice(start, start + 262144)
            low = p[prev.searchsorted(keys[sl] % (base**n))]
            nxt[sl] = direct[sl] + scaled[sl] * low
            gain[sl] = np.maximum(0, np.log2(nxt[sl] / low)) * c[sl]
        del scaled, backoff, degree
        stats.append((keys, direct, gain))
        p, prev = nxt, keys
    return stats


def select(stats, speech, vocab, thresholds=(2, 14, 35)):
    """Keep the speech graph exactly representable and close both n-gram ends."""
    base = len(vocab)
    keep = [stats[0][0]]
    for (keys, _, g), t in zip(stats[1:], thresholds, strict=True):
        keep.append(keys[g > t])
    if not len(keep[3]):
        raise ValueError("No 4-grams survived")
    keep[2] = np.union1d(keep[2], speech[2][0])
    for i in (2, 1):
        keep[i] = np.union1d(
            keep[i], np.union1d(keep[i + 1] // base, keep[i + 1] % (base ** (i + 1)))
        )
    probs = []
    tables = []
    for (keys, p, _), subset in zip(stats, keep, strict=True):
        ids = keys.searchsorted(subset)
        if np.any(ids >= len(keys)) or not np.array_equal(keys[ids], subset):
            raise ValueError("Not all active keys are represented")
        probs.append(p[ids])
        tables.append((subset, np.zeros(len(ids), "i8")))
    return tables, probs


def pack(root, output):
    """Build the two deployment seeds. No external vocabulary or acoustic data."""
    root, output = Path(root), Path(output)
    for name in (small_zh.NAME, small_zh.PRIOR, small_zh.STRIDE):
        if (output / name).exists():
            raise FileExistsError(output / name)
    vocab = lm._vocabulary(root)
    for year in kaldi_news.SOURCES:
        path = kaldi_news.DIRECTORY / f"news.{year}.zh.shuffled.deduped.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
    full = estimate(lm._counts(kaldi_news._corpus(kaldi_news.DIRECTORY), vocab), vocab)
    speech = lm._counts(kaldi_news._corpus(kaldi_news.DIRECTORY, news_stride=0), vocab)
    tables, probs = select(full, speech, vocab)
    header = small_zh.MAGIC + bytes.fromhex(lm._digest(root / lm.WORDS))
    data = header + small_zh._encode(tables, vocab)
    side = prior.encode(data, probs)
    output.mkdir(parents=True, exist_ok=True)
    with (output / small_zh.NAME).open("xb") as f:
        f.write(data)
    with (output / small_zh.PRIOR).open("xb") as f:
        f.write(side)
    return len(data) + len(side)
