"""Support rare English alternatives with a class trigram grammar.

Use the original Kaldi word IDs, after reversing any fusion remapping.
For each alternative, score only that word and up to three successors.
All comparisons share the original best transcript as context.
"""

import hashlib
import lzma
import math
import re
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

MAGIC = b"SYN1"
HEADER = struct.Struct("<4s32sIIII")
PREVIOUS = struct.Struct("<4s32sHH")


def encode(wordfile, classes, logprior, pair, residual):
    n = len(classes)
    k = len(pair)
    if (
        not 0 < k <= 256
        or len(logprior) != n
        or pair.shape != (k, k)
        or residual.shape != (k, k, k)
    ):
        raise ValueError("Inconsistent class grammar")
    data = Path(wordfile).read_bytes()
    ids = {word: int(idx) for word, idx in map(bytes.split, data.splitlines())}
    if (
        len(ids) != n
        or set(ids.values()) != set(range(n))
        or classes.min() < 0
        or classes.max() >= k
    ):
        raise ValueError("Incompatible class map")
    header = HEADER.pack(MAGIC, hashlib.sha256(data).digest(), n, k, ids[b"<s>"], ids[b"</s>"])
    raw = classes.astype("u1").tobytes()
    for scores in (logprior, pair, residual):
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite grammar scores")
        raw += np.rint(scores * 8).clip(-128, 127).astype("i1").tobytes()
    return header + lzma.compress(raw)


def parse_bins(line, remap=None):
    """Parse a single lattice-mbr-decode posterior record."""
    bins = []
    for part in re.findall(r"\[([^]]*)\]", line):
        vals = part.split()
        row = []
        for token, posterior in zip(vals[::2], vals[1::2], strict=True):
            token = int(token)
            posterior = float(posterior)
            if token < 0 or not 0 <= posterior <= 1:
                raise ValueError("Invalid word posterior")
            row.append((remap[token] if remap is not None else token, posterior))
        if not row:
            raise ValueError("Empty posterior bin")
        bins.append(row)
    return line.split()[0], bins


class Previous:
    """Log support for the class before a frequent word, beyond class bigrams."""

    def __init__(self, payload, digest, group, k):
        if len(payload) < PREVIOUS.size:
            raise ValueError("Truncated predecessor table")
        magic, key, rows, width = PREVIOUS.unpack_from(payload)
        if (
            magic != b"PRE1"
            or hashlib.sha256(digest + group.tobytes()).digest() != key
            or width != k
            or not 0 < rows < len(group)
        ):
            raise ValueError("Mismatched predecessor vocabulary or classes")
        raw = lzma.decompress(payload[PREVIOUS.size :])
        if len(raw) != rows * (k + 4):
            raise ValueError("Invalid predecessor table size")
        ids = np.frombuffer(raw, "<u4", rows)
        if not ids.min() or ids.max() >= len(group) or len(np.unique(ids)) != rows:
            raise ValueError("Invalid predecessor table word IDs")
        self.rank = np.zeros(len(group), "u2")
        self.rank[ids] = np.arange(1, rows + 1)
        self.table = np.zeros((rows + 1, k), "i1")
        self.table[1:] = np.frombuffer(raw, "i1", offset=rows * 4).reshape(rows, k)
        self.group = group

    def score(self, left, word, right):
        # A substitution also changes the predecessor of the following word.
        a = int(self.table[self.rank[word], self.group[left]])
        b = int(self.table[self.rank[right], self.group[word]])
        return (a + b) / 4


class Syntax:
    """A quantized class grammar sharing kaldi_calibration._lm's four-gram."""

    def __init__(self, payload, wordfile, lm, *, topic=None, previous=None):
        magic, digest, n, k, self.bos, self.eos = HEADER.unpack_from(payload)
        if (
            magic != MAGIC
            or not 0 < k <= 256
            or hashlib.sha256(Path(wordfile).read_bytes()).digest() != digest
        ):
            raise ValueError("Mismatched class grammar and vocabulary")
        raw = lzma.decompress(payload[HEADER.size :])
        self.group = np.frombuffer(raw, "u1", n)
        if len(raw) != n + n + k * k + k**3 or self.group.max() >= k:
            raise ValueError("Invalid grammar table")
        data = np.frombuffer(raw, "i1", offset=n).astype("f4") / 8
        self.prior = data[:n]
        self.pair = data[n : n + k * k].reshape(k, k)
        self.residual = data[n + k * k :].reshape(k, k, k)
        bos, eos, self.context = lm
        if (bos, eos) != (self.bos, self.eos):
            raise ValueError("Mismatched Kaldi four-gram")
        self.previous = None if previous is None else Previous(previous, digest, self.group, k)
        self.vectors = None
        if topic is not None:
            if not topic.startswith(b"LSA1" + digest):
                raise ValueError("Mismatched topic vocabulary")
            data = lzma.decompress(topic[36:])
            if len(data) != n * 16:
                raise ValueError("Invalid topic table")
            self.vectors = np.frombuffer(data, "i1").reshape(n, 16)

    def _topic(self, original, pos, word):
        # Score distinct content words 2–12 positions away. Exclude the
        # candidate itself so repetition cannot reinforce a spelling error.
        around = set(original[max(0, pos - 12) : max(0, pos - 1)] + original[pos + 2 : pos + 13])
        around.discard(word)
        if not around:
            return 0.0
        context = self.vectors[list(around)].sum(axis=0, dtype=np.int32)
        return float(context @ self.vectors[word]) / (64 * 64)

    def correction(self, seq):
        # Log gain from adding 1/e of the class prediction to the
        # four-gram probability. This mainly helps low-probability words.
        score = self.context(seq)[0]
        a, b = self.group[seq[-2]], self.group[seq[-1]]
        upper = float(self.prior[seq[-1]] + self.pair[a, b]) - 1.0
        if len(seq) >= 3:
            upper += float(self.residual[self.group[seq[-3]], a, b])
        return math.log1p(math.exp(upper - score))

    def rerank(self, path, words, labels, *, capture=None):
        """Check that each posterior record belongs to this exact decoding pass."""
        result = {}
        with path.open() as f:
            for line in f:
                key, bins = parse_bins(line)
                if key in result or key not in labels:
                    raise ValueError("Unexpected posterior key")
                if [words[row[0][0]] for row in bins if row[0][0]] != labels[key]:
                    raise ValueError("Posterior leaders disagree with decoded words")
                result[key] = [words[w] for w in self.apply(bins)]
                if capture is not None:
                    # A rapid utterance gets a second decision, superseding its SAT-only bins.
                    capture[key] = bins
        if result.keys() != labels.keys():
            raise ValueError("Incomplete posterior records")
        return result

    def apply(self, bins):
        # Cache belongs to the current utterance only.
        adjust = lru_cache(maxsize=4096)(self.correction)
        original = tuple(row[0][0] for row in bins if row[0][0])
        seq = (self.bos, *original, self.eos)

        def value(i, w):
            x = seq[:i] + (w,) + seq[i + 1 :]
            score = sum(adjust(x[max(0, j - 3) : j + 1]) for j in range(i, min(i + 4, len(x))))
            if self.vectors is not None:
                score += self._topic(original, i - 1, w)
            if self.previous is not None:
                score += self.previous.score(seq[i - 1], w, seq[i + 1])
            return score

        out = []
        for row in bins:
            leader, p = row[0]
            if not leader:
                continue
            i = len(out) + 1
            best = leader
            old = None
            margin = 0.0
            for w, post in row[1:]:
                if not w or post <= 0 or post < p * math.exp(-3.2):
                    continue
                if old is None:
                    old = value(i, leader)
                score = math.log(post / p) + 0.25 * (value(i, w) - old)
                if score > margin:
                    margin, best = score, w
            out.append(best)
        return out
