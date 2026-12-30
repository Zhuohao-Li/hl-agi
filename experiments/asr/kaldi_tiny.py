"""Small English class fallback for lattice arc calibration."""

import hashlib
import lzma
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np


class Tiny:
    def __init__(self, grammar, neighbors, words):
        fmt = struct.Struct("<4s32sIBBBB")
        if len(grammar) < fmt.size:
            raise ValueError("Truncated English grammar")
        magic, digest, n, k, q, bw, flag = fmt.unpack_from(grammar)
        labels = Path(words).read_bytes()
        if (
            magic not in (b"TC01", b"TC02")
            or hashlib.sha256(labels).digest() != digest
            or n != len(labels.splitlines())
            or k != 160
            or (flag != 3 and (magic != b"TC02" or flag != 7))
            or not q
            or not bw
        ):
            raise ValueError("Wrong English grammar or word file")
        self.common = bool(flag & 4)
        raw = lzma.decompress(grammar[fmt.size :])
        if len(raw) != 2 * n + k * k + k**3:
            raise ValueError("Malformed English grammar")
        self.group = np.frombuffer(raw, "u1", n)
        raw = np.frombuffer(raw, "i1", offset=n).astype("f4")
        self.unigram = raw[:n] / 4
        self.pair = raw[n : n + k * k].reshape(k, k) / bw
        self.triple = raw[n + k * k :].reshape(k, k, k) / q
        if magic == b"TC02":
            if neighbors[:32] != hashlib.sha256(grammar).digest():
                raise ValueError("Mismatched English class and neighbor tables")
            neighbors = neighbors[32:]
        raw = lzma.decompress(neighbors)
        m = len(raw) // (4 + 2 * k)
        ids = np.frombuffer(raw, "<u4", m)
        if (
            not m
            or len(raw) != m * (4 + 2 * k)
            or ids.min() == 0
            or ids.max() >= n
            or len(np.unique(ids)) != m
            or self.group.max() >= k
        ):
            raise ValueError("Invalid English grammar classes")
        self.rank = np.zeros(n, "i4")
        self.rank[ids] = 1 + np.arange(m)
        self.left, self.right = np.pad(
            np.frombuffer(raw, "i1", offset=4 * m).reshape(2, m, k), ((0, 0), (1, 0), (0, 0))
        )

    def wrap(self, lm):
        bos, eos, context = lm
        group, rank = self.group, self.rank

        @lru_cache(65536)
        def smoothed(seq):
            lp, un, bi, tri, bo = context(seq)
            a, b = seq[-2:]
            u, v = group[a], group[b]
            cls = float(self.unigram[b] + self.pair[u, v])
            if len(seq) >= 3:
                cls += float(self.triple[group[seq[-3]], u, v])
            special = int(self.left[rank[b], u]) + int(self.right[rank[a], v])
            # After the longest explicit match, the remaining penalties sum to bo.
            # Quarter-nat costs make matching by score deterministic even on ties.
            coeff = 0.75 if lp == un + bo else 0.15 if lp == bi + bo else 0.0375
            score = 0.9 * (lp + coeff * (cls - lp + 0.5 * bo) + special / 8)
            # When both words are common, an unseen pair is stronger evidence
            # than the class average. Keep a fraction of the backoff cost.
            if self.common and lp == un + bo and rank[a] and rank[b]:
                score += bo / 8
            return score, un, bi, tri, bo, lp - score

        return bos, eos, smoothed
