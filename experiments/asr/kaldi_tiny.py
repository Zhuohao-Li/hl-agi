"""Small English class fallback for lattice arc calibration."""

import hashlib
import lzma
import math
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

from .kaldi_syntax import Syntax


class Tiny:
    def __init__(self, grammar, neighbors, words):
        fmt = struct.Struct("<4s32sIBBBB")
        if len(grammar) < fmt.size:
            raise ValueError("Truncated English grammar")
        magic, digest, n, k, q, bw, flag = fmt.unpack_from(grammar)
        labels = words if isinstance(words, bytes) else Path(words).read_bytes()
        if (
            magic not in (b"TC01", b"TC02", b"TC03")
            or hashlib.sha256(labels).digest() != digest
            or n != len(labels.splitlines())
            or k != 160
            or (flag != 3 and (magic == b"TC01" or flag not in (7, 15)))
            or not q
            or not bw
        ):
            raise ValueError("Wrong English grammar or word file")
        self.common = bool(flag & 4)
        self.tuned = bool(flag & 8)
        raw = lzma.decompress(grammar[fmt.size :])
        if magic == b"TC03":
            start = 2 * n + k * k
            mask = np.unpackbits(np.frombuffer(raw, "u1", k**3 // 8, start)).astype(bool)
            values = raw[start + k**3 // 8 :]
            if len(values) != int(mask.sum()) or b"\0" in values:
                raise ValueError("Invalid English class mask")
            cube = np.zeros(k**3, "u1")
            cube[mask] = np.frombuffer(values, "u1")
            raw = raw[:start] + cube.tobytes()
        if len(raw) != 2 * n + k * k + k**3:
            raise ValueError("Malformed English grammar")
        self.group = np.frombuffer(raw, "u1", n)
        raw = np.frombuffer(raw, "i1", offset=n).astype("f4")
        self.unigram = raw[:n] / 4
        self.pair = raw[n : n + k * k].reshape(k, k) / bw
        self.triple = raw[n + k * k :].reshape(k, k, k) / q
        self.binding = None
        if magic != b"TC01":
            self.binding = hashlib.sha256(grammar).digest()
            if neighbors[:32] != self.binding:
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
            extra = float(self.triple[group[seq[-3]], u, v]) if len(seq) >= 3 else 0.0
            cls += extra
            left, right = int(self.left[rank[b], u]), int(self.right[rank[a], v])
            special = left + right
            if self.tuned:
                # Frozen 100h SAT candidates, speaker-disjoint train-clean-360 calibration.
                first = lp == un + bo
                coeff = 0.841 if first else 0.243 if lp == bi + bo else 0.119
                score = 0.9 * (lp + coeff * (cls - lp + 0.5 * bo))
                score += 0.205 * extra + 1.47 * special / 8
                if first:
                    score -= 0.096
                    if rank[a] and rank[b]:
                        score += 0.311 + 0.159 * bo
                return score, un, bi, tri, bo, lp - score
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


class Topic:
    """Use distant word associations after MBR, without repeating arc corrections."""

    # Share the posterior reader, leader checks and capture format.
    rerank = Syntax.rerank

    def __init__(self, payload, tiny):
        if tiny.binding is None or payload[:36] != b"TT01" + tiny.binding:
            raise ValueError("Mismatched English class and topic tables")
        raw = lzma.decompress(payload[36:])
        if len(raw) != len(tiny.group) * 4:
            raise ValueError("Malformed English topic table")
        # Arithmetic right shifts sign-extend each four-bit coefficient.
        x = np.frombuffer(raw, "i1").reshape(-1, 4)
        self.vectors = np.stack(((x << 4) >> 4, x >> 4), axis=-1).reshape(-1, 8)
        if np.any(self.vectors == -8):
            raise ValueError("Invalid English topic coefficient")
        self.vectors *= 18

    def _support(self, w, context, total):
        v = self.vectors[w]
        other = total - v if w in context else total
        return float(other @ v) / (4 * 64 * 64)

    def apply(self, bins):
        rows = [row for row in bins if row[0][0]]
        original = tuple(row[0][0] for row in rows)
        result = list(original)
        for i, row in enumerate(rows):
            top, prior = row[0]
            if len(row) < 2 or prior <= 0:
                continue
            # The four-gram already sees the three nearest words on each side.
            context = set(original[max(0, i - 12) : max(0, i - 3)] + original[i + 4 : i + 13])
            if not context:
                continue
            total = self.vectors[list(context)].sum(0, dtype=np.int32)
            limit = prior * math.exp(-3.2)
            best = self._support(top, context, total)
            for w, prob in row[1:]:
                if w and prob > 0 and prob >= limit:
                    value = math.log(prob / prior) + self._support(w, context, total)
                    if value > best:
                        best, result[i] = value, w
        return result
