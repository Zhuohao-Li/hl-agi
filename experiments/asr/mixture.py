"""Diagonal Gaussian mixtures for a left-to-right phone HMM."""

import struct

import numpy as np

from .align import align

_HEADER = struct.Struct("<HHH")  # components, states (including silence), features


class Mixture:
    """Soft EM within each state, best-component costs for Viterbi decoding."""

    def __init__(self, mean, variance, weight):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.variance = np.asarray(variance, dtype=np.float32)
        self.weight = np.asarray(weight, dtype=np.float32)
        if (
            self.mean.ndim != 3
            or min(self.mean.shape) == 0
            or self.variance.shape != self.mean.shape
            or self.weight.shape != self.mean.shape[:2]
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.variance).all()
            or not (self.variance > 0).all()
            or not (self.weight > 0).all()
            or not np.allclose(self.weight.sum(axis=0), 1)
        ):
            raise ValueError("Invalid mixture parameters")
        self.k, self.s, self.d = self.mean.shape
        m, v = self.mean, self.variance
        # One matrix product evaluates the quadratic and linear terms together.
        self.linear = np.concatenate([0.5 / v, -m / v], axis=-1)
        self.offset = 0.5 * np.sum(m * m / v + np.log(v), axis=-1) - np.log(self.weight)

    @classmethod
    def from_single(cls, base):
        return cls(base.mean[None], base.variance[None], np.ones((1, len(base.mean)), dtype="f"))

    def emissions(self, x, ids=None):
        """Return frame-by-state negative log costs up to a shared constant."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.d or not np.isfinite(x).all():
            raise ValueError("Invalid speech features")
        params = self.linear if ids is None else self.linear[:, ids]
        bias = self.offset if ids is None else self.offset[:, ids]
        xx = np.column_stack((x * x, x))
        costs = np.dot(xx, params.reshape(-1, 2 * self.d).T).reshape(len(x), *bias.shape)
        costs += bias
        return costs.min(axis=1)

    __call__ = emissions

    def labels(self, examples):
        """Concatenate forced alignments, scoring only states in each transcript."""
        out = []
        for x, path in examples:
            # Always reserve column 0 for optional silence, even if absent.
            ids, sub = np.unique(np.r_[0, path], return_inverse=True)
            if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= self.s:
                raise ValueError("Invalid transcript state")
            out.append(ids[align(self(x, ids), sub[1:])])
        return np.concatenate(out).astype(np.int32, copy=False)

    def fit(self, x, labels, split=False, steps=1, pseudo=8):
        """Return a fresh model after EM updates on frames grouped by state."""
        x = np.asarray(x, dtype=np.float32)
        labels = np.asarray(labels)
        if x.ndim != 2 or x.shape[1] != self.d or not len(x) or steps < 1 or pseudo <= 0:
            raise ValueError("Expected training frames, positive EM steps and pseudocount")
        if (
            labels.shape != (len(x),)
            or labels.dtype.kind not in "iu"
            or labels.min() < 0
            or labels.max() >= self.s
        ):
            raise ValueError("Expected one valid state label per frame")
        order = np.argsort(labels, kind="stable")
        cuts = np.cumsum(np.bincount(labels.astype(np.intp, copy=False), minlength=self.s))
        k = self.k * (2 if split else 1)
        means = np.zeros((k, self.s, self.d), dtype="f")
        variances = np.ones_like(means)
        weights = np.full((k, self.s), 1 / k, dtype="f")
        rng = np.random.default_rng(123)
        for s, (lo, hi) in enumerate(zip(np.r_[0, cuts[:-1]], cuts, strict=True)):
            if lo == hi:
                continue
            a = x[order[lo:hi]]
            m, v, w = self.mean[:, s], self.variance[:, s], self.weight[:, s]
            if split:
                # Perturb each component symmetrically in units of its own std.
                diff = rng.choice([-0.12, 0.12], size=m.shape).astype("f") * np.sqrt(v)
                m = np.vstack([m + diff, m - diff])
                v = np.vstack([v, v])
                w = np.tile(w / 2, 2)
            b = a * a
            # Shrink poorly supported components toward the whole state's moments.
            prior_mean, prior_sq = a.mean(0), b.mean(0)
            for _ in range(steps):
                score = 0.5 * np.dot(b, (1 / v).T) - np.dot(a, (m / v).T)
                score += 0.5 * np.sum(m * m / v + np.log(v), axis=1) - np.log(w)
                resp = np.exp(score.min(1, keepdims=True) - score)
                resp /= resp.sum(1, keepdims=True)
                count = resp.sum(axis=0, dtype=np.float64).astype("f")
                den = count[:, None] + pseudo
                m = (np.dot(resp.T, a) + pseudo * prior_mean) / den
                v = np.maximum(0.1, (np.dot(resp.T, b) + pseudo * prior_sq) / den - m * m)
                w = (count + 1) / (len(a) + k)
            means[:, s], variances[:, s], weights[:, s] = m, v, w
        return Mixture(means, variances, weights)

    def dump(self) -> bytes:
        """Store one byte per mean, log variance and negative log weight."""
        mean = np.rint(self.mean * 32).clip(-127, 127).astype(np.int8)
        var = np.rint(np.log(self.variance) * 48).clip(-127, 127).astype(np.int8)
        weight = np.rint(-np.log(self.weight) * 30).clip(0, 255).astype(np.uint8)
        return (
            _HEADER.pack(self.k, self.s, self.d) + mean.tobytes() + var.tobytes() + weight.tobytes()
        )

    @classmethod
    def load(cls, data: bytes):
        if len(data) < _HEADER.size:
            raise ValueError("Missing mixture header")
        k, s, d = _HEADER.unpack_from(data)
        if min(k, s, d) == 0 or len(data) != _HEADER.size + k * s * (2 * d + 1):
            raise ValueError("Invalid mixture dimensions or length")
        raw = np.frombuffer(data, dtype=np.int8, offset=_HEADER.size)
        m, v = raw[: 2 * k * s * d].reshape(2, k, s, d).astype("f")
        w = raw[-k * s :].view(np.uint8).reshape(k, s).astype("f")
        prob = np.exp(-w / 30)
        return cls(m / 32, np.exp(v / 48), prob / prob.sum(axis=0))

    def quantized(self):
        return self.load(self.dump())
