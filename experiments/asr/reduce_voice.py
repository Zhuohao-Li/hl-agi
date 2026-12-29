"""Reduce a compact HLC voice's Gaussian mixtures without retraining."""

import argparse
import struct
import zlib
from operator import index
from pathlib import Path

import numpy as np

from .fourbit import pack, unpack
from .mixture import Mixture


def _merge(mean, variance, weight, components):
    """Greedily merge pairs for one state, retaining both diagonal moments."""
    m, v, w = (x.astype(float) for x in (mean, variance, weight))

    def moments(i, j):
        mass = w[i] + w[j]
        f = (w[j] / mass)[..., None]
        gap = m[j] - m[i]
        spread = (1 - f) * v[i] + f * v[j] + f * (1 - f) * gap**2
        return m[i] + f * gap, spread, mass

    logdet = w * np.log(v).sum(axis=1)

    def loss(i, j):
        _, spread, mass = moments(i, j)
        # Twice the sum of weighted KL divergences to the merged Gaussian.
        # Square-root mass weighting gives rare components more influence.
        distance = mass * np.log(spread).sum(axis=-1) - logdet[i] - logdet[j]
        return distance / np.sqrt(mass)

    cost = np.full((len(w), len(w)), np.inf)
    i, j = np.triu_indices(len(w), 1)
    cost[i, j] = loss(i, j)
    for _ in range(len(w) - components):
        i, j = divmod(int(cost.argmin()), len(w))
        m[i], v[i], w[i] = moments(i, j)
        logdet[i] = w[i] * np.log(v[i]).sum()
        w[j] = 0
        cost[j, :] = cost[:, j] = np.inf
        # Only distances involving the newly merged Gaussian have changed.
        live = np.flatnonzero(w)
        other = live[live != i]
        cost[np.minimum(i, other), np.maximum(i, other)] = loss(i, other)
    return m[w > 0], v[w > 0], w[w > 0]


def compress(data: bytes, components: int = 16) -> bytes:
    """Requantize smaller mixtures and copy the context and lexicon verbatim."""
    if data[:4] not in (b"HLC1", b"HLC2"):
        raise ValueError("Expected an HLC voice")
    raw = zlib.decompress(data[4:])
    size = struct.unpack_from("<I", raw, 2)[0]
    g = unpack(raw[6 : 6 + size])
    components = index(components)
    if not 1 <= components <= g.k:
        raise ValueError(f"Expected 1 to {g.k} components")
    if components == g.k:
        return data
    rows = [_merge(g.mean[:, i], g.variance[:, i], g.weight[:, i], components) for i in range(g.s)]
    reduced = Mixture(*(np.stack(a, axis=1) for a in zip(*rows, strict=True)))
    payload = pack(reduced)
    body = raw[:2] + struct.pack("<I", len(payload)) + payload + raw[6 + size :]
    return data[:4] + zlib.compress(body, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--components", type=int, default=16)
    args = parser.parse_args()
    source = args.source.read_bytes()
    data = compress(source, args.components)
    with args.output.open("xb") as stream:
        stream.write(data)
    print(f"{args.output} ({len(source)} to {len(data)} bytes)")


if __name__ == "__main__":
    main()
