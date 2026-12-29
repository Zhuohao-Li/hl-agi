"""Compare quantized acoustic feature sequences without a learned model.

Both distances measure mean squared error per feature coordinate. DTW permits
local changes of speed, while the baseline scales the duration uniformly.
"""

from collections.abc import Callable

import numpy as np

_MAX_CELLS = 2_000_000  # bound the size of each batch's frame-cost matrix


def _check(features: np.ndarray) -> None:
    if features.ndim != 2 or features.shape[1] not in (13, 26) or not len(features):
        raise ValueError("expected at least one frame with 13 features or 26 including slopes")
    if features.dtype != np.int8:
        raise TypeError("expected int8 features")


def _batches(query: np.ndarray, references: list[np.ndarray], score: Callable) -> np.ndarray:
    _check(query)
    dim = query.shape[1]
    for ref in references:
        _check(ref)
        if ref.shape[1] != dim:
            raise ValueError("query and reference feature widths differ")
    # Group similar durations so that a single long clip cannot inflate every
    # matrix. Scatter the results back into the caller's template order.
    result = np.empty(len(references))
    indices = sorted(range(len(references)), key=lambda i: len(references[i]))
    while indices:
        width = len(references[indices[-1]])
        count = max(1, _MAX_CELLS // (len(query) * width))
        batch = indices[-count:]
        del indices[-count:]
        padded = np.zeros((len(batch), width, dim), dtype=np.int8)
        lengths = np.array([len(references[i]) for i in batch])
        for row, i in enumerate(batch):
            padded[row, : lengths[row]] = references[i]
        result[batch] = score(query, padded, lengths)
    return result


def _uniform(query, padded, lengths):
    # Pair the nearest original frames at evenly spaced interval midpoints.
    # Use the longer length in each pair so neither clip skips any frames.
    n = np.maximum(len(query), lengths)[:, None]
    step = np.arange(int(n.max()))
    query_idx = ((2 * step + 1) * len(query) // (2 * n)).clip(max=len(query) - 1)
    ref_idx = ((2 * step + 1) * lengths[:, None] // (2 * n)).clip(max=padded.shape[1] - 1)
    diff = query[query_idx].astype(np.int32) - padded[np.arange(len(lengths))[:, None], ref_idx]
    squared = np.einsum("ijk,ijk->ij", diff, diff)
    return np.sum(squared, axis=1, where=step < n) / (n[:, 0] * query.shape[1])


def uniform_distances(query: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
    """Mean squared distance with a single uniform time scale per template."""
    return _batches(query, references, _uniform)


def _dtw(query, padded, lengths):
    batch, width, dim = padded.shape
    height = len(query)
    # The squared norms and dot products of up to 26 int8 features are exactly
    # representable as float32. Use one matrix product for all template frames.
    x = query.astype(np.float32)
    y = np.ascontiguousarray(padded.transpose(1, 0, 2), dtype=np.float32).reshape(-1, dim)
    cost = np.dot(x, y.T)
    cost *= -2
    cost += np.einsum("ij,ij->i", x, x)[:, None]
    cost += np.einsum("ij,ij->i", y, y)
    cost = cost.reshape(height, width, batch)

    # D[i,j] is the best cost for prefixes of length i,j. On one anti-diagonal
    # i+j is constant, so all cells and all templates can be updated together.
    older, prev, curr = np.full((3, width + 1, batch), np.inf)
    older[0] = 0  # D[0,0]. All other empty-prefix alignments are forbidden.
    ends = np.empty((width + 1, batch))
    columns = np.arange(1, width + 1)
    for total in range(2, height + width + 1):
        lo = max(1, total - height)
        hi = min(total - 1, width)
        j = columns[lo - 1 : hi]
        local = cost[total - j - 1, j - 1]
        left = slice(lo - 1, hi)
        here = slice(lo, hi + 1)
        # Horizontal/vertical moves consume one frame. Diagonals consume two.
        best = np.minimum(prev[left], prev[here])
        curr[here] = local + np.minimum(best, older[left] + local)
        if total == 2:
            older[0] = np.inf  # Do not recycle the origin as another free start.
        if total > height:
            ends[lo] = curr[lo]  # D[height,lo] before the rolling buffer advances.
        older, prev, curr = prev, curr, older
    return ends[lengths, np.arange(batch)] / ((height + lengths) * dim)


def distances(query: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
    """Symmetric DTW normalized by the fixed path weight (query + template length)."""
    return _batches(query, references, _dtw)
