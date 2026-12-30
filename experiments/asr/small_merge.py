"""Joint SAT and alignment Gaussian reduction. Only used while packing."""

import numpy as np


def _combine(w, m, v, i, j):
    """Merge by exact zero-, first- and second-order moments in each head."""
    left, right = w[i], w[j]
    total = left + right
    a = (left / total)[..., None]
    b = (right / total)[..., None]
    u, z = m[i], m[j]
    return total, a * u + b * z, a * v[i] + b * v[j] + (a * b) * (u - z) ** 2


def _reduce(w, m, v, goals, share, trace=None):
    # Shapes: batch, Gaussian, model (SAT or SI), and optional feature dimension.
    batch, n, _ = w.shape
    rows = np.arange(batch)
    active = np.ones((batch, n), dtype=bool)
    distances = np.full((batch, n, n), np.inf)
    entropy = w * np.log(v).sum(axis=-1)

    def loss(i, j):
        total, _, var = _combine(w, m, v, i, j)
        penalty = total * np.log(var).sum(axis=-1) - entropy[i] - entropy[j]
        return (1 - share) * penalty[..., 0] + share * penalty[..., 1]

    # Initialize every within-state pair once. After each merge only the
    # distances involving the new component need to be recomputed.
    a, b = np.triu_indices(n, k=1)
    index = rows[:, None]
    distances[index, a, b] = loss((index, a), (index, b))
    for left in range(n, int(goals.min()), -1):
        members = rows[goals < left]
        best = distances[members].reshape(len(members), -1).argmin(axis=1)
        keep, drop = np.divmod(best, n)
        i, j = (members, keep), (members, drop)
        if trace is not None:
            trace[members, n - left] = distances[members, keep, drop]
        w[i], m[i], v[i] = _combine(w, m, v, i, j)
        entropy[i] = w[i] * np.log(v[i]).sum(axis=-1)
        active[j] = False
        if left <= goals.min() + 1:
            break
        distances[i] = distances[j] = np.inf
        distances[members, :, keep] = distances[members, :, drop] = np.inf
        still = active[members].copy()
        still[np.arange(len(members)), keep] = False
        r, col = np.nonzero(still)
        row, key = members[r], keep[r]
        distances[row, key, col] = loss((row, key), (row, col))
    if not np.array_equal(active.sum(axis=1), goals):
        raise ValueError("Inconsistent merge")
    return w[active], m[active], v[active]


def _batches(weights, first, second, counts):
    """Limit temporary memory while processing states with equal counts in parallel."""
    begin = np.cumsum(counts) - counts
    for n in np.unique(counts):
        size = max(1, 50_000 // (int(n) ** 2))
        states = np.flatnonzero(counts == n)
        for offset in range(0, len(states), size):
            ids = states[offset : offset + size]
            index = begin[ids, None] + np.arange(n)
            means = np.stack((first[0, index], second[0, index]), axis=2).astype("f8")
            var = np.exp(-np.stack((first[1, index], second[1, index]), axis=2).astype("f8"))
            yield n, ids, weights[index], means, var


def _allocate(weights, first, second, counts, goal, share):
    # The next merge should compete with the other states. More mixtures
    # indicate higher occupancy in the original tree-based Kaldi training.
    trace = np.full((len(counts), int(counts.max()) - 1), np.inf)
    for n, ids, w, m, v in _batches(weights, first, second, counts):
        if n < 2:
            continue
        loss = np.empty((len(ids), int(n) - 1))
        _reduce(w, m, v, np.ones(len(ids), dtype="i4"), share, trace=loss)
        trace[ids, : n - 1] = np.maximum.accumulate(loss, axis=1)
    trace *= counts[:, None].astype(float) ** 2
    merges = np.argsort(trace.ravel(), kind="stable")[: int(counts.sum()) - goal]
    return counts - np.bincount(merges // trace.shape[1], minlength=len(counts))


def merge(loaded, goal, *, share=0.25):
    """Transform small_acoustic._load output. Keep transitions and PDF IDs exact."""
    sat, header, raw, wa, wb, first, second = loaded
    counts = np.frombuffer(raw, "u1,<i4")["f1"].astype("i4")
    total = int(counts.sum())
    if type(goal) is not int or not 0 < len(counts) <= goal <= total or counts.min() < 1:
        raise ValueError("Invalid Gaussian target")
    if not 0 <= share <= 1:
        raise ValueError("Expected a mixture cost share in [0,1]")
    if goal == total:
        return loaded
    weights = np.frombuffer(wa + wb, "<f4").reshape(2, -1).T.astype("f8")
    if not np.all(np.isfinite(weights) & (weights > 0)) or not all(
        np.isfinite(x).all() for x in (first, second)
    ):
        raise ValueError("Expected positive weights and finite Gaussian statistics")
    targets = _allocate(weights, first, second, counts, goal, share)
    start = np.cumsum(targets) - targets
    out = np.empty((goal, 2), dtype="f8")
    means = np.empty((goal, 2, first.shape[2]), dtype="f8")
    logp = np.empty_like(means)
    for n, ids, w, m, v in _batches(weights, first, second, counts):
        goals = targets[ids]
        if np.any(goals < n):
            w, m, v = _reduce(w, m, v, goals, share)
        take = np.arange(n) < goals[:, None]
        target = (start[ids, None] + np.arange(n))[take]
        out[target] = w.reshape(-1, 2)
        means[target] = m.reshape(-1, 2, first.shape[2])
        logp[target] = -np.log(v.reshape(-1, 2, first.shape[2]))
    if not np.allclose(np.add.reduceat(out, start), 1.0):
        raise ValueError("Lost probability mass during merge")
    table = np.empty(len(targets), dtype="u1,<i4")
    table["f0"] = 4
    table["f1"] = targets
    wa, wb = (row.astype("<f4").tobytes() for row in out.T)
    a, b = (np.stack((means[:, j], logp[:, j])).astype("f4") for j in (0, 1))
    return sat, header, table.tobytes(), wa, wb, a, b
