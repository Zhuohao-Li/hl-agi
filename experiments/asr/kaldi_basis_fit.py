"""Weight training fMLLR directions by local SAT likelihood curvature."""

import numpy as np

from . import small_acoustic, small_adapt


def moments(prob, means, precision):
    """Expected second moments of homogeneous observations, one block per output."""
    n, d = means.shape
    if precision.shape != means.shape or prob.shape != (n,) or n == 0:
        raise ValueError("Inconsistent mixture parameters")
    if (
        not all(np.isfinite(a).all() for a in (prob, means, precision))
        or np.any(precision <= 0)
        or np.any(prob < 0)
        or prob.sum() <= 0
    ):
        raise ValueError("Invalid GMM statistics")
    means = np.column_stack([means, np.ones(n)])
    # Within each tied state, mixture weights sum to one. This gives every
    # state equal prior mass without shipping occupancy counts.
    prob = prob / prob.sum()
    variance = 1.0 / precision
    blocks = []
    # Apple Accelerate can report spurious floating-point flags on finite matrices.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for column in precision.T:
            w = prob * column
            block = (means.T * w) @ means
            block[np.diag_indices(d)] += w @ variance
            blocks.append(block)
    return np.asarray(blocks)


def directions(delta, blocks, rank):
    """Find principal directions in the acoustic quadratic form at identity."""
    d = len(blocks)
    if (
        rank < 1
        or len(delta) < rank
        or blocks.shape != (d, d + 1, d + 1)
        or delta.ndim != 2
        or delta.shape[1] != d * (d + 1)
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Incompatible acoustic basis data")
    affine = delta.reshape(-1, d, d + 1)
    # Solve in speaker space. Each row of delta is a training transform
    # minus identity. Only a 41 by 41 block is needed per feature.
    weighted = np.einsum("rij,ijk->rik", affine, blocks)
    # The log determinant contributes tr(A B), excluding bias columns.
    weighted[:, :, :d] += affine[:, :, :d].transpose(0, 2, 1)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        gram = weighted.reshape(delta.shape) @ delta.T
        if not np.isfinite(gram).all() or not np.allclose(gram, gram.T):
            raise ValueError("Invalid speaker Gram matrix")
        values, vectors = np.linalg.eigh(gram)
        if values[-rank] <= max(0, values[-1] * 1e-10):
            raise ValueError("Insufficient speaker variation")
        basis = (vectors[:, -rank:].T @ delta) / np.sqrt(values[-rank:, None])
    return basis[::-1]


def pack(sat):
    """Use the unmodified speaker-adaptive model and its training transforms."""
    _, _, weights, pair = small_acoustic._read((sat / "final.mdl").read_bytes())
    prob = np.frombuffer(weights, "<f4").astype("f8")
    means, logprec = pair.astype("f8")
    d = small_adapt._DIM
    if means.shape[1] != d:
        raise ValueError("Wrong GMM dimension")
    rows = np.asarray(list(small_adapt._transforms(sat)), dtype=float)
    if len(rows) < small_adapt._RANK:
        raise ValueError("Missing speaker transforms")
    delta = rows - np.eye(d, d + 1).ravel()
    mats = moments(prob, means, np.exp(logprec))
    basis = directions(delta, mats, small_adapt._RANK)
    return small_adapt.encode(basis)
