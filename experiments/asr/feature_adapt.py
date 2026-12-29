"""Two-pass, per-utterance feature adaptation for a frozen Gaussian voice.

The first transcript supplies a provisional alignment. Fit one regularized
fMLLR transform for the static, delta and acceleration blocks, then discard
it after decoding again. This does not perform speaker-adaptive training.
"""

import numpy as np

from . import balance, fast_decode, robust_costs, variants
from .align import align


def _views(samples, lang, params):
    first, second, third = robust_costs._rank(samples, params)[:3]
    if lang == "en":
        return np.stack((first, second)), (0.75, 0.25)
    return (0.5 * first + 0.25 * second + 0.25 * third)[None], (1.0,)


def _costs(views, weights, params):
    # Preserve pocket's feature blend for Mandarin and cost blend for English.
    def score(group):
        cost = robust_costs._mixture(views.reshape(-1, 39), *group, soft=True)
        return np.einsum("v,vts->ts", np.asarray(weights, "f"), cost.reshape(*views.shape[:2], -1))

    base = score(params[:3])
    return np.column_stack((base, score(params[3]))) if len(params) > 3 else base


def _statistics(x, states, table):
    """Posterior precision and precision-weighted means at the aligned states."""
    precision = np.empty_like(x)
    target = np.empty_like(x)
    for i in range(0, len(x), 96):
        rows = slice(i, i + 96)
        mean, var, prob = (a[:, states[rows]] for a in table)
        cost = 0.5 * (((mean - x[rows]) ** 2) / var + np.log(var)).sum(-1) - np.log(prob)
        post = np.exp(cost.min(0) - cost)
        post /= post.sum(0)
        scaled = post[:, :, None] / var
        precision[rows] = scaled.sum(0)
        target[rows] = (scaled * mean).sum(0)
    return precision, target


def _solve(x, precision, target, frames):
    """Maximize Gaussian likelihood plus the log Jacobian, row by row."""
    d = x.shape[1]
    z = np.column_stack((x, np.ones(len(x))))
    transform = np.eye(d, d + 1)
    # Shrink toward identity with 500 pseudo-frames for each of the three blocks.
    prior = 3 * 500
    gram = np.array([np.dot(z.T, z * q[:, None]) for q in precision.T])
    inverse = np.linalg.inv(gram + prior * np.eye(d + 1))
    rhs = np.dot(target.T, z) + prior * transform
    center = np.einsum("ijk,ik->ij", inverse, rhs)
    for _ in range(3):
        for i in range(d):
            # With the other rows fixed, the determinant is linear in row i.
            # The positive root keeps its sign and avoids collapsing the scale.
            direction = np.r_[np.linalg.inv(transform[:, :d])[:, i], 0]
            step = np.dot(inverse[i], direction)
            a = np.dot(direction, step)
            b = np.dot(direction, center[i])
            root = 2 * frames / (np.sqrt(b * b + 4 * frames * a) + b)
            transform[i] = center[i] + root * step
    return transform


def _adapt(views, weights, states, params):
    table = params[:3]
    if len(params) > 3:
        table = tuple(np.concatenate(pair, axis=1) for pair in zip(table, params[3], strict=True))
    observations, precision, target = [], [], []
    for x, weight in zip(views, weights, strict=True):
        q, y = _statistics(x, states, table)
        observations.append(x.reshape(-1, 13))
        precision.append(weight * q.reshape(-1, 13))
        target.append(weight * y.reshape(-1, 13))
    # The view weights sum to one, so each frame contributes three observations.
    matrix = _solve(
        np.vstack(observations), np.vstack(precision), np.vstack(target), 3 * len(states)
    )
    out = np.dot(views.reshape(-1, 13), matrix[:, :-1].T) + matrix[:, -1]
    return out.astype("f").reshape(views.shape)


def estimate(model, samples, search=fast_decode.decode):
    """Estimate the second-pass state costs without observing the true transcript."""
    lang, params, labels, words, prior = variants.build(model) if model[0] == "en" else model
    penalty = balance.penalties(lang, labels, prior)
    views, weights = _views(samples, lang, params)
    cost = _costs(views, weights, params)
    first = search(cost, words, penalty)
    if not first:
        return cost, None
    path = [0]
    for i in first:
        path.extend((*words[i], 0))
    states = align(cost, np.asarray(path, np.int32))
    adjusted = _adapt(views, weights, states, params)
    return _costs(adjusted, weights, params), (words, penalty, labels)


def predict(model, samples, search=fast_decode.decode):
    """Return tokens after two passes. No reference text or speaker history is used."""
    adapted, dictionary = estimate(model, samples, search)
    if dictionary is None:
        return []
    words, penalty, labels = dictionary
    second = search(adapted, words, penalty)
    return [token for i in second for token in labels[i].split()]
