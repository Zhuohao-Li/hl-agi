"""Optional acoustic scoring for voices loaded by listen.load."""

import numpy as np

from . import listen


def _rank(samples, params):
    # Keep the same filter banks, state costs and tie order used by listen.
    candidates = []

    def observe(x):
        score = listen.emissions(x, *params[:3])
        candidates.append((score.min(1).mean(), x))
        return score

    listen.features(samples, observe)
    return [x for _, x in sorted(candidates, key=lambda pair: pair[0])]


def _mixture(x, mean, variance, weight, soft):
    """Combine component costs with a stable soft minimum at temperature two."""
    linear = np.concatenate((0.5 / variance, -mean / variance), axis=-1)
    offset = 0.5 * (mean * mean / variance + np.log(variance)).sum(-1) - np.log(weight)
    matrix = linear.reshape(-1, 2 * x.shape[1]).T
    result = np.empty((len(x), mean.shape[1]), dtype="f")
    # Limit workspace even when a voice has thousands of context states.
    for i in range(0, len(x), 96):
        batch = x[i : i + 96]
        terms = np.column_stack((batch * batch, batch))
        cost = np.dot(terms, matrix).reshape(len(batch), *offset.shape)
        cost += offset
        best = cost.min(1)
        if soft:
            # Subtract the minimum so at least one exponential is exactly one.
            cost -= best[:, None, :]
            cost *= -0.5
            np.exp(cost, out=cost)
            best -= 2 * np.log(cost.sum(1))
        result[i : i + 96] = best
    return result


def costs(model, samples, *, mode="blend"):
    """Return float32 costs [frames, states] for the existing word decoder.

    original uses one frequency warp and the cheapest Gaussian. soft combines
    all Gaussians for that warp. blend also combines nearby vocal-tract warps
    using the strategy selected on the held training speaker for each language.
    """
    if mode not in ("original", "soft", "blend"):
        raise ValueError("Expected original, soft or blend")
    lang, params, *_ = model
    first, second, third = _rank(samples, params)[:3]
    blend_costs = mode == "blend" and lang == "en"
    x = first
    if blend_costs:
        # Keep each trajectory intact through the context-dependent states.
        x = np.vstack((first, second))
    elif mode == "blend":
        # Average the feature trajectories before scoring the phone states.
        x = 0.5 * first + 0.25 * second + 0.25 * third

    def score(group):
        values = _mixture(x, *group, soft=mode != "original")
        if blend_costs:
            a, b = np.split(values, 2)
            return (3 * a + b) * 0.25
        return values

    result = score(params[:3])
    if len(params) > 3:
        result = np.column_stack((result, score(params[3])))
    return result
