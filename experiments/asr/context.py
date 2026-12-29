"""Condition the beginning and end of each phone on its neighbors inside a word."""

import numpy as np

from .align import align
from .fit_speech import training_data
from .fourbit import pack, unpack


def estimate(model, examples):
    """Estimate residuals after subtracting the current state's component means."""
    s = model.s
    if s > 256 or model.d != 39:
        raise ValueError("Context codes require byte-sized states and 39 coefficients")
    sums = np.zeros((s * s, 39), float)
    mass = np.zeros(s * s)
    for x, path in examples:
        # Retain positions in the transcript so two occurrences of the same
        # sound can see different neighbors. Zero still means optional silence.
        if path[0] or path[-1]:
            raise ValueError("Expected boundary silences")
        positions = np.arange(len(path), dtype=np.int32)
        positions[path == 0] = 0
        index = align(model(x)[:, path], positions)
        state = path[index]
        prev, after = path[index - 1], path[index + 1]
        other = np.where(state % 3 == 1, prev, np.where(state % 3 == 0, after, 0))
        group = state * s + other
        cost = (
            np.einsum("td,ktd->kt", np.column_stack([x * x, x]), model.linear[:, state])
            + model.offset[:, state]
        )
        post = np.exp(cost.min(0) - cost)
        post /= post.sum(0)
        error = x - (post[:, :, None] * model.mean[:, state]).sum(0)
        np.add.at(mass, group, 1)
        np.add.at(sums, group, error)
    # Ignore rare pairs. Shrink the others toward the unmodified state.
    ids = np.flatnonzero(mass > 24)
    ids = ids[ids >= s]
    shift = sums[ids] / (mass[ids, None] + 128)
    q = np.rint(10 * shift).clip(-8, 7).astype("i1").view("u1") & 15
    q = np.pad(q, ((0, 0), (0, 1)))
    return (
        np.column_stack((ids // s, ids % s, q[:, ::2] | (q[:, 1::2] << 4))).astype("u1").tobytes()
    )


def fit_context(base):
    from .libri_train import records

    if base.lang != "en":
        raise ValueError("This recipe is specific to English word boundaries")
    rows = records()
    train = [r for r in rows if r[2] != rows[-1][2]]
    _, entries, examples = training_data(train, "en", supplement=True)
    if entries != base.entries:
        raise ValueError("Use the original training pronunciations")
    return estimate(unpack(pack(base.emissions)), examples)
