"""Synthetic checks for acoustic mixtures without speech corpora."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr.mixture import Mixture
from experiments.asr.speech import Emissions


def test_single_gaussian_and_best_component_costs():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 3)).astype("f")
    mean = rng.normal(size=(2, 4, 3)).astype("f")
    variance = rng.uniform(0.2, 2, size=mean.shape).astype("f")
    base = SimpleNamespace(mean=mean[0], variance=variance[0])
    single = Mixture.from_single(base)
    np.testing.assert_allclose(single(x), Emissions(base.mean, base.variance)(x), atol=2e-6)
    weights = np.array([[0.01, 0.25, 0.75, 0.9], [0.99, 0.75, 0.25, 0.1]])
    model = Mixture(mean, variance, weights)
    delta = x[:, None, None, :] - mean
    costs = 0.5 * (delta**2 / variance + np.log(variance)).sum(axis=-1) - np.log(weights)
    assert model(x).dtype == np.float32
    np.testing.assert_allclose(model.emissions(x), costs.min(axis=1), atol=2e-6)


def test_transcript_subsets_preserve_silence_and_required_states():
    model = Mixture(np.arange(6)[None, :, None], np.ones((1, 6, 1)), np.ones((1, 6)))
    examples = [
        (np.array([[0], [4], [4], [3]]), [0, 4, 0, 3, 0]),
        # The smallest ID in this path must still consume a frame.
        (np.array([[5], [5]]), [2, 5]),
    ]
    labels = model.labels(examples)
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, [0, 4, 4, 3, 2, 5])


def test_splitting_fits_two_modes_and_handles_an_absent_state():
    model = Mixture(np.zeros((1, 2, 1)), np.ones((1, 2, 1)), np.ones((1, 2)))
    x = np.repeat([[-2.0], [2.0]], 500, axis=0)
    labels = np.zeros(len(x), dtype=np.int32)
    fitted = model.fit(x, labels, split=True, steps=30)
    assert model.k == 1 and fitted.k == 2
    assert np.isfinite(fitted(x)).all()
    assert fitted(x)[:, 0].mean() < model(x)[:, 0].mean()
    np.testing.assert_allclose(np.sort(fitted.mean[:, 0, 0]), [-2, 2], atol=0.05)
    np.testing.assert_allclose(fitted.weight.sum(axis=0), 1)
    assert fitted.fit(x, labels).k == 2


def test_packed_bytes_restore_quantized_costs_and_probabilities():
    m = np.array([[[-1, 0.51]], [[1, -0.12]]])
    v = np.array([[[0.31, 2]], [[0.54, 0.12]]])
    w = np.array([[0.001], [0.999]])
    model = Mixture(m, v, w)
    data = model.dump()
    assert len(data) == 6 + model.k * model.s * (2 * model.d + 1)
    restored = Mixture.load(data)
    np.testing.assert_allclose(restored.mean, m, atol=0.016)
    np.testing.assert_allclose(restored.variance, v, rtol=0.011)
    np.testing.assert_allclose(restored.weight, w, rtol=0.03)
    np.testing.assert_allclose(restored.weight.sum(axis=0), 1)
    x = np.array([[0, 1], [1, -1]])
    np.testing.assert_array_equal(restored(x), model.quantized()(x))
    for broken in (b"", b"\0" * 6, data[:-1], data + b"x"):
        with pytest.raises(ValueError):
            Mixture.load(broken)
