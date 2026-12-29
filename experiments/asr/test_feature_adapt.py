"""Offline checks of feature adaptation on synthetic observations."""

import numpy as np
import pytest

from experiments.asr import feature_adapt, robust_costs


def _params(states):
    rng = np.random.default_rng(states)
    mean = rng.normal(size=(2, states, 39)).astype("f")
    var = rng.uniform(0.2, 2, mean.shape).astype("f")
    prob = np.full((2, states), 0.5, "f")
    return mean, var, prob


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_first_pass_keeps_original_blend(lang):
    samples = np.random.default_rng(1).uniform(-1, 1, 8200).astype("f")
    params = _params(5)
    if lang == "en":
        params += (_params(3),)
    views, weights = feature_adapt._views(samples, lang, params)
    expected = robust_costs.costs((lang, params), samples)
    actual = feature_adapt._costs(views, weights, params)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_log_jacobian_preserves_unit_covariance():
    # A unit Gaussian and centered, whitened data should keep the identity.
    x = np.vstack((np.eye(13), -np.eye(13))) * np.sqrt(13)
    matrix = feature_adapt._solve(x, np.ones_like(x), np.zeros_like(x), len(x))
    np.testing.assert_allclose(matrix, np.eye(13, 14), atol=1e-10)


def test_shift_is_shared_and_shrunk_across_views_and_blocks():
    x = np.zeros((2, 100, 39), "f")
    mean = np.zeros((1, 1, 39), "f")
    params = mean, np.ones_like(mean), np.ones((1, 1), "f")
    shift = np.ones_like(mean)
    # All frames occupy the additional context state, whose mean is one.
    states = np.ones(x.shape[1], dtype=int)
    adjusted = feature_adapt._adapt(x, (0.75, 0.25), states, (*params, (shift, *params[1:])))
    np.testing.assert_allclose(adjusted, 100 / (500 + 100), atol=1e-6)
    assert not x.any() and not mean.any()


def test_second_search_uses_first_word_path_only():
    samples = np.sin(np.arange(1600) * 0.17)
    model = "zh", _params(4), ["你", "你 好"], [(1, 2, 3), (1, 2, 3, 1, 2, 3)], [50, 80]
    seen = []

    def search(cost, words, penalty):
        seen.append(cost)
        return [len(seen) - 1]

    assert feature_adapt.predict(model, samples, search) == ["你", "好"]
    first, second = seen
    assert first.shape == second.shape
    assert np.isfinite(second).all() and not np.array_equal(first, second)
    assert feature_adapt.predict(model, samples, lambda *_: []) == []
