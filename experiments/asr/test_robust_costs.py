import numpy as np
import pytest

from experiments.asr import listen, robust_costs


def _params(states):
    rng = np.random.default_rng(states)
    mean = rng.normal(size=(3, states, 39)).astype("f")
    var = rng.uniform(0.25, 2, mean.shape).astype("f")
    weight = rng.uniform(0.1, 1, mean.shape[:2]).astype("f")
    return mean, var, weight / weight.sum(0)


def _reference(x, params):
    # Independent direct density calculation in float64, including the priors.
    mean, var, weight = [a.astype(float) for a in params]
    residual = x[:, None, None, :] - mean
    energy = 0.5 * (residual**2 / var + np.log(var)).sum(-1) - np.log(weight)
    return -2 * np.logaddexp.reduce(-energy / 2, axis=1)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_original_matches_listen_and_soft_uses_same_warp(lang):
    params = _params(4)
    if lang == "en":
        params += (_params(2),)
    model = lang, params, [], [], np.array([])
    samples = np.random.default_rng(8).uniform(-1, 1, 9000).astype("f")
    original = robust_costs.costs(model, samples, mode="original")

    def compare(cost, words, penalty):
        np.testing.assert_allclose(original, cost, atol=1e-4)
        return []

    listen.predict(model, samples, compare)
    x = listen.features(samples, lambda x: listen.emissions(x, *params[:3]))
    reference = _reference(x, params[:3])
    if lang == "en":
        reference = np.column_stack((reference, _reference(x, params[3])))
    soft = robust_costs.costs(model, samples, mode="soft")
    assert soft.dtype == np.float32
    np.testing.assert_allclose(soft, reference, atol=1e-4)


def test_feature_blend_and_cost_blend(monkeypatch):
    views = np.random.default_rng(2).normal(size=(3, 7, 39)).astype("f")
    monkeypatch.setattr(robust_costs, "_rank", lambda *_: views)
    params = _params(3)
    a, b, c = views
    for lang, expected in [
        ("zh", _reference((2 * a + b + c) / 4, params)),
        ("en", (3 * _reference(a, params) + _reference(b, params)) / 4),
    ]:
        result = robust_costs.costs((lang, params, [], [], []), None)
        np.testing.assert_allclose(result, expected, atol=1e-4)


def test_large_costs_are_finite():
    x = np.full((97, 39), 100, "f")
    params = _params(2)
    actual = robust_costs._mixture(x, *params, soft=True)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, _reference(x, params), rtol=1e-5)


def test_unknown_mode():
    with pytest.raises(ValueError):
        robust_costs.costs(None, None, mode="invalid")
