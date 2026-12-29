"""Synthetic checks for speaker-specific adaptation and the order of feedback."""

from types import SimpleNamespace

import numpy as np

from experiments.asr import adapt
from experiments.asr.mixture import Mixture


def test_soft_assignments_respect_priors_and_leave_background_frozen():
    shape = (2, 2, 1)
    background = Mixture(np.zeros(shape), np.ones(shape), [[0.75, 0.75], [0.25, 0.25]])
    adapter = adapt.Adapter(background)
    assert adapter.update(np.full((2, 1), 2.0), [1])
    # The Gaussians have identical likelihoods, so responsibility equals weight.
    np.testing.assert_allclose(adapter.mass, [[16, 17.5], [16, 16.5]])
    np.testing.assert_allclose(adapter.model.mean[:, 1, 0], [3 / 17.5, 1 / 16.5], atol=1e-7)
    np.testing.assert_array_equal(background.mean, np.zeros(shape))
    np.testing.assert_array_equal(adapter.model.mean[:, 0], background.mean[:, 0])
    np.testing.assert_array_equal(adapter.model.variance, background.variance)
    np.testing.assert_array_equal(adapter.model.weight, background.weight)


def test_accumulate_evidence_and_skip_unusable_corrections():
    m = Mixture(np.zeros((1, 2, 1)), np.ones((1, 2, 1)), [[1, 1]])
    adapter = adapt.Adapter(m)
    assert adapter.update([[2], [1]], [1])
    assert adapter.update([[3]], [1])
    for path in (None, [], [0], [1, 0, 1]):
        assert not adapter.update([[99]], path)
    np.testing.assert_allclose(adapter.mass, [[16, 19]])
    np.testing.assert_allclose(adapter.model.mean[0, 1], [6 / 19])


def test_dictionary_lookup_only_recovers_alignable_paths(monkeypatch):
    model = SimpleNamespace(lang="en", entries=[("one", (0,), 1)], words=[(1, 2, 3)])
    dictionary = {"one": ("A",), "won": ("A",), "two": ("B",)}
    monkeypatch.setattr(adapt, "lexicon", lambda words, lang: {w: dictionary[w] for w in words})
    assert adapt.Corrections(model).path(["won"]) is None
    corrections = adapt.Corrections(model, use_dictionary=True)
    assert corrections.path([]) is None
    assert corrections.path(["two"]) is None
    np.testing.assert_array_equal(corrections.path(["won", "one"]), [0, 1, 2, 3, 0, 1, 2, 3, 0])
    assert model.entries == [("one", (0,), 1)]
    assert model.words == [(1, 2, 3)]


def test_first_prediction_is_blind_to_its_own_correction(monkeypatch):
    m = Mixture(np.zeros((1, 4, 1)), np.ones((1, 4, 1)), np.ones((1, 4)))
    model = SimpleNamespace(lang="en", emissions=m, entries=[("a", (0,), 1)], words=[(1, 2, 3)])
    held = [(1, "a"), (2, "a")]
    monkeypatch.setattr(adapt, "read_wav", lambda path: np.ones((3, 1)))
    monkeypatch.setattr(adapt, "frames", lambda x, background: x)
    costs = []

    def predict(cost):
        costs.append(cost[0, 1])
        return ["a"] if costs[-1] < costs[0] else []

    decoder = SimpleNamespace(predict=predict)
    _, before, after, length, updated = adapt.prequential(
        model, held, decoder, adapt.Corrections(model)
    )
    assert (before, after, length, updated) == (2, 1, 2, 2)
    assert costs[0] == costs[1] == costs[2] > costs[3]
