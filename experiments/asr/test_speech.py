import numpy as np
import pytest

from experiments.asr.fit_speech import fit_round, initial, state_path
from experiments.asr.speech import D, Emissions, Speech, edits, frames, tokens


def test_error_count_and_unknowns():
    assert tokens("We're, HERE!", "en") == ["we're", "here"]
    assert tokens("测 试，语音。", "zh") == list("测试语音")
    assert edits("药片", "药店") == 1
    assert edits([], ["unexpected"]) == 1
    assert edits(["a", "b", "c"], ["d"]) == 3
    assert edits(["x"], []) == 1


def test_costs_and_normalization():
    t = np.arange(8000) * 0.05
    x = frames(np.sin(t))
    assert x.shape == (98, D)
    assert np.isfinite(x).all()
    mean = np.ones((1, D), np.float32)
    sigma = np.full_like(mean, 2)
    m = Emissions(mean, sigma)
    expected = np.sum((x - 1) ** 2 / 2 + np.log(2), axis=1) / 2
    np.testing.assert_allclose(m(x).ravel(), expected, rtol=1e-5)
    with pytest.raises(ValueError):
        frames(np.zeros(50))


def test_vocal_tract_warp_is_shared_across_the_utterance():
    samples = np.random.default_rng(2).normal(size=8000)
    original = frames(samples)
    candidates = []

    def costs(x):
        candidates.append(x)
        if len(candidates) == 3:
            # Only this warp has a cheap state in every frame. The state
            # can change, but the warp should stay fixed.
            return np.resize([[0, 10], [10, 0]], (len(x), 2))
        return np.ones((len(x), 2))

    selected = frames(samples, costs)
    assert len(candidates) == 7
    np.testing.assert_array_equal(selected, candidates[2])
    assert not np.array_equal(original, selected)
    tied = frames(samples, lambda x: np.zeros((len(x), 1)))
    np.testing.assert_array_equal(tied, original)


def test_path_initialization_and_regularization():
    path = state_path(["a", "b"], {"a": (1, 2, 3), "b": (1, 2, 3)})
    assert path.tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 0]
    x = np.zeros((60, D), np.float32)
    assigned = initial(x, path)
    assert len(assigned) == len(x) and set(assigned) == {0, 1, 2, 3}
    mean, var = fit_round([(x, path)], 5)
    assert np.all(var > 0) and np.all(mean == 0)
    assert np.all(var[-1] == 1)


def test_compact_hmm_rescoring():
    mu = np.zeros((4, D), np.float32)
    mu[1:] = 2
    data = Speech("zh", ["a"], [("啊", (0,), 3)], mu, np.ones_like(mu)).dump()
    model = Speech.load(data)
    assert model.dump() == data
    assert model.predict(np.full((8, D), 2, np.float32)) == ["啊"]
    assert model.predict(np.zeros((8, D), np.float32)) == []
