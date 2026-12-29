import numpy as np
import pytest

from experiments.asr.fit_mixture import refine
from experiments.asr.mixture import Mixture
from experiments.asr.speech import D, Speech


def test_fit_reload_and_recognize():
    mean = np.zeros((4, D), "f")
    mean[1:] = 1.5
    base = Speech("zh", ["a"], [("啊", (0,), 10)], mean, np.ones_like(mean))
    x = np.repeat(mean[[0, 1, 2, 3, 0]], 10, axis=0)
    path = np.array([0, 1, 2, 3, 0])
    models = list(refine(base, [(x, path)]))
    assert [m.k for m in models] == [2, 4, 8]
    for m in models:
        saved = Speech(base.lang, base.phones, base.entries, mixture=m).dump()
        copy = Speech.load(saved)
        assert copy.entries == base.entries
        assert copy.lang == "zh" and copy.emissions.k == m.k
        np.testing.assert_array_equal(copy.emissions(x), m.quantized()(x))
        assert copy.predict(x) == ["啊"]
    with pytest.raises(ValueError):
        Speech("en", [], base.entries, mixture=Mixture.from_single(base))
    with pytest.raises(ValueError):
        list(refine(base, []))


def test_extend_from_saved_eight_component_seed():
    rng = np.random.default_rng(42)
    mean = rng.normal(size=(8, 4, D)).astype("f")
    seed = Mixture(mean, np.ones_like(mean), np.full((8, 4), 1 / 8))
    model = Speech("zh", ["a"], [("啊", (0,), 10)], mixture=seed)
    base = Speech.load(model.dump())
    original = base.emissions.dump()
    path = np.array([0, 1, 2, 3, 0])
    x = np.repeat(mean[0, path], 6, axis=0)
    examples = [(x, path)]
    extended = list(refine(base, examples, extend=True))
    assert [m.k for m in extended] == [16, 32]
    assert base.emissions.dump() == original
    for mixture in extended:
        saved = Speech(base.lang, base.phones, base.entries, mixture=mixture).dump()
        restored = Speech.load(saved)
        assert restored.entries == base.entries
        np.testing.assert_array_equal(restored.emissions(x), mixture.quantized()(x))
    wrong = Speech(base.lang, base.phones, base.entries, mixture=extended[0])
    with pytest.raises(ValueError, match="eight-component"):
        list(refine(wrong, examples, extend=True))
