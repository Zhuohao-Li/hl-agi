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
