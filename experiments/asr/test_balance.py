import numpy as np
import pytest

from experiments.asr.balance import penalties


def test_frequency_and_length_are_charged_at_different_rates():
    p = np.array([41.0, 74.0])
    assert penalties("zh", ["大", "大 学"], p).tolist() == [40, 70]
    assert penalties("en", ["I", "I am"], [14, 19]).tolist() == [12, 12]
    assert p.tolist() == [41, 74]
    with pytest.raises(ValueError):
        penalties("zh", ["人"], [10, 10])
