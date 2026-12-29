import numpy as np
import pytest

from experiments.cifar.compare import counts


def test_per_class_pairs_capture_regressions_even_when_accuracy_ties():
    truth = np.array([0, 0, 1, 1])
    previous = np.array([0, 1, 0, 1])
    current = np.array([0, 0, 0, 0])
    hits, fixed, lost = counts(truth, current, previous)
    assert hits[:2].tolist() == [2, 0]
    assert fixed[:2].tolist() == [1, 0]
    assert lost[:2].tolist() == [0, 1]
    with pytest.raises(ValueError):
        counts(truth, current[:-1], previous)
