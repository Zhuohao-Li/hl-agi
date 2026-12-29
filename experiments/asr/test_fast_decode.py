import numpy as np
import pytest

from experiments.asr.decode import decode as reference
from experiments.asr.fast_decode import decode


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matches_reference(dtype):
    rng = np.random.default_rng(6789)
    for case in range(500):
        n = int(rng.integers(1, 13))
        words = [tuple(rng.integers(n, size=rng.integers(1, 7))) for _ in range(rng.integers(25))]
        sil = int(rng.integers(n))
        cost = rng.normal(size=(rng.integers(40), n)).astype(dtype)
        penalty = rng.normal(size=len(words))
        if case % 2 == 0:  # frequent ties
            cost = np.rint(cost)
            penalty = np.rint(penalty)
        cost[rng.random(cost.shape) < 0.1] = np.inf
        penalty[rng.random(penalty.shape) < 0.1] = np.inf
        args = (cost[::-1], words, penalty[::-1], sil)
        try:
            expected = reference(*args)
        except ValueError as error:
            with pytest.raises(ValueError, match=str(error)):
                decode(*args)
        else:
            assert decode(*args) == expected


def test_keep_double_precision_and_nonzero_silence():
    assert decode([[1.0, 1.0 + 1e-12]], [(0,)], [0], silence=1) == [0]
    assert decode(np.zeros((4, 2)), [(0,), (0,)], [-1, -1], silence=1) == [0] * 4


def test_impossible_and_malformed_inputs():
    for invalid in (np.nan, -np.inf):
        with pytest.raises(ValueError, match="invalid"):
            decode([[invalid]], [], [])
    with pytest.raises(ValueError, match="finite"):
        decode([[np.inf]], [], [])
    with pytest.raises(ValueError, match="state"):
        decode([[0]], [(-1,)], [1])
    with pytest.raises(ValueError, match="state"):
        decode([[0]], [(2**32,)], [1])
