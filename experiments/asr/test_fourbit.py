"""Check the four-bit acoustic representation without fitting a corpus."""

import numpy as np
import pytest

from experiments.asr.fourbit import pack, unpack
from experiments.asr.mixture import Mixture


def test_all_codes_in_order_and_limits():
    mean = (0.5 * np.sinh(np.linspace(-2.4, 2.4, 16))).reshape(1, 1, 16)
    var = np.exp(np.linspace(1, -2.3, 16)).reshape(1, 1, 16)
    model = Mixture(mean, var, [[1]])
    blob = pack(model)
    assert blob[6:] == bytes.fromhex("10 32 54 76 98 ba dc fe ef cd ab 89 67 45 23 01 00")
    restored = unpack(blob)
    np.testing.assert_allclose(restored.mean, mean, atol=0.002)
    np.testing.assert_allclose(restored.variance, var, rtol=0.002)
    assert pack(restored) == blob


def test_odd_dimensions_share_the_middle_byte_and_clip_outliers():
    model = Mixture([[[-100, 0, 100]]], [[[0.001, 1, 100]]], [[1]])
    blob = pack(model)
    assert len(blob) == 6 + 3 + 1
    assert blob[7] == 0x0F  # Maximum mean followed by minimum log variance.
    restored = unpack(blob)
    assert np.isfinite(restored(np.zeros((1, 3)))).all()
    assert pack(restored) == blob


def test_weight_precision_and_production_size():
    shape = (4, 169, 39)
    weight = np.repeat([[0.001], [0.099], [0.3], [0.6]], shape[1], axis=1)
    model = Mixture(np.zeros(shape), np.ones(shape), weight)
    blob = pack(model)
    assert len(blob) == 27046
    restored = unpack(blob)
    np.testing.assert_allclose(restored.weight, weight, rtol=0.03)
    np.testing.assert_allclose(restored.weight.sum(axis=0), 1)
    assert restored(np.ones((10, 39))).shape == (10, 169)
    for broken in (b"", b"\x00" * 6, blob[:-1], blob + b"X"):
        with pytest.raises(ValueError):
            unpack(broken)
