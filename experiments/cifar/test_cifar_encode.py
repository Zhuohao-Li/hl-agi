import numpy as np
import pytest

from experiments.cifar.encode import PAGES, bf16, encode, prices, projection, training_order


def test_partial_precision_and_projection_scaling():
    samples = np.array([0, 1, -2, 1 + 2**-8, 1 + 3 * 2**-8], dtype=np.float32)
    np.testing.assert_array_equal(bf16(samples), [0, 0x3F80, 0xC000, 0x3F80, 0x3F82])
    x = np.diag(np.arange(1, 257, dtype="f"))
    proj = (projection(x).astype(np.uint32) << 16).view(np.float32)
    assert proj.shape == (224, 256)
    assert np.argmax(abs(proj[0])) == 255
    assert np.argmax(abs(proj[-1])) == 32


def test_price_is_inversely_proportional_to_feature_scale():
    example = np.array([1.0, 3.0], dtype=np.float32).reshape(1, 2, 1, 1)
    assert prices(example).item() == pytest.approx(1024 * 1.3 / np.sqrt(PAGES * 64))
    np.testing.assert_allclose(prices(example * 2), prices(example) / 2)


def test_holdout_is_at_end_in_original_file_order():
    labels = np.tile(np.arange(3), 60)
    expected = np.arange(180)
    np.testing.assert_array_equal(training_order(labels), expected)
    with pytest.raises(ValueError, match="Calibration"):
        encode(np.zeros((1, 3, 32, 32), np.uint8), 1)
