import sys

import numpy as np
import pytest

from experiments.cifar.runtime import MODEL_BYTES, Rules, check_images


def test_reject_bad_inputs_before_native_calls():
    with pytest.raises(ValueError, match="model bytes"):
        Rules(b"")
    with pytest.raises(ValueError, match="uint8"):
        check_images(np.zeros((1, 32, 32, 3), np.uint8))
    with pytest.raises(ValueError, match="Empty"):
        check_images(np.zeros((0, 3, 32, 32), np.uint8))


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires Accelerate")
def test_classifier_preserves_biases_and_first_wins_ties():
    model = bytearray(MODEL_BYTES)
    bias = np.frombuffer(model, dtype="<i4", count=100, offset=4 * 224 * 256 * 2 + 289 * 4)
    bias[1] = -123
    bias[[7, 10]] = 44
    rules = Rules(bytes(model))
    image = np.arange(3072, dtype=np.uint8).reshape(1, 3, 32, 32)
    scores = rules.scores(image[:, :, :, ::-1], views=1)
    np.testing.assert_array_equal(scores[0], bias)
    assert scores.argmax(axis=1)[0] == 7
    with pytest.raises(ValueError, match="views"):
        rules.scores(image, views=7)
