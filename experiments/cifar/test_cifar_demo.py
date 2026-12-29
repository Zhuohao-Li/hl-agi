import numpy as np
from PIL import Image

from experiments.cifar.demo import read_image
from experiments.cifar.policy import predict, scores


def test_read_image_center_crops_and_keeps_channel_order(tmp_path):
    file = tmp_path / "picture.png"
    image = Image.new("RGB", (96, 32), "black")
    image.paste("red", (32, 0, 64, 32))
    image.save(file)
    sample = read_image(file)
    assert sample.shape == (3, 32, 32)
    assert np.all(sample[0] == 255) and not sample[1:].any()


def test_scores_and_top1_agree():
    sample = np.zeros((2, 3, 32, 32), dtype=np.uint8)
    weights = np.zeros((49, 100), dtype=np.float32)
    weights[-1, 42] = 1.5
    output = scores(sample, weights, "color")
    assert output.shape == (2, 100)
    assert output[:, 42].tolist() == [1.5, 1.5]
    np.testing.assert_array_equal(output.argmax(axis=1), predict(sample, weights, "color"))


def test_corrupt_weight_fails_instead_of_selecting_a_class():
    import pytest

    weights = np.zeros((49, 100), dtype=np.float32)
    weights[-1, 42] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        predict(np.zeros((1, 3, 32, 32), dtype=np.uint8), weights, "color")
