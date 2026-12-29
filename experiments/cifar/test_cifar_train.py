import numpy as np

from experiments.cifar.policy import color, predict
from experiments.cifar.train import fit


def test_tiles_do_not_mix_channels_or_positions():
    images = np.zeros((2, 3, 32, 32), dtype=np.uint8)
    images[0, 2, 8:16, 24:32] = 255
    features = color(images)
    assert features.dtype == np.float32
    assert features.shape == (2, 48)
    assert features[0, 32 + 4 + 3] == 1.0
    assert np.sum(features != -1.0) == 1


def test_ridge_predicts_from_saved_rules(tmp_path):
    images = np.zeros((4, 3, 32, 32), dtype=np.uint8)
    images[::2, 1] = 255
    labels = np.array([0, 1, 0, 1])
    weights = fit(color(images), labels, classes=2)
    path = tmp_path / "rules.npy"
    np.save(path, weights, allow_pickle=False)
    predictions = predict(images, np.load(path, allow_pickle=False), "color")
    np.testing.assert_array_equal(predictions, labels)
