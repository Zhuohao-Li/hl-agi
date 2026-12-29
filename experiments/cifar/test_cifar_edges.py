import numpy as np

from experiments.cifar.policy import color, edges


def test_edges_separate_identical_average_colors():
    pair = np.zeros((2, 3, 32, 32), dtype=np.uint8)
    pair[0, :, :, :4] = pair[1, :, :4, :] = 255
    pair[0] = np.tile(pair[0, :, :, :8], (1, 1, 4))
    pair[1] = np.tile(pair[1, :, :8, :], (1, 4, 1))
    averages = color(pair)
    np.testing.assert_array_equal(averages[0], averages[1])
    features = edges(pair)
    assert features.shape == (2, 336)
    np.testing.assert_array_equal(features[:, :48], averages)
    assert not np.allclose(features[0], features[1])
