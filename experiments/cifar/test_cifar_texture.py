import numpy as np

from experiments.cifar.policy import texture


def test_texture_ignores_absolute_brightness_and_codes_all_eight_neighbors():
    images = np.zeros((3, 3, 32, 32), dtype=np.uint8)
    images[1] = 255
    images[2, :, 9:12, 9:12] = 255
    images[2, :, 10, 10] = 0
    hist = texture(images)[:, -256:]
    np.testing.assert_array_equal(hist[0], hist[1])
    assert hist[0, 0] == 1
    np.testing.assert_allclose(hist[2, 255] ** 2, 1 / 900, rtol=1e-6)
