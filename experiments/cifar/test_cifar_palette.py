import numpy as np

from experiments.cifar.policy import palette


def test_palette_counts_pixels_separately_for_each_image():
    images = np.zeros((2, 3, 32, 32), dtype=np.uint8)
    images[0, :, :, :16] = 255
    images[1] = 128
    hist = palette(images)[:, -512:]
    np.testing.assert_allclose(hist[0, [0, 511]], np.sqrt(0.5))
    assert hist[1, 4 * 64 + 4 * 8 + 4] == 1
    np.testing.assert_allclose(np.sum(hist**2, axis=1), 1)
