import numpy as np
import pytest

from hl.optics import locate, paddle_edges, paddle_width


def test_centroid_keeps_dim_pixels_without_counting_the_walls():
    frame = np.zeros((84, 84), dtype=np.uint8)
    frame[:, [4, 79]] = 28
    frame[37, 40] = frame[75, 40] = 110
    assert locate(frame) is None

    frame[60, 4] += 20
    frame[60, 5] = 60
    before = frame.copy()
    assert locate(frame) == pytest.approx((5.25 * 160 / 84, 60.5 * 210 / 84))
    np.testing.assert_array_equal(frame, before)


@pytest.mark.parametrize("start,stop,expected", [(20, 26, 12), (27, 35, 16)])
def test_reads_both_paddle_sizes(start, stop, expected):
    frame = np.zeros((84, 84), dtype=np.uint8)
    frame[76, start:stop] = 110
    assert paddle_width(frame, 28 - expected) == expected


def test_unreliable_edges_retain_the_last_measurement():
    frame = np.zeros((84, 84), dtype=np.uint8)
    assert paddle_width(frame, 12) == 12
    frame[76, 4:12] = 110
    assert paddle_width(frame, 12) == 12
    frame[76, 12:40] = 110
    assert paddle_width(frame, 16) == 16


def test_partially_covered_paddle_edges():
    frame = np.zeros((84, 84), dtype=np.uint8)
    assert paddle_edges(frame) is None
    frame[76, 20:29] = 110
    frame[76, [20, 28]] = 55
    assert paddle_edges(frame) == (39, 54)
