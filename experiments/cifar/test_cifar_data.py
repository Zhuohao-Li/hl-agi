import numpy as np
import pytest

from experiments.cifar.data import decode, development_mask, load


def test_binary_labels_and_channel_order():
    sample = bytes([5, 29]) + bytes([1]) * 1024 + bytes([2]) * 1024 + bytes([3]) * 1024
    images, labels = decode(sample, 1)
    assert labels.tolist() == [29]
    assert images.shape == (1, 3, 32, 32)
    assert images[0, :, 0, 0].tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        decode(sample[:-1], 1)


def test_archive_rejected_before_parsing(tmp_path):
    file = tmp_path / "invalid"
    file.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="Invalid CIFAR-100"):
        load("train", file)


def test_development_split_keeps_class_order():
    labels = np.array([1, 0, 1, 1, 0, 0, 1])
    mask = development_mask(labels, 2)
    assert np.flatnonzero(mask).tolist() == [3, 4, 5, 6]
    with pytest.raises(ValueError):
        development_mask(labels, 3)
