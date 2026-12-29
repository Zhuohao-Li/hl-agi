import sys

import numpy as np
import pytest

from experiments.cifar.encode import PAGES
from experiments.cifar.fit_rules import serialize
from experiments.cifar.runtime import MODEL_BYTES, Rules


def test_little_endian_rule_layout_and_range_checks():
    basis = np.zeros((4, 224, 256), np.uint16)
    scales = np.ones(PAGES, np.float32)
    bias = np.arange(100, dtype=np.int32)
    codes = np.zeros((PAGES, 64, 100), np.uint8)
    basis[0, 35, 67] = 0x3F80
    codes[-1, -1, -1] = 31
    payload = serialize(basis, scales, bias, codes)
    offset = 2 * (10 * 1024 + 3 * 32 + 3)
    assert payload[offset : offset + 2] == bytes([128, 63])
    assert len(payload) == MODEL_BYTES and payload[-1] == 248
    codes[0, 0, 0] = 32
    with pytest.raises(ValueError, match="5-bit"):
        serialize(basis, scales, bias, codes)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires Accelerate")
def test_zero_projections_preserve_scores_after_serialization():
    basis = np.zeros((4, 224, 256), np.uint16)
    bias = np.arange(100, dtype=np.int32)
    codes = np.full((PAGES, 64, 100), 31, np.uint8)
    data = serialize(basis, np.ones(PAGES), bias, codes)
    scores = Rules(data).scores(np.full((1, 3, 32, 32), 255, dtype=np.uint8), views=1)
    np.testing.assert_array_equal(scores[0], bias)
