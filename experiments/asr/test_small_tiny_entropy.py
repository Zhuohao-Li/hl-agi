"""Compact English entropy lanes preserve legacy streams and decoded scores."""

from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_en_entropy as codec


@pytest.mark.parametrize("n", [1, 511, 512, 513, 16003])
def test_tiny_lane_boundary_and_corruption(n):
    rng = np.random.default_rng(61)
    ctx = rng.integers(0, 7, n, dtype="i4")
    symbol = rng.integers(0, 256, n, dtype="i4")
    symbol[ctx == 0] = 255
    blob = codec._encode(symbol, ctx, block=512)
    np.testing.assert_array_equal(codec._decode(blob, ctx, block=512), symbol)
    with pytest.raises(ValueError):
        codec._decode(blob + bytes(2), ctx, block=512)


def test_tiny_flag_dispatches_and_legacy_output_stays_unchanged():
    # Every prefix has one follower. Both history and suffix indexing
    # must survive when the number of states exceeds the 512 lane count.
    n = 1107
    ids = np.arange(1, n + 1, dtype="u2")
    first = (ids, np.full(n, -6.25, "f4"), None, None)
    levels = [first]
    for order in (2, 3, 4):
        words = (np.arange(n, dtype="u2") + order) % n
        cost = np.full(n, -0.5 * order, "f4")
        levels.append((words, cost, np.ones(n, "i4"), np.full(n, -0.25, "f4")))
    legacy = codec.encode_body(levels, ids)
    assert legacy == codec.encode_body(levels, ids, compact=False)
    compact = codec.encode_body(levels, ids, compact=True)
    assert compact[0] == (legacy[0] | 128) == 132
    assert len(compact) < len(legacy)
    for blob in (legacy, compact):
        stream = BytesIO(blob)
        restored = codec.decode_body(stream, first, ids)
        assert stream.read() == b""
        for expected, actual in zip(levels[1:], restored[1:], strict=True):
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a, b)
    for invalid in (0, 9, 128, 137):
        with pytest.raises(ValueError, match="quantization"):
            codec.decode_body(BytesIO(bytes([invalid])), first, ids)
