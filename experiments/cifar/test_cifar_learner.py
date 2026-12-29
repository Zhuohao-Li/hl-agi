"""Synthetic checks for the vote learner. No dataset or trained model needed."""

import sys

import numpy as np
import pytest

from experiments.cifar.learner import fit, scores

native = pytest.mark.skipif(sys.platform != "darwin", reason="requires Accelerate")


def reference(features, codes, bias):
    result = np.broadcast_to(bias, (features.shape[1], 100)).copy()
    for page, rules in zip(features, codes, strict=True):
        for group, row in enumerate(rules):
            value = page[:, group][:, row & 15].astype(np.int32)
            result += np.where(row < 16, value, -value)
    return result


@native
def test_monotone_loss_matches_integer_votes():
    x = np.random.default_rng(5).integers(-20, 21, (2, 1100, 64, 16), dtype=np.int8)
    y = np.tile(np.arange(100, dtype=np.uint8), 11)
    events = []
    codes, bias = fit(x, y, callback=lambda *event: events.append(event))
    assert codes.shape == (2, 64, 100) and codes.max() < 32
    assert [(e, p) for e, p, *_ in events] == [(e, p) for e in (1, 2, 3) for p in (1, 2)]
    losses = [e[3] for e in events]
    assert np.all(np.diff(losses) <= 0)
    assert losses[-1] < np.log2(100)
    expected = reference(x, codes, bias)
    np.testing.assert_array_equal(scores(x, codes, bias), expected)
    assert events[-1][-1] == np.sum(expected.argmax(1) == y)
    log_scores = expected / 1024.0
    bits = np.log2(np.exp2(log_scores).sum(1)) - log_scores[np.arange(len(y)), y]
    assert losses[-1] == pytest.approx(bits.mean(), abs=1e-6)


@native
def test_only_selected_memmap_rows_are_used(tmp_path):
    shape = (3, 137, 64, 16)
    path = tmp_path / "features"
    np.random.default_rng(723).integers(-127, 128, shape, dtype=np.int8).tofile(path)
    mapped = np.memmap(path, mode="r", dtype=np.int8, shape=shape)
    train = mapped[:, :100]
    query = mapped[:, 100:]
    assert not train.flags.c_contiguous and not query.flags.c_contiguous
    y = np.arange(100, dtype=np.uint8)
    codes, bias = fit(train, y, passes=1)
    expected = fit(train.copy(), y, passes=1)
    np.testing.assert_array_equal(codes, expected[0])
    np.testing.assert_array_equal(bias, expected[1])
    np.testing.assert_array_equal(scores(query, codes, bias), reference(query, codes, bias))


@native
def test_early_stop_and_callback_failure():
    x = np.zeros((2, 8, 64, 16), dtype=np.int8)
    y = np.zeros(8, dtype=np.uint8)
    y[1::2] = 1
    x[:, ::2, :, 7] = 80
    x[:, 1::2, :, 7] = -80
    codes, bias = fit(x, y, callback=lambda *_: False)
    assert not codes[1].any()
    np.testing.assert_array_equal(scores(x, codes, bias).argmax(1), y)

    def cancel(*_):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        fit(x, y, callback=cancel)


def test_invalid_buffer_layouts_and_labels():
    x = np.zeros((2, 8, 64, 16), dtype=np.int8)
    y = np.arange(8, dtype=np.uint8)
    for bad in (x[:, ::2], x[::-1], x[..., ::-1], x.astype(np.uint8)):
        with pytest.raises(ValueError, match="contiguous pages"):
            fit(bad, y)
    for bad in (y[:-1], y.astype(int), y + 100):
        with pytest.raises(ValueError, match="labels"):
            fit(x, bad)
