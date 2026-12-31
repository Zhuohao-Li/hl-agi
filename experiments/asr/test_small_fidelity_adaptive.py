"""Compressed E8 metadata, integer residuals and materialized models agree."""

from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_acoustic as sat
from experiments.asr import small_fidelity as codec
from experiments.asr.test_small_fidelity import _model


@pytest.mark.parametrize("single", [False, True])
def test_grid_exactness(single):
    counts = np.array([1] if single else [1, 2, 3, 2])
    if single:
        weights = np.ones((2, 1), "<f4")
    else:
        a = np.float32(1e-7)
        weights = np.array(
            [
                [1, 0.125, 0.875, 0.5, 0.25, 0.25, a, 1 - a],
                [1, 0.625, 0.375, 0.75, 0.125, 0.125, 1 - a, a],
            ],
            "<f4",
        )
    for flag, raw in enumerate(codec._weight_options(weights, counts)):
        assert raw[0] == flag
        buf = BytesIO(raw)
        actual = codec._weights(buf, counts)
        assert not buf.read()
        assert actual.tobytes() == weights.tobytes()
        with pytest.raises(ValueError):
            codec._weights(BytesIO(raw[:-1]), counts)


@pytest.mark.parametrize("n", [1, 23, 1025])
def test_dynamic_e8_residuals(n):
    rng = np.random.default_rng(n)
    x = rng.integers(-300, 301, (32, n), dtype="i4")
    x[0, 0], x[1, 0] = -32768, 32767
    x[2:5] = 0
    counts = np.array([n], "i4")
    w = np.full((2, n), 1 / n, "<f4")
    data = codec._adaptive_encode(x, counts, w)
    recovered = codec._adaptive_decode(data, len(x), counts, w)
    np.testing.assert_array_equal(recovered, x)
    for bad in [data[:-1], data + b"junk"]:
        with pytest.raises(ValueError):
            codec._adaptive_decode(bad, len(x), counts, w)


def test_e8_both_archives_equal(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    for name in sat._SIDE:
        (src / name).write_bytes(name.encode())
    for name, offset in zip(sat._MODELS, [0.1, 0.2], strict=True):
        (src / name).write_bytes(_model(offset))
    choices = {}
    make = codec._make_model

    def capture(tag, *args):
        choices[tag] = make(tag, *args)
        return choices[tag]

    monkeypatch.setattr(codec, "_make_model", capture)
    packed = codec.pack(src, 64, 112)
    assert set(choices) == {b"PRD2", b"PRD3"}
    assert packed == min(choices.values(), key=len)
    assert codec.expand(choices[b"PRD2"]) == codec.expand(choices[b"PRD3"])
    src.rename(tmp_path / "unused")
    for tag, val in choices.items():
        output = tmp_path / tag.decode()
        sat.unpack(val, output)
        with pytest.raises(ValueError):
            sat.unpack(val[:-1], tmp_path / "bad")
    for name in sat._SIDE + sat._MODELS:
        assert (tmp_path / "PRD2" / name).read_bytes() == (tmp_path / "PRD3" / name).read_bytes()
