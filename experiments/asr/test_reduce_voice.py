"""Synthetic checks for Gaussian merging and HLC file preservation."""

import struct
import sys
import zlib

import numpy as np
import pytest

from experiments.asr import listen, reduce_voice
from experiments.asr.fourbit import pack
from experiments.asr.mixture import Mixture


def test_closest_pair_preserves_mass_and_moments_before_quantization():
    mean = np.array([[0, 0], [0, 0.1], [5, 3]], dtype=float)
    var = np.array([[1, 1], [1, 1], [2, 3]], dtype=float)
    weight = np.array([0.2, 0.3, 0.5])
    m, v, w = reduce_voice._merge(mean, var, weight, 2)
    np.testing.assert_allclose(w, [0.5, 0.5])
    np.testing.assert_allclose(m, [[0, 0.06], [5, 3]])
    np.testing.assert_allclose(w @ m, weight @ mean)
    np.testing.assert_allclose(w @ (v + m**2), weight @ (var + mean**2))


def _voice(magic=b"HLC1"):
    rng = np.random.default_rng(0)
    shape = (8, 4, 39)
    mixture = Mixture(rng.normal(size=shape), rng.uniform(0.1, 2, shape), np.full((8, 4), 0.125))
    packed = pack(mixture)
    raw = b"en" + struct.pack("<I", len(packed)) + packed
    if magic == b"HLC2":
        raw += struct.pack("<HBB", 1, 1, 0) + bytes([0x11] * 20)
    raw += struct.pack("<BBh", 1, 1, 200) + b"a\x00"
    return magic + zlib.compress(raw)


@pytest.mark.parametrize("magic", [b"HLC1", b"HLC2"])
def test_reduction_keeps_context_and_lexicon(magic):
    source = _voice(magic)
    blob = reduce_voice.compress(source, 2)
    assert len(blob) < len(source)
    assert blob == reduce_voice.compress(source, 2)
    assert reduce_voice.compress(source, 8) == source
    before = listen.load(source)
    after = listen.load(blob)
    assert after[0] == before[0]
    assert after[2:4] == before[2:4]
    np.testing.assert_array_equal(after[4], before[4])
    mean, _, weights, *context = after[1]
    assert mean.shape == (2, 4, 39)
    np.testing.assert_allclose(weights.sum(0), 1)
    if magic == b"HLC2":
        np.testing.assert_allclose(context[0][0][:, 0], mean[:, 1] + np.float32(0.1))


def test_bad_orders_and_unrecognized_files():
    source = _voice()
    for components in (0, 9):
        with pytest.raises(ValueError, match="components"):
            reduce_voice.compress(source, components)
    with pytest.raises(ValueError, match="HLC"):
        reduce_voice.compress(b"invalid")


def test_cli_never_overwrites_a_voice(tmp_path, monkeypatch):
    source, output = tmp_path / "source.hlc", tmp_path / "reduced.hlc"
    data = _voice()
    source.write_bytes(data)
    monkeypatch.setattr(
        sys, "argv", ["reduce_voice", str(source), str(output), "--components", "1"]
    )
    reduce_voice.main()
    with pytest.raises(FileExistsError):
        reduce_voice.main()
    assert source.read_bytes() == data
    assert output.read_bytes() == reduce_voice.compress(data, 1)
