"""Lossless E8 packing retains both the SAT and alignment model files."""

from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_acoustic, small_lattice
from experiments.asr.test_small_lattice import _synthetic


@pytest.mark.parametrize("dim", [3, 8, 40])
def test_smallest_payload_and_exact_restoration(tmp_path, monkeypatch, dim):
    encode = small_lattice._encode
    candidates = {}

    def capture(tag, *args):
        candidates[tag] = encode(tag, *args)
        return candidates[tag]

    monkeypatch.setattr(small_lattice, "_encode", capture)
    source = _synthetic(tmp_path / "src", dim)
    packed = small_lattice.pack(source, full_shrink=True)
    assert set(candidates) == ({b"GMC4", b"GMC5", b"GMC6"} if not dim % 8 else {b"GMC4"})
    assert packed == min(candidates.values(), key=len)
    source.rename(tmp_path / "unused")
    expected = None
    for tag, data in candidates.items():
        out = tmp_path / tag.decode()
        small_acoustic.unpack(data, out)
        result = {p.name: p.read_bytes() for p in out.iterdir()}
        assert set(result) == set(small_acoustic._SIDE + small_acoustic._MODELS)
        if expected is None:
            expected = result
        else:
            assert expected == result
        for bad in (data[:-1], data + b"extra"):
            with pytest.raises(ValueError):
                small_acoustic.unpack(bad, tmp_path / "corrupt")
            assert not (tmp_path / "corrupt").exists()


@pytest.mark.parametrize("n", [1, 13, 1025])
@pytest.mark.parametrize("adaptive", [False, True])
def test_exact_odd_and_wide_codes(n, adaptive):
    rng = np.random.default_rng(n)
    counts = np.array([n], "i4")
    lw = rng.integers(0, 256, (2, n), dtype="u1")
    codes = rng.integers(-70, 70, (4, 16, n), dtype="i2")
    codes[:2, 7, 0] = [-32767, 32767]
    codes[:2, 0, 0] = [32767, -32767]
    codes[0, 15, 0] = -32766
    original = codes.copy()
    meta = BytesIO()
    data = small_lattice._compact(meta, counts, lw, codes, adaptive=adaptive)
    restored = small_lattice._expand(
        BytesIO(meta.getvalue()), BytesIO(data), counts, lw, 16, adaptive=adaptive
    )
    np.testing.assert_array_equal(restored, original)
    np.testing.assert_array_equal(codes, original)
    with pytest.raises(ValueError):
        small_lattice._expand(
            BytesIO(meta.getvalue()), BytesIO(data + b"bad"), counts, lw, 16, adaptive=adaptive
        )
