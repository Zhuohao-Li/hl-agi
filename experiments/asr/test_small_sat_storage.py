import bz2
import lzma
import struct
import zlib

import numpy as np
import pytest

from experiments.asr import small_sat_storage as predictor
from experiments.asr import small_storage as codec


def _sat(n):
    def number(v):
        return struct.pack("<Bi", 4, v)

    # Five mixtures of varying length. Odd dimensions test partial bytes.
    header = b"<DIMENSION> " + number(3) + b"<NUMPDFS> " + number(5)
    data = b"SAT1\x0c" + (number(1) + b"x") * 4 + number(len(header)) + header
    counts = [1, 4, 2, n, 2]
    data += b"".join(map(number, counts)) + bytes(sum(counts) * 8)
    values = np.resize(np.array([-32768, 32767, -1, 1, 0], "<i2"), sum(counts) * 3 * 4)
    return data + values.view("u1").reshape(-1, 2).T.tobytes()


@pytest.mark.parametrize("n", [2, 53])
def test_integer_prediction_handles_extreme_residuals(n):
    original = _sat(n)
    packed = predictor.transform(original)
    assert predictor.transform(packed, inverse=True) == original
    with pytest.raises(ValueError, match="Truncated"):
        predictor.transform(packed[:-1], inverse=True)
    with pytest.raises(ValueError, match="Trailing"):
        predictor.transform(original + b"!")
    name = "acoustic/zh.sat"
    seed = zlib.compress(original)
    assert codec.restore(name, codec.store(name, seed)) == seed


def test_relative_prediction_preserves_escapes_and_weights():
    # Identical header to SAT1 except for two step sizes and a reserved byte.
    width = 1 + 4 + 2 + 53 + 2
    prefix = _sat(53)[5 : -(8 + 4 * 3 * 2) * width]
    weights = np.arange(2 * width, dtype="<f4").tobytes()
    v = np.resize(np.array([-32767, 32767, -128, -127, 0, 127, 128], "i4"), width * 3 * 4)
    raw = b"SAT2" + struct.pack("<HHB", 24, 48, 0) + prefix + weights
    raw += np.where(abs(v) <= 127, v, -128).astype("i1").tobytes()
    raw += v[abs(v) > 127].astype("<i2").tobytes()
    packed = predictor.transform(raw)
    assert packed.startswith(predictor.RELATIVE)
    assert predictor.transform(packed, inverse=True) == raw
    name = "acoustic/en.sat"
    stored = codec._MAGIC + lzma.compress(packed)
    assert codec.restore(name, stored) == bz2.compress(raw)
    assert codec.restore(name, codec.store(name, bz2.compress(raw))) == bz2.compress(raw)
    with pytest.raises(ValueError, match="Truncated"):
        predictor.transform(raw[:-1])
    with pytest.raises(ValueError, match="Trailing"):
        predictor.transform(packed + b"!", inverse=True)
    unknown = bz2.compress(b"other")
    assert codec.store(name, unknown) == unknown
