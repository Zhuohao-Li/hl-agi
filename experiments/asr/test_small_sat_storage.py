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
