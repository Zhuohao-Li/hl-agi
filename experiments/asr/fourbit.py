"""Fixed four-bit codebooks for compact diagonal Gaussian mixtures."""

import struct

import numpy as np

from .mixture import Mixture

_HEADER = struct.Struct("<HHH")  # components, states, features
# Denser mean levels near zero. Log variance starts near log(0.1), the
# training floor. Both grids and their decision boundaries use float16.
_MEAN = (0.5 * np.sinh(2.4 * np.linspace(-1, 1, 16))).astype(np.float16)
_LOG_VAR = np.linspace(-2.3, 1.0, 16).astype(np.float16)


def _indices(values, levels):
    return np.searchsorted((levels[1:] + levels[:-1]) / 2, values, side="right")


def pack(mixture: Mixture) -> bytes:
    """Pack all means followed by log variances, then one byte per log weight."""
    header = _HEADER.pack(mixture.k, mixture.s, mixture.d)
    mean = _indices(mixture.mean, _MEAN)
    var = _indices(np.log(mixture.variance), _LOG_VAR)
    # Concatenate before pairing so even odd-sized tensors need no padding.
    codes = np.concatenate((mean.ravel(), var.ravel())).astype(np.uint8)
    pairs = codes[::2] | (codes[1::2] << 4)
    weight = np.rint(-np.log(mixture.weight) * 30).clip(0, 255).astype(np.uint8)
    return header + pairs.tobytes() + weight.tobytes()


def unpack(data: bytes) -> Mixture:
    """Restore float32 costs and normalize component probabilities per state."""
    if len(data) < _HEADER.size:
        raise ValueError("Missing four-bit mixture header")
    k, s, d = _HEADER.unpack_from(data)
    if min(k, s, d) == 0 or len(data) != _HEADER.size + k * s * (d + 1):
        raise ValueError("Invalid four-bit mixture dimensions or length")
    raw = np.frombuffer(data, dtype=np.uint8, offset=_HEADER.size)
    pairs = raw[: k * s * d]
    mean, var = np.column_stack((pairs & 15, pairs >> 4)).reshape(2, k, s, d)
    weight = np.exp(-raw[-k * s :].reshape(k, s).astype("f") / 30)
    return Mixture(
        _MEAN[mean].astype("f"),
        np.exp(_LOG_VAR[var].astype("f")),
        weight / weight.sum(axis=0),
    )
