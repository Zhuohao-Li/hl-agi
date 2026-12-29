"""Fit signed votes on page-major int8 features with optional gaps between pages."""

import ctypes as ct
from functools import cache

import numpy as np

from .runtime import build

_Progress = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_int)


@cache
def _library():
    return build("learn.cpp")


def _validate(features):
    if (
        features.dtype != np.int8
        or features.ndim != 4
        or features.shape[2:] != (64, 16)
        or not 1 <= features.shape[0] <= 289
        or not 1 <= features.shape[1] <= 50000
        or not features[0].flags.c_contiguous
        or (len(features) > 1 and features.strides[0] < features[0].nbytes)
    ):
        raise ValueError("expected int8[1..289, 1..50000, 64, 16] with contiguous pages")
    return (*features.shape[:2], features.strides[0] if len(features) > 1 else features[0].nbytes)


def fit(features, labels, *, passes=3, callback=None, library=None):
    """Return uint8 codes[P,64,100] and int32 bias[100] for fresh training.

    The low four bits select a measurement, bit four negates its vote.
    A callback receives (epoch, page, accepted, bits_per_label, correct),
    using one-based epoch and page numbers. Return False to stop early.
    For a page-major np.memmap, features[:, :45000] trains only on the
    first 45,000 images per page without copying or reading held-out rows.
    Loss is cross-entropy in bits, not a compressed stream's byte count.
    """
    pages, size, stride = _validate(features)
    labels = np.ascontiguousarray(labels)
    if labels.dtype != np.uint8 or labels.shape != (size,) or labels.max() >= 100:
        raise ValueError("expected uint8 labels in [0, 99], one per image")
    if not isinstance(passes, int) or not 1 <= passes < 2**31 - 1:
        raise ValueError("expected a positive pass count")

    codes = np.empty((pages, 64, 100), dtype=np.uint8)
    bias = np.empty(100, dtype=np.int32)
    if library is None:
        library = _library()
    train = library.fit_rules
    train.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_size_t,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        _Progress,
    ]
    train.restype = ct.c_int
    errors = []

    @_Progress
    def notify(epoch, page, accepted, bits, correct):
        if callback is None:
            return 0
        try:
            return int(callback(epoch, page, bool(accepted), bits, correct) is False)
        except BaseException as error:  # noqa: BLE001 - re-raise outside the ctypes callback
            errors.append(error)
            return 1

    status = train(
        features.ctypes.data,
        labels.ctypes.data,
        pages,
        size,
        stride,
        passes,
        codes.ctypes.data,
        bias.ctypes.data,
        notify,
    )
    if errors:
        raise errors[0]
    if status < 0:
        raise RuntimeError(f"fit_rules failed ({status})")
    return codes, bias


def scores(features, codes, bias, *, library=None):
    """Return exact integer class scores on the selected rows of each page."""
    pages, size, stride = _validate(features)
    codes = np.ascontiguousarray(codes)
    bias = np.ascontiguousarray(bias)
    if codes.shape != (pages, 64, 100) or codes.dtype != np.uint8 or codes.max() > 31:
        raise ValueError("invalid five-bit codes")
    if (
        bias.shape != (100,)
        or bias.dtype != np.int32
        or np.any(np.abs(bias.astype(np.int64)) > 2**30)
    ):
        raise ValueError("invalid class bias")
    if library is None:
        library = _library()
    evaluate = library.score_rules
    evaluate.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    evaluate.restype = ct.c_int
    result = np.empty((size, 100), dtype=np.int32)
    status = evaluate(
        features.ctypes.data,
        pages,
        size,
        stride,
        codes.ctypes.data,
        bias.ctypes.data,
        result.ctypes.data,
    )
    if status:
        raise RuntimeError(f"score_rules failed ({status})")
    return result
