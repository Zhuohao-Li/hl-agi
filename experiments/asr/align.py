"""Minimum-cost frame labels for a known transcript, with optional silence."""

import ctypes as ct
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


@cache
def _kernel():
    # Load before removing the temporary shared library. All working memory
    # is per call, so concurrent alignments can share the native function.
    source = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="asr-align-") as directory:
        lib = Path(directory) / "align.so"
        flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", flag, source, "-o", lib], check=True)
        kernel = ct.CDLL(str(lib)).align_path
    ptr, size = ct.c_void_p, ct.c_size_t
    kernel.argtypes = [ptr, size, size, ptr, size, ptr, ptr, ptr]
    kernel.restype = ct.c_bool
    return kernel


def align(cost: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Minimize summed frame costs over all valid durations of a state path.

    Each nonzero position must consume at least one frame, even if two
    positions have the same ID. Zero denotes optional silence. Infinite
    positive costs forbid a label. Return one int32 state ID per frame.
    """
    cost = np.ascontiguousarray(cost, dtype=np.float32)
    path = np.asarray(path)
    if cost.ndim != 2 or path.ndim != 1:
        raise ValueError("expected a (frames, states) cost matrix and a 1D path")
    frames, states = cost.shape
    if not len(path):
        if frames:
            raise ValueError("empty path cannot consume frames")
        return np.empty(0, dtype=np.int32)
    if path.dtype.kind not in "iu" or path.min() < 0 or path.max() >= states:
        raise ValueError("path must contain valid integer state IDs")
    path = np.ascontiguousarray(path, dtype=np.int32)
    if np.any((path[1:] == 0) & (path[:-1] == 0)):
        raise ValueError("consecutive silence positions are not supported")
    if frames < np.count_nonzero(path):
        raise ValueError("too few frames for the required states")
    if not (cost > -np.inf).all():
        raise ValueError("cost must not contain NaN or negative infinity")

    labels = np.empty(frames, dtype=np.int32)
    if frames:
        scores = np.empty((2, len(path)), dtype=np.float64)
        back = np.empty((frames, len(path)), dtype=np.uint8)
        ok = _kernel()(
            cost.ctypes.data,
            frames,
            states,
            path.ctypes.data,
            len(path),
            scores.ctypes.data,
            back.ctypes.data,
            labels.ctypes.data,
        )
        if not ok:
            raise ValueError("no finite alignment")
    return labels
