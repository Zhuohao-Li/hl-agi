"""Native word-loop search with the same prefix tree and tie rules as decode.py."""

import ctypes as ct
import subprocess
import sys
from functools import cache, lru_cache
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .decode import _tree


@cache
def _kernel():
    source = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="asr-decode-") as directory:
        lib = Path(directory) / "decode.so"
        flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", flag, source, "-o", lib], check=True)
        fn = ct.CDLL(str(lib)).word_path
    fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 4 + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


@lru_cache(maxsize=2)
def _arrays(words, silence, states):
    parent, state, ends = _tree(words, silence)
    if state.min() < 0 or state.max() >= states:
        raise ValueError("word state outside cost matrix")
    if max(len(parent), len(ends), states) > np.iinfo(np.int32).max:
        raise ValueError("dictionary too large")
    return tuple(np.ascontiguousarray(a, dtype=np.int32) for a in (parent, state, ends))


def decode(cost, words, penalty, silence=0):
    """Return minimum-cost word IDs. A C++17 compiler is needed on first use."""
    cost = np.require(cost, dtype=np.float64, requirements=["C", "A"])
    penalty = np.require(penalty, dtype=np.float64, requirements=["C", "A"])
    silence = index(silence)
    if cost.ndim != 2 or not 0 <= silence < cost.shape[1]:
        raise ValueError("expected frame costs [time, states] with a valid silence state")
    if penalty.shape != (len(words),):
        raise ValueError("expected one penalty per word")
    if not (cost > -np.inf).all() or not (penalty > -np.inf).all():
        raise ValueError("invalid cost or penalty")
    if len(cost) > np.iinfo(np.int32).max:
        raise ValueError("utterance too long")
    paths = tuple(tuple(map(index, w)) for w in words)
    parent, state, ends = _arrays(paths, silence, cost.shape[1])
    output = np.empty(len(cost), dtype=np.int32)
    n = _kernel()(
        *(a.ctypes.data for a in (parent, state, ends, cost, penalty)),
        *cost.shape,
        len(parent),
        len(ends),
        output.ctypes.data,
    )
    if n == -1:
        raise ValueError("no finite path covers the utterance")
    if n < 0:
        raise MemoryError("decoder workspace allocation failed")
    return output[:n].tolist()
