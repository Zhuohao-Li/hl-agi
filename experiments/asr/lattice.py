"""Word exits for rescoring and distinct transcripts from a pruned word lattice."""

import ctypes as ct
import subprocess
import sys
from functools import cache
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .fast_decode import _arrays


@cache
def _kernel():
    source = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="asr-lattice-") as directory:
        lib = Path(directory) / "lattice.so"
        flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", flag, source, "-o", lib], check=True)
        kernel = ct.CDLL(str(lib))
    kernel.word_arcs.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 5 + [ct.c_void_p] * 4
    kernel.lattice_nbest.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p] * 3
    return kernel


def _scan(cost, words, penalty, n, silence):
    n, silence = index(n), index(silence)
    cost = np.require(cost, dtype=np.float64, requirements=["C", "A"])
    penalty = np.require(penalty, dtype=np.float64, requirements=["C", "A"])
    if cost.ndim != 2 or not 0 <= silence < cost.shape[1]:
        raise ValueError("expected frame costs [time, states] with a valid silence state")
    if penalty.shape != (len(words),):
        raise ValueError("expected one penalty per word")
    if not (cost > -np.inf).all() or not (penalty > -np.inf).all():
        raise ValueError("invalid cost or penalty")
    if n < 1 or (len(cost) + 1) * n > np.iinfo(np.int32).max:
        raise ValueError("expected positive n and lattice size within int32 range")
    paths = tuple(tuple(map(index, w)) for w in words)
    parent, state, ends = _arrays(paths, silence, cost.shape[1])
    start = np.full((len(cost), n), -1, dtype=np.int32)
    ids = np.full_like(start, -1)
    total = np.full(start.shape, np.inf)
    best = np.empty(len(cost) + 1)
    status = _kernel().word_arcs(
        *(a.ctypes.data for a in (parent, state, ends, cost, penalty)),
        *cost.shape,
        len(parent),
        len(ends),
        n,
        *(a.ctypes.data for a in (start, ids, total, best)),
    )
    if status < 0:
        raise MemoryError("lattice allocation failed")
    return start, ids, total, best, cost[:, silence]


def arcs(cost, words, penalty, n=16, *, silence=0):
    """Return [time,n] starts, word IDs and local costs including penalties.

    Row t spans [start, t+1), sorted by total cost with the best prefix.
    Missing arcs have start and ID -1, cost +inf. Add one-frame silence
    separately at cost[t, silence]. Each trie state retains one best start.
    """
    start, ids, total, best, _ = _scan(cost, words, penalty, n, silence)
    np.subtract(total, best[start], out=total, where=ids >= 0)
    return start, ids, total


def nbest(cost, words, penalty, n=16, *, silence=0):
    """Return up to n distinct (total cost, word IDs) in increasing cost order.

    The first transcript is exact. Alternatives are limited to the starts
    retained by arcs(), with silent frames allowed between words.
    """
    start, ids, total, best, quiet = _scan(cost, words, penalty, n, silence)
    if not np.isfinite(best[-1]):
        raise ValueError("no finite path covers the utterance")
    time, n = start.shape
    silent = best[:-1] + quiet
    scores = np.empty(n)
    lengths = np.empty(n, dtype=np.int32)
    output = np.empty((n, time), dtype=np.int32)
    count = _kernel().lattice_nbest(
        *(a.ctypes.data for a in (start, ids, total, silent)),
        time,
        n,
        *(a.ctypes.data for a in (scores, lengths, output)),
    )
    if count < 0:
        raise MemoryError("lattice search allocation failed")
    return [(float(scores[i]), output[i, : lengths[i]].tolist()) for i in range(count)]
