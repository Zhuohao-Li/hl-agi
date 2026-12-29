"""Exact word-loop Viterbi search over a shared state-prefix tree."""

from functools import lru_cache
from operator import index

import numpy as np


@lru_cache(maxsize=2)
def _tree(words, silence):
    # Node 0 is a word boundary. One more silent frame keeps it a boundary.
    edges = {}
    parent = [0]
    state = [silence]
    ends = []
    for word in words:
        if not word:
            raise ValueError("a word must contain at least one state")
        node = 0
        for sound in word:
            edge = node, sound
            child = edges.get(edge)
            if child is None:
                child = edges[edge] = len(parent)
                parent.append(node)
                state.append(sound)
            node = child
        ends.append(node)
    return tuple(np.asarray(a, dtype=np.intp) for a in (parent, state, ends))


def decode(
    cost: np.ndarray,
    words: list[tuple[int, ...]],
    penalty: np.ndarray,
    silence: int = 0,
) -> list[int]:
    """Minimize frame costs plus one insertion penalty per recognized word.

    Every state consumes one or more frames. A boundary can start a word
    immediately or emit any number of silent frames. All-silence is legal.
    Ties favor silence, then the first dictionary entry. Positive infinity
    forbids an emission or word. The entire utterance must have a finite path.
    """
    cost = np.asarray(cost)
    penalty = np.asarray(penalty, dtype=np.float64)
    if cost.ndim != 2 or not 0 <= index(silence) < cost.shape[1]:
        raise ValueError("expected frame costs [time, states] with a valid silence state")
    if penalty.shape != (len(words),):
        raise ValueError("expected one penalty per word")
    for array in (cost, penalty):
        if np.isnan(array).any() or np.isneginf(array).any():
            raise ValueError("invalid cost or penalty")
    parent, state, ends = _tree(tuple(tuple(map(index, w)) for w in words), silence)
    if state.min() < 0 or state.max() >= cost.shape[1]:
        raise ValueError("word state outside cost matrix")

    # A token needs only the start boundary of the current word. Once a
    # word ends its earlier history is shared with all future continuations.
    score = np.full(len(parent), np.inf)
    score[0] = 0
    start = np.zeros(len(parent), dtype=np.int32)
    back = np.arange(len(cost), dtype=np.int32)
    output = np.full(len(cost), -1, dtype=np.int32)
    for t, frame in enumerate(cost):
        advance = score[parent]
        start = np.where(advance < score, start[parent], start)
        np.minimum(score, advance, out=score)
        score += frame[state]

        # Charge on exit so that homophones and different-length words
        # with shared prefixes can use distinct insertion penalties.
        if len(ends):
            final = score[ends] + penalty
            word = final.argmin()
            if final[word] < score[0]:
                score[0] = final[word]
                back[t] = start[ends[word]]
                output[t] = word
        start[0] = t + 1

    if not np.isfinite(score[0]):
        raise ValueError("no finite path covers the utterance")
    result = []
    t = len(cost)
    while t:
        if output[t - 1] >= 0:
            result.append(int(output[t - 1]))
        t = back[t - 1]
    return result[::-1]
