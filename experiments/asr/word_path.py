"""Match an isolated utterance to one word, with optional silence at either end."""

import numpy as np


def _search(costs, paths, *, trace=False):
    names = list(costs)
    frames = np.asarray(list(costs.values()), dtype=np.float64)
    if frames.ndim != 2 or not (frames > -np.inf).all():
        raise ValueError("expected equal-length frame costs without NaN or negative infinity")
    if "SIL" not in costs:
        names.append("SIL")
        frames = np.vstack((frames, np.full(frames.shape[1], np.inf)))
    ids = {name: i for i, name in enumerate(names)}

    # Node 0 emits leading silence. The parent is part of the key, so a
    # doubled phone still consumes two distinct frames.
    parent, state, ends = [0], [ids["SIL"]], []
    edges = {}
    for path in paths:
        if not path:
            raise ValueError("a word must have at least one phone")
        node = 0
        for phone in path:
            if phone not in ids:
                raise ValueError(f"missing costs for {phone}")
            edge = node, phone
            if edge not in edges:
                edges[edge] = len(parent)
                parent.append(node)
                state.append(ids[phone])
            node = edges[edge]
        ends.append(node)

    # Keep separate trailing silence states to retain one score per candidate.
    parent = np.asarray(parent + ends)
    state = np.asarray(state + [ids["SIL"]] * len(ends))
    score = np.full(len(parent), np.inf)
    score[0] = 0
    moves = np.empty((frames.shape[1], len(parent)), dtype=bool) if trace else None
    for t, frame in enumerate(frames.T):
        advance = score[parent]
        if trace:
            moves[t] = advance < score
        score = np.minimum(score, advance) + frame[state]
    return score[ends], score[-len(ends) :], moves


def rank(
    costs: dict[str, np.ndarray], words: dict[str, tuple[str, ...]]
) -> list[tuple[float, str]]:
    """Rank all words by total cost, retaining impossible words at positive infinity."""
    if not words:
        return []
    spoken, trailing, _ = _search(costs, words.values())
    return sorted(zip(np.minimum(spoken, trailing).tolist(), words, strict=True))


def best_path(costs: dict[str, np.ndarray], path: tuple[str, ...]) -> np.ndarray:
    """Return the zero-based phone position per frame, or -1 for surrounding silence."""
    spoken, trailing, moves = _search(costs, [path], trace=True)
    if not np.isfinite(min(spoken[0], trailing[0])):
        raise ValueError("no finite path covers the utterance")
    # With a single word, consecutive nodes are consecutive phone positions.
    node = len(path) + int(trailing[0] < spoken[0])
    result = np.full(len(moves), -1, dtype=np.int32)
    for t in range(len(moves) - 1, -1, -1):
        if 1 <= node <= len(path):
            result[t] = node - 1
        node -= int(moves[t, node])
    return result
