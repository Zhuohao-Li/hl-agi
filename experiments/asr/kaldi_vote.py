"""Progressive ROVER alignment and weighted voting for token sequences."""

import math

# None represents a gap. A column keeps alternatives in their first-seen order.
type Column = dict[str | None, float]
ALIGN, DELETE, INSERT = range(3)


def _align(columns: list[Column], words: list[str], mass: float, weight: float) -> list[Column]:
    """Add a path minimizing its weighted edit distance to the aligned paths."""
    # Matching costs nothing for earlier paths with the same symbol. A deletion
    # also matches existing gaps; an insertion disagrees with every earlier path.
    previous = [j * mass for j in range(len(words) + 1)]
    trace = [bytearray([INSERT]) * len(previous)]
    for column in columns:
        deletion = mass - column.get(None, 0.0)
        row = [previous[0] + deletion]
        steps = bytearray([DELETE])
        for j, word in enumerate(words, 1):
            substitution = mass - column.get(word, 0.0)
            choices = (previous[j - 1] + substitution, previous[j] + deletion, row[-1] + mass)
            best = min(choices)
            row.append(best)
            steps.append(choices.index(best))
        trace.append(steps)
        previous = row

    merged = []
    i, j = len(columns), len(words)
    while i or j:
        step = trace[i][j]
        token = None
        if step != DELETE:
            j -= 1
            token = words[j]
        if step == INSERT:
            column = {None: mass}  # All earlier voters omitted this token.
        else:
            i -= 1
            column = columns[i]
        column[token] = column.get(token, 0.0) + weight
        merged.append(column)
    merged.reverse()
    return merged


def vote(hypotheses: list[list[str]], weights: list[float]) -> list[str]:
    """Fuse hypotheses in order. Ties favor the earliest positive-weight voter.

    An empty transcript votes for gaps everywhere. A zero-weight transcript
    has no effect on either the alignment or the vote.
    """
    if len(hypotheses) != len(weights) or not weights:
        raise ValueError("Expected one weight per hypothesis and at least one hypothesis")
    if any(not math.isfinite(w) or w < 0 for w in weights) or not max(weights):
        raise ValueError("Expected finite nonnegative weights with positive total")

    columns = []
    mass = 0.0
    scale = max(weights)
    for words, weight in zip(hypotheses, weights, strict=True):
        weight /= scale
        if not weight:
            continue
        if not mass:
            columns = [{word: weight} for word in words]
        else:
            columns = _align(columns, words, mass, weight)
        mass += weight

    result = []
    for column in columns:
        best = max(column.values())
        # Decimal weights can differ by a few rounding bits at a mathematical tie.
        winner = next(w for w, v in column.items() if math.isclose(v, best, rel_tol=1e-14))
        if winner is not None:
            result.append(winner)
    return result
