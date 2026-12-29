"""A second Viterbi pass over acoustic word arcs, with sparse bigram history."""

from functools import lru_cache
from math import inf, isfinite


def rescore(arcs, silence, spellings, lm, *, weight, beam=8, alternatives=None):
    """Recover tokens, charging context only across dictionary entries.

    Each acoustic arc covers [start, end) and already pays for unigram or
    phrase frequency. Replace the unigram at its left edge with a conditional
    probability. Interior pairs in phrases already received a joint discount.
    """
    starts, ids, local = arcs
    if beam < 1 or len(starts) != len(silence):
        raise ValueError("invalid history width or frame count")
    alternatives = alternatives or {}

    triples = getattr(lm, "context", 1) == 2

    @lru_cache(maxsize=65536)
    def adjust(left, right):
        # Limit the effect of a single sparse edge in either direction.
        gain = lm.gain(left, right) if triples else lm.unigram(right) - lm.cost(left, right)
        return -weight * min(6.0, max(-2.0, gain))

    # Retain one history per language history. Optional silence preserves history.
    history = [[(0.0, None, ())]]
    for t, pause in enumerate(silence):
        best = {last: (cost + float(pause), prefix) for cost, last, prefix in history[t]}
        for k, raw_id in enumerate(ids[t]):
            arc = float(local[t][k])
            if not isfinite(arc):
                continue
            word = int(raw_id)
            start = int(starts[t][k])
            if not 0 <= start <= t or not 0 <= word < len(spellings):
                raise ValueError("invalid word arc")
            phrase = spellings[word]
            for emitted, penalty in alternatives.get(phrase, ((phrase, 0.0),)):
                first, last = emitted[0], emitted[-1]
                if triples:
                    for cost, left, prefix in history[start]:
                        key = (prefix[-1:] + emitted)[-2:]
                        score = cost + arc + penalty + adjust(left, first)
                        if key not in best or score < best[key][0]:
                            best[key] = (score, prefix + emitted)
                    continue
                previous = best.get(last)
                bound = previous[0] if previous else inf
                if history[start][0][0] + arc + penalty - 6 * weight >= bound:
                    continue
                for cost, left, prefix in history[start]:
                    score = cost + arc + penalty + adjust(left, first)
                    if score < bound:
                        bound = score
                        best[last] = (score, prefix + emitted)
        ranked = [(cost, last, prefix) for last, (cost, prefix) in best.items()]
        ranked.sort(key=lambda row: row[0])
        history.append(ranked[:beam])
    score, _, output = min(history[-1], key=lambda row: row[0] + adjust(row[1], ""))
    if not isfinite(score):
        raise ValueError("no finite path")
    return list(output)
