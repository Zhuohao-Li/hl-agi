"""Compare English substitutions, insertions and deletions on the same transcript.

The expensive four-gram lookups are shared across all pairs at one utterance.
Fitting sees pair differences only, never the identity of a word or a speaker.
"""

import math
from functools import lru_cache

import numpy as np

from .kaldi_syntax import Syntax

MAGIC = b"ODD1"
WIDTH = 26


def decode(data):
    if not data.startswith(MAGIC) or len(data) != 4 + 8 * WIDTH:
        raise ValueError("Invalid English word and gap odds")
    weights = np.frombuffer(data, "<f4", offset=4).reshape(2, WIDTH)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite English word and gap odds")
    return weights


class Margin:
    """Correct posterior log odds over up to six nearby competitors per bin."""

    rerank = Syntax.rerank

    def __init__(self, grammar, lex, payload):
        self.grammar, self.lex = grammar, lex
        self.weights = decode(payload)

    def pairs(self, bins):
        g = self.grammar
        original = tuple(row[0][0] for row in bins if row[0][0])
        n = len(original)
        uncertainty = 1 - sum(row[0][1] for row in bins if row[0][0]) / max(1, n)

        @lru_cache(4096)
        def gram(seq):
            lp, uni, bi, tri, backoff = g.context(seq)
            a, b = g.group[seq[-2]], g.group[seq[-1]]
            upper = float(g.prior[seq[-1]] + g.pair[a, b])
            extra = float(g.residual[g.group[seq[-3]], a, b]) if len(seq) > 2 else 0
            return np.array(
                (lp, uni, bi - uni, tri - bi, lp - tri, backoff, g.correction(seq), upper, extra)
            )

        def evidence(word, post, left, right, local, blank):
            start = len(left)
            # Changing the word also changes the history of the next three
            # tokens. A gap has no LM cost of its own.
            occupied = int(bool(word))
            seq = (g.bos, *left) + ((word,) if word else ()) + (*right, g.eos)
            i = start + 1
            end = min(i + occupied + 3, len(seq))
            total = sum((gram(seq[max(k - 3, 0) : k + 1]) for k in range(i, end)), np.zeros(9))
            topic = g._topic(seq[1:-1], start, word) if word and g.vectors is not None else 0.0
            context = total[6] + topic
            lex = self.lex(word) if word else (0,) * 10
            logp = math.log(post)
            features = np.asarray(
                (
                    occupied,
                    post,
                    logp,
                    *total,
                    topic,
                    lex[1],
                    lex[2],
                    lex[3],
                    lex[6],
                    lex[7],
                    lex[9],
                    int(word and word in (left + right)),
                    occupied * max(0.0, 1 - (n - 1) / 10),
                    logp * local,
                    logp * uncertainty,
                    total[0] * local,
                    context * local,
                    math.log(post / max(1.0e-8, 1 - blank)) if word else 0.0,
                )
            )
            # When both sides contain a word, the predecessor correction
            # from the original reranker can be retained unchanged.
            prev = (
                g.previous.score(seq[i - 1], word, seq[i + 1])
                if word and g.previous is not None
                else 0
            )
            odds = logp + 0.25 * context
            return features, (odds + 0.25 * prev, odds + 0.125 * total[0] + 0.375 * occupied)

        pos = 0
        for j, row in enumerate(bins):
            leader, p = row[0]
            start = pos
            pos += bool(leader)
            if len(row) < 2 or row[1][1] < 0.012:
                continue
            left, right = original[:start], original[pos:]
            blank = next((prob for word, prob in row if not word), 0.0)
            local = 1 - min(
                (
                    r[0][1]
                    for k, r in enumerate(bins[max(0, j - 3) : j + 4], max(0, j - 3))
                    if k != j and r[0][0]
                ),
                default=1.0,
            )

            base, prior = evidence(leader, p, left, right, local, blank)
            for word, prob in row[1:7]:
                if prob < max(0.012, p * math.exp(-4)):
                    continue
                x, offset = evidence(word, prob, left, right, local, blank)
                gap = int(not word or not leader)
                yield j, word, gap, x - base, offset[gap] - prior[gap]

    def apply(self, bins):
        result = [row[0][0] for row in bins]
        best = [0.0] * len(bins)
        for j, word, gap, features, prior in self.pairs(bins):
            odds = prior + np.dot(features, self.weights[gap])
            if odds > best[j]:
                best[j], result[j] = odds, word
        return [w for w in result if w]
