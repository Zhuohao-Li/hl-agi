"""Sparse, interpolated bigram scores for already-tokenized ASR hypotheses."""

import math
import struct
import zlib
from collections import Counter
from itertools import pairwise

# A sentence contributes one start context and one predicted end token.
# Both use the same count and ID. Neither can occur in speech.tokens().
END = ""
_DISCOUNT = 0.75
_HEADER = struct.Struct("<2sIII")


def fit(lang: str, *, limit: int = 8192, vocab_limit: int = 8192) -> "Ngram":
    """Fit from training transcripts only. The vocabulary cap excludes END and OOV."""
    from .speech import tokens

    if lang == "en":
        from .english_text import sentences
    elif lang == "zh":
        from .mandarin_text import sentences
    else:
        raise ValueError("Expected en or zh")
    if limit < 0 or not 1 <= vocab_limit < 65536:
        raise ValueError("Invalid bigram or vocabulary limit")

    counts, pairs = Counter(), Counter()
    for text in sentences():
        words = tokens(text, lang)
        if words:
            counts.update(words)
            counts[END] += 1
            pairs.update(pairwise([END, *words, END]))
    if not counts:
        raise ValueError("No training tokens")
    selected = sorted(counts.keys() - {END}, key=lambda w: (-counts[w], w))[:vocab_limit]
    vocab = [END, *selected]
    ids = {word: i for i, word in enumerate(vocab)}
    freq = [counts[w] for w in vocab]
    total = sum(freq) + 0.5

    # Prefer pairs with a large frequency-weighted gain over the unigram.
    # Pruned words and pairs still contribute to their source context count.
    ranked = []
    for (a, b), count in pairs.items():
        if count < 2 or a not in ids or b not in ids:
            continue
        mass = count - _DISCOUNT
        expected = counts[a] * counts[b] / total
        ranked.append((mass * math.log1p(mass / expected), ids[a], ids[b], count))
    ranked.sort(reverse=True)
    edges = sorted((a, b, c) for _, a, b, c in ranked[:limit])

    # Column-major integer counts compress well without quantizing probabilities.
    text = "\0".join(vocab).encode()
    data = bytearray(_HEADER.pack(lang.encode(), len(text), len(vocab), len(edges)))
    data.extend(text)
    data.extend(struct.pack(f"<{len(freq)}I", *freq))
    if edges:
        for fmt, column in zip("HHI", zip(*edges, strict=True), strict=True):
            data.extend(struct.pack(f"<{len(edges)}{fmt}", *column))
    return Ngram.load(b"HLN1" + zlib.compress(data, 9))


class Ngram:
    """Natural-log costs. Use None on the left for start and END on the right for end."""

    def __init__(self, blob, lang, vocab, freq, edges):
        self.lang = lang
        self._blob = blob
        total = sum(freq) + 0.5
        self._unknown = math.log(total / 0.5)
        self._prior = {w: math.log(total / f) for w, f in zip(vocab, freq, strict=True)}

        # Interpolate retained counts with the unigram using all residual mass.
        # Each conditional row, including its single unknown bucket, sums to one.
        used = [0] * len(freq)
        degree = [0] * len(freq)
        self._cost = {}
        for a, b, count in edges:
            if max(a, b) >= len(freq) or count < 2:
                raise ValueError("Invalid bigram")
            used[a] += count
            degree[a] += 1
        if any(n > f for n, f in zip(used, freq, strict=True)):
            raise ValueError("Invalid context count")
        backoff = [1 - (used[i] - degree[i] * _DISCOUNT) / f for i, f in enumerate(freq)]
        self._backoff = {vocab[i]: -math.log(p) for i, p in enumerate(backoff)}
        for a, b, count in edges:
            p = (count - _DISCOUNT) / freq[a] + backoff[a] * freq[b] / total
            self._cost[vocab[a], vocab[b]] = -math.log(p)
        if len(self._cost) != len(edges):
            raise ValueError("Duplicate bigram")

    def unigram(self, right: str) -> float:
        return self._prior.get(right, self._unknown)

    def cost(self, left: str | None, right: str) -> float:
        context = END if left is None else left
        value = self._cost.get((context, right))
        if value is not None:
            return value
        return self._backoff.get(context, 0.0) + self.unigram(right)

    def score(self, tokens: list[str]) -> float:
        """Return total negative log likelihood, including the final end token."""
        left = None
        total = 0.0
        for word in tokens:
            total += self.cost(left, word)
            left = word
        return total + self.cost(left, END)

    def dump(self) -> bytes:
        return self._blob

    @classmethod
    def load(cls, blob: bytes) -> "Ngram":
        if not blob.startswith(b"HLN1"):
            raise ValueError("Expected an HLN1 language model")
        try:
            raw = zlib.decompress(blob[4:])
            lang, size, n, m = _HEADER.unpack_from(raw)
        except (zlib.error, struct.error) as exc:
            raise ValueError("Invalid language model") from exc
        start = _HEADER.size
        pos = start + size
        if lang not in (b"zh", b"en") or not 2 <= n <= 65536 or len(raw) != pos + 4 * n + 8 * m:
            raise ValueError("Invalid language model header")
        vocab = raw[start:pos].decode().split("\0")
        freq = struct.unpack_from(f"<{n}I", raw, pos)
        if len(vocab) != n or len(set(vocab)) != n or vocab[0] != END or not min(freq):
            raise ValueError("Invalid vocabulary")
        pos += 4 * n
        left = struct.unpack_from(f"<{m}H", raw, pos)
        right = struct.unpack_from(f"<{m}H", raw, pos + 2 * m)
        counts = struct.unpack_from(f"<{m}I", raw, pos + 4 * m)
        return cls(blob, lang.decode(), vocab, freq, list(zip(left, right, counts, strict=True)))
