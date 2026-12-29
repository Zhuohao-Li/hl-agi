"""Build a word-level Mandarin lexicon and trigram ARPA on AISHELL training text.

Run python -m experiments.asr.kaldi_words .cache/kaldi/zh after kaldi_lexicon.
Use position-independent phones when preparing the new language directory.
"""

import argparse
from collections import Counter, defaultdict
from itertools import pairwise
from math import log
from pathlib import Path
from shutil import copyfile

from . import kaldi_lm as lm
from . import mandarin_text
from .speech import tokens

WIDTH = 4


def _entropy(counts):
    total = counts.total()
    return log(total) - sum(n * log(n) for n in counts.values()) / total


def _propose(lines, chars):
    """Score repeated spans against every possible internal split."""
    freq = Counter("".join(lines))
    total = freq.total()
    for width in range(2, WIDTH + 1):
        # A frequent span cannot have an infrequent prefix or suffix.
        counts = Counter()
        for text in lines:
            for i in range(len(text) - width + 1):
                w = text[i : i + width]
                if w[:-1] in freq and w[1:] in freq:
                    counts[w] += 1
        freq.update({w: n for w, n in counts.items() if n >= 6})

    gain = {}
    for w, n in freq.items():
        if len(w) == 1 or any(c not in chars for c in w):
            continue
        # Require 1.5 nats of association even at the weakest internal
        # boundary. Discount one occurrence to damp rare coincidences.
        split = max(freq[w[:i]] * freq[w[i:]] for i in range(1, len(w)))
        if log((n - 1) * total / split) < 1.5:
            continue
        savings = log((n - 1) / total) - sum(log(freq[c] / total) for c in w)
        score = savings - 1.5 * (len(w) - 1)
        if score > 0:
            gain[w] = score

    # Requiring varied left and right neighbors rejects fixed fragments
    # of a longer phrase. Sentinel symbols stand for utterance boundaries.
    left, right = defaultdict(Counter), defaultdict(Counter)
    for text in lines:
        for i in range(len(text) - 1):
            for j in range(i + 2, min(len(text), i + WIDTH) + 1):
                w = text[i:j]
                if w in gain:
                    left[w][text[i - 1] if i else "^"] += 1
                    right[w][text[j] if j < len(text) else "$"] += 1
    keep = [w for w in gain if min(_entropy(left[w]), _entropy(right[w])) >= 0.65]
    keep.sort(key=lambda w: (-freq[w] * gain[w] / (len(w) - 1), w))
    return {w: gain[w] for w in keep[:16000]}


def segment(text, gains):
    """Return a highest-scoring partition, always allowing singleton characters."""
    scores, prev = [0.0], []
    for end in range(1, len(text) + 1):
        best, index = scores[-1], end - 1
        for start in range(end - 2, max(-1, end - WIDTH - 1), -1):
            word = text[start:end]
            if word in gains and scores[start] + gains[word] > best:
                best, index = scores[start] + gains[word], start
        scores.append(best)
        prev.append(index)
    words = []
    end = len(text)
    while end:
        start = prev[end - 1]
        words.append(text[start:end])
        end = start
    return words[::-1]


def _estimate(lines, vocabulary, gains):
    """Apply kaldi_lm's interpolated Kneser–Ney discounts to segmented text."""
    pairs, triples = Counter(), Counter()
    for text in lines:
        words = [vocabulary.get(w, lm.UNK) for w in segment(text, gains)]
        row = [lm.BOS, *words, lm.EOS]
        pairs.update(pairwise(row))
        triples.update(zip(row, row[1:], row[2:], strict=False))

    # A character that was always merged still needs a finite fallback cost.
    cont = Counter((w,) for _, w in pairs)
    for word in vocabulary:
        cont.setdefault((word,), 1)
    mass = cont.total()
    unigram = {key: n / mass for key, n in cont.items()}
    unigram[lm.BOS,] = 0.0
    counts = Counter((a, b) for _, a, b in triples)
    counts.update({ab: n for ab, n in pairs.items() if ab[0] == lm.BOS})
    bigram, backoff = lm._interpolate(counts, pairs, 2, unigram)
    trigram, extra = lm._interpolate(triples, triples, 3, bigram)
    backoff.update(extra)
    return [unigram, bigram, trigram], backoff


def build(root: Path) -> Path:
    """Keep the original phones, extend the lexicon and return the ARPA path."""
    local = Path(root) / "data/local"
    base, folder = local / "dict", local / "dict_words"
    lex = {}
    with (base / "lexicon.txt").open(encoding="utf-8") as stream:
        for line in stream:
            word, *seq = line.split()
            if not seq or word in lex or (word != lm.UNK and len(word) != 1):
                raise ValueError("Expected one pronunciation per Mandarin character")
            lex[word] = tuple(seq)
    if lex.get(lm.UNK) != ("SPN",):
        raise ValueError("Expected <unk> SPN")
    lines = ["".join(tokens(text, "zh")) for text in mandarin_text.sentences()]
    if not lines or not all(lines):
        raise ValueError("Expected nonempty Mandarin training text")
    gains = _propose(lines, lex)
    # Drop phrases crowded out by competing spans, then segment again.
    used = Counter(w for text in lines for w in segment(text, gains))
    gains = {w: g for w, g in gains.items() if used[w] >= 3}
    for word in gains:
        lex[word] = tuple(phone for char in word for phone in lex[char])

    folder.mkdir(exist_ok=True)
    for name in ("nonsilence_phones", "silence_phones", "optional_silence", "extra_questions"):
        copyfile(base / f"{name}.txt", folder / f"{name}.txt")
    # prepare_lang.sh prefers lexiconp.txt when it exists. Keep it in sync on reruns.
    for name, sep in (("lexicon.txt", " "), ("lexiconp.txt", " 1.0\t")):
        with (folder / name).open("w", encoding="utf-8") as stream:
            for word in sorted(lex):
                stream.write(word + sep + " ".join(lex[word]) + "\n")
    levels, backoff = _estimate(lines, {w: w for w in lex}, gains)
    path = local / "lm_words.arpa"
    with path.open("w", encoding="utf-8") as stream:
        lm._write(stream, levels, backoff)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    path = build(parser.parse_args().root)
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
