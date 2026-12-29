"""Train a pruned, interpolated Kneser–Ney ARPA model for Kaldi's arpa2fst.

Example: python -m experiments.asr.kaldi_lm zh .cache/kaldi/zh --order 3
"""

import argparse
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path

from .speech import tokens

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
DISCOUNT = 0.75


def _lexicon(path):
    # Intern spellings to keep the temporary trigram table small.
    vocabulary = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        word, *phones = line.split()
        if not phones or (word == UNK and phones != ["SPN"]):
            raise ValueError("Expected a word and phones, with <unk> SPN")
        vocabulary[word] = word
    if UNK not in vocabulary:
        raise ValueError("Missing <unk> SPN in lexicon")
    return vocabulary


def _interpolate(counts, raw, cutoff, lower):
    """Discount the kept events. Transfer all pruned mass to the shorter history."""
    total, kept = Counter(), Counter()
    probabilities = {}
    for gram, count in counts.items():
        history = gram[:-1]
        total[history] += count
        if raw[gram] >= cutoff:
            probabilities[gram] = count - DISCOUNT
            kept[history] += count - DISCOUNT
    # For a missing successor ARPA multiplies the lower-order probability by
    # this coefficient. Explicit successors already include that same term.
    backoff = {h: 1 - kept[h] / n for h, n in total.items()}
    for gram, mass in probabilities.items():
        h = gram[:-1]
        probabilities[gram] = mass / total[h] + backoff[h] * lower[gram[1:]]
    return probabilities, backoff


def _estimate(lang, texts, vocabulary, order, min_bigram, min_trigram):
    pairs, triples = Counter(), Counter()
    for text in texts:
        words = [vocabulary.get(w, UNK) for w in tokens(text, lang)]
        if not words:
            continue
        sentence = [BOS, *words, EOS]
        pairs.update(pairwise(sentence))
        if order == 3:
            triples.update(zip(sentence, sentence[1:], sentence[2:], strict=False))
    if not pairs:
        raise ValueError("Empty training corpus")

    # Unigram continuation counts are the number of distinct left neighbors.
    # Keep a finite unknown cost even with complete dictionary coverage.
    continuation = Counter((w,) for _, w in pairs)
    continuation.setdefault((UNK,), 1)
    total = sum(continuation.values())
    unigram = {gram: count / total for gram, count in continuation.items()}
    unigram[BOS,] = 0.0  # Start state only, never predicted.

    bigram_counts = pairs
    if order == 3:
        # Lower-order KN counts are distinct predecessor counts too. Sentence
        # starts have no predecessor, so retain their ordinary frequencies.
        bigram_counts = Counter((a, b) for _, a, b in triples)
        bigram_counts.update({ab: n for ab, n in pairs.items() if ab[0] == BOS})
    bigram, backoff = _interpolate(bigram_counts, pairs, min_bigram, unigram)
    levels = [unigram, bigram]
    if order == 3:
        # Using raw cutoffs with min_trigram >= min_bigram keeps both the prefix
        # and suffix of every retained trigram as explicit bigram states.
        trigram, weights = _interpolate(triples, triples, min_trigram, bigram)
        levels.append(trigram)
        backoff.update(weights)
    return levels, backoff


def _write(stream, levels, backoff):
    stream.write("\\data\\\n")
    for n, entries in enumerate(levels, 1):
        stream.write(f"ngram {n}={len(entries)}\n")
    for n, entries in enumerate(levels, 1):
        stream.write(f"\n\\{n}-grams:\n")
        for gram in sorted(entries):
            value = -99.0 if gram == (BOS,) else math.log10(entries[gram])
            stream.write(f"{value:.8f}\t{' '.join(gram)}")
            if n < len(levels) and gram[-1] != EOS:
                stream.write(f"\t{math.log10(backoff.get(gram, 1.0)):.8f}")
            stream.write("\n")
    stream.write("\n\\end\\\n")


def build(
    lang: str, root: Path, order: int, *, min_bigram=3, min_trigram=None, output: Path | None = None
) -> Path:
    """Use only the pinned training transcripts and the local pronunciation dictionary."""
    if lang == "zh":
        from .mandarin_text import sentences
    elif lang == "en":
        from .english_text import sentences
    else:
        raise ValueError("Expected zh or en")
    if min_trigram is None:
        min_trigram = max(min_bigram, 5 if lang == "zh" else 4)
    if order not in (2, 3) or min_bigram < 1 or min_trigram < min_bigram:
        raise ValueError("Expected order 2 or 3, and 1 <= min_bigram <= min_trigram")
    local = Path(root) / "data/local"
    vocabulary = _lexicon(local / "dict/lexicon.txt")
    levels, backoff = _estimate(lang, sentences(), vocabulary, order, min_bigram, min_trigram)
    target = output or local / f"lm{order}.arpa"
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        _write(stream, levels, backoff)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--order", type=int, choices=(2, 3), required=True)
    parser.add_argument("--min-bigram", type=int, default=3)
    parser.add_argument("--min-trigram", type=int, help="Defaults to 5 for zh, 4 for en")
    parser.add_argument("--output", type=Path, help="Override the default data/local/lmN.arpa")
    args = parser.parse_args()
    path = build(**vars(args))
    print(f"{path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
