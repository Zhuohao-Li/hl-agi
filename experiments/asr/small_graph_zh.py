"""Rebuild the dense Mandarin first-pass grammar from integer trigram counts.

One seed serves both acoustic trees. Only the encoder reads training text.
The graph packer stores the dictionary and checks the recompiled G.fst digest.
"""

import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import kaldi_lm
from .kaldi_lm import BOS, EOS, UNK


def _words(lang_dir):
    rows = [line.split() for line in (lang_dir / "words.txt").read_text().splitlines()]
    words = [w for w, _ in rows]
    if (
        len(words) > 65536
        or len(set(words)) != len(words)
        or not {BOS, EOS, UNK}.issubset(words)
        or any(int(n) != i for i, (_, n) in enumerate(rows))
    ):
        raise ValueError("Expected a consecutive 16-bit Mandarin character dictionary")
    return words


def encode(lang_dir):
    from .mandarin_text import sentences
    from .speech import tokens

    ids = {word: i for i, word in enumerate(_words(lang_dir))}
    triples = Counter()
    for text in sentences():
        seq = [ids[BOS], *(ids.get(c, ids[UNK]) for c in tokens(text, "zh")), ids[EOS]]
        # Group by the shared middle character to cluster both neighbors.
        triples.update(zip(seq[1:], seq[2:], seq, strict=False))
    if not triples or max(triples.values()) > 65535:
        raise ValueError("Expected nonempty 16-bit training counts")
    rows = [(*key, n) for key, n in sorted(triples.items())]
    return np.array(rows, dtype="<u2").T.tobytes()


def _grammar(data, words):
    if not data or len(data) % 8:
        raise ValueError("Invalid trigram count matrix")
    columns = np.frombuffer(data, dtype="<u2").reshape(4, -1)
    if columns[:3].max() >= len(words) or not columns[3].all():
        raise ValueError("Invalid trigram ID or count")
    triples = {(words[a], words[b], words[c]): int(n) for b, c, a, n in columns.T}
    if len(triples) != columns.shape[1]:
        raise ValueError("Duplicate trigram")

    # Each distinct left neighbor contributes once to a suffix. Sentence
    # starts have no predecessor, so sum their raw successor frequencies.
    pairs = Counter((b, c) for _, b, c in triples)
    for (a, b, _), n in triples.items():
        if a == BOS:
            pairs[BOS, b] += n
    continuation = Counter((b,) for _, b in pairs)
    continuation.setdefault((UNK,), 1)
    total = sum(continuation.values())
    one = {key: n / total for key, n in continuation.items()}
    one[BOS,] = 0.0
    two, backoff = kaldi_lm._interpolate(pairs, pairs, 1, one)
    three, weights = kaldi_lm._interpolate(triples, triples, 1, two)
    return [one, two, three], backoff | weights


def decode(data, lang_dir, bin_dir):
    with TemporaryDirectory(dir=lang_dir) as tmp:
        arpa = Path(tmp) / "dense.arpa"
        with arpa.open("w", encoding="utf-8", newline="\n") as stream:
            kaldi_lm._write(stream, *_grammar(data, _words(lang_dir)))
        subprocess.run(
            [
                bin_dir / "arpa2fst",
                "--disambig-symbol=#0",
                f"--read-symbol-table={lang_dir}/words.txt",
                arpa,
                lang_dir / "G.fst",
            ],
            check=True,
        )
