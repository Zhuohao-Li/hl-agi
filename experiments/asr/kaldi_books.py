"""Restrict the OpenSLR 11 English ARPA model to the Kaldi training lexicon.

The retained log10 probabilities and backoff weights keep their source values.
Dropping transitions outside the vocabulary leaves the model unnormalized.
"""

import argparse
import gzip
from collections.abc import Iterable
from io import StringIO
from pathlib import Path

from . import arpa
from .speech import CACHE

ROOT = CACHE.parent / "kaldi/en"


def restrict(lines: Iterable[str], vocabulary: set[str], order: int = 3) -> str:
    """Keep legal unigrams, bigrams and optionally trigrams in ARPA order."""
    if order not in (2, 3):
        raise ValueError("Expected ARPA order 2 or 3")
    wanted = vocabulary | {"<s>", "</s>"}
    seen = set()
    blocks = [StringIO() for _ in range(order)]
    counts = [0] * order
    n = 0
    for line in lines:
        row = line.strip().lower()
        if row == "\\end\\":
            break
        if row.startswith("\\"):
            n = {"\\1-grams:": 1, "\\2-grams:": 2, "\\3-grams:": 3}.get(row, 0)
            continue
        if not row or not 1 <= n <= order:
            continue
        fields = row.split()
        if len(fields) not in (n + 1, n + 2):
            raise ValueError(f"Malformed {n}-gram")
        words = fields[1 : n + 1]
        if n == 1:
            word = words[0]
            if word not in wanted or word == "<eps>" or word.startswith("#"):
                continue
            if word in seen:
                raise ValueError(f"Duplicate lowercased unigram {word}")
            seen.add(word)
        elif (
            not seen.issuperset(words)
            or "<s>" in words[1:]
            or "</s>" in words[:-1]
            or words == ["<s>", "</s>"]
        ):
            continue
        # The highest retained order has no outgoing backoff history.
        backoff = "\t" + fields[-1] if n < order and len(fields) == n + 2 else ""
        blocks[n - 1].write(f"{fields[0]}\t{' '.join(words)}{backoff}\n")
        counts[n - 1] += 1
    else:
        raise ValueError("Missing ARPA end marker")
    if not {"<s>", "</s>"} <= seen or not all(counts):
        raise ValueError("Missing sentence boundaries or empty ARPA order")
    header = "".join(f"ngram {i}={count}\n" for i, count in enumerate(counts, 1))
    body = "".join(f"\n\\{i}-grams:\n{block.getvalue()}" for i, block in enumerate(blocks, 1))
    return f"\\data\\\n{header}{body}\n\\end\\\n"


def build(root: Path = ROOT, *, order: int = 3, output: Path | None = None) -> Path:
    local = root / "data/local"
    with (local / "dict/lexicon.txt").open(encoding="utf-8") as lexicon:
        words = {row.split()[0] for row in lexicon if row.strip()}
    with gzip.open(arpa.prepare(), "rt", encoding="utf-8") as source:
        model = restrict(source, words, order)
    path = output or local / ("books.arpa" if order == 3 else "books2.arpa")
    path.write_text(model, encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--order", type=int, choices=(2, 3), default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = build(args.root, order=args.order, output=args.output)
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
