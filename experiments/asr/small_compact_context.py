"""Reconstruct English compound paths from a bitmap and the bundled vocabulary."""

import lzma
import struct

import numpy as np

from .small_extended import HEADER


def splits(words):
    for target, word in sorted((label, token) for token, label in words.items()):
        if word.startswith("<") or len(word) < 4:
            continue
        for i in range(1, len(word)):
            a, b = words.get(word[:i]), words.get(word[i:])
            if a and b:
                yield a, b, target


def inflate(words, data):
    if len(data) < HEADER.size:
        raise ValueError("Missing compound mask header")
    version, _, pairs, triples, aliases = HEADER.unpack_from(data)
    end = HEADER.size + pairs + triples + aliases
    if version != b"CTX5" or not min(pairs, triples, aliases) or end >= len(data):
        raise ValueError("Malformed compact context header")
    raw = lzma.decompress(data[end:])
    if len(raw) < 4:
        raise ValueError("Missing compound mask length")
    (size,) = struct.unpack_from("<I", raw)
    if len(raw) != 4 + (size + 7) // 8:
        raise ValueError("Invalid compound mask length")
    keep = np.unpackbits(np.frombuffer(raw, "u1", offset=4))
    if keep[size:].any():
        raise ValueError("Unexpected compound mask padding")
    selected = [e for e, flag in zip(splits(words), keep[:size], strict=True) if flag]
    selected.sort()
    arcs = np.asarray(selected, "<i4").reshape(-1, 3)
    return b"CTX4" + data[4:end] + lzma.compress(arcs.T.copy().tobytes())
