"""Compile the cheapest pronunciation paths and four-bit acoustic data for inference."""

import argparse
import struct
import zlib

from .fourbit import pack
from .language import Lexicon, fit_pairs
from .speech import CACHE, Speech, tokens


def compile_voice(model, pairs=None, *, lex=None, context=b""):
    """Keep the cheapest spelling for each state path, preserving decoder tie order."""
    if lex is None:
        lex = Lexicon(model, pairs)
    winners = {}
    for i, path in enumerate(lex.words):
        if path not in winners or lex.penalty[i] < lex.penalty[winners[path]]:
            winners[path] = i
    acoustic = pack(model.emissions)
    raw = bytearray(model.lang.encode() + struct.pack("<I", len(acoustic)) + acoustic)
    if context:
        if len(context) % 22:
            raise ValueError("Malformed four-bit context records")
        raw += struct.pack("<H", len(context) // 22) + context
    for i in sorted(winners.values()):
        # One phone consumes three successive states. Store just its zero-based ID.
        phones = bytes((s - 1) // 3 for s in lex.words[i][::3])
        label = " ".join(lex.spelling[i]).encode()
        raw += struct.pack("<BBh", len(label), len(phones), round(lex.penalty[i] * 128))
        raw += label + phones
    return (b"HLC2" if context else b"HLC1") + zlib.compress(raw, 9)


def export(lang, k):
    model = Speech.load((CACHE / f"{lang}-mix-{k}.hls").read_bytes())
    pairs = None
    if lang == "en":
        from .libri_train import records

        rows = records()
        train = (tokens(text, lang) for _, text, talker, _ in rows if talker != rows[-1][2])
        pairs = fit_pairs(model.entries, train)
    return compile_voice(model, pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("--components", type=int, choices=(2, 4, 8), default=4)
    args = parser.parse_args()
    voice = export(args.lang, args.components)
    path = CACHE / f"{args.lang}-{args.components}.hlc"
    path.write_bytes(voice)
    print(path, len(voice), "bytes")


if __name__ == "__main__":
    main()
