"""Build a standalone Mandarin or English voice from training files only."""

import argparse
import hashlib

from .export_voice import compile_voice
from .speech import CACHE, Speech


def build(lang, profile):
    if profile not in ("small", "wide") or lang not in ("en", "zh"):
        raise ValueError("Expected a small or wide English or Mandarin voice")
    k = 4 if profile == "small" else 32
    base = Speech.load((CACHE / f"{lang}-mix-{k}.hls").read_bytes())
    if base.lang != lang or base.emissions.k != k:
        raise ValueError("Wrong acoustic checkpoint")
    if lang == "zh":
        from .mandarin_text import sentences
        from .phrases import mandarin

        return compile_voice(base, lex=mandarin(base, sentences()))
    from .context import fit_context
    from .english_text import sentences
    from .english_words import english

    words = english(base, sentences(), limit=4000 if k == 4 else 12000)
    return compile_voice(base, lex=words, context=fit_context(base))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=("zh", "en"))
    parser.add_argument("--profile", choices=("small", "wide"), default="small")
    args = parser.parse_args()
    blob = build(args.lang, args.profile)
    out = CACHE / f"{args.lang}-{args.profile}.hlc"
    out.write_bytes(blob)
    print(out.name, len(blob), "bytes", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
