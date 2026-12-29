"""Recognize continuous speech using one compact voice and NumPy."""

import argparse
import struct
import wave
import zlib
from pathlib import Path

from . import balance, listen, robust_costs, variants


def predict(model, samples, search=listen.decode):
    """Recognize normalized mono 8 kHz samples with a voice from listen.load."""
    voice = variants.build(model) if model[0] == "en" else model
    lang, _, labels, words, original = voice
    penalty = balance.penalties(lang, labels, original)
    cost = robust_costs.costs(voice, samples, mode="blend")
    indices = search(cost, words, penalty)
    return [token for i in indices for token in labels[i].split()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", type=Path, help="Chinese or English .hlc voice")
    parser.add_argument("wav", nargs="+", help="Mono PCM16 WAV at 8 or 16 kHz")
    args = parser.parse_args(argv)
    try:
        voice = listen.load(args.voice.read_bytes())
        separator = " " if voice[0] == "en" else ""
        for path in args.wav:
            print(separator.join(predict(voice, listen.read_wav(path))), flush=True)
    except (OSError, EOFError, ValueError, struct.error, wave.Error, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
