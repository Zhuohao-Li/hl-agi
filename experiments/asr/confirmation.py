"""Held-out AISHELL-1 and LibriSpeech test clips for confirmation only.

Use python -m experiments.asr.confirmation to populate the independent cache.
See experiments.asr.sentences for dataset revisions, attribution and licenses.
"""

from pathlib import Path

from experiments.asr import sentences

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "confirmation"
CORPUS_SHA256 = "ae9c3effdc80ece5b0de355b7134573ea51e307665ad5fc7998100a262d7f18b"


def _manifest() -> sentences.Manifest:
    # One quarter into each of 50 equal bins. The earlier 20 rows start at
    # multiples of 1/20. Choose by position alone, without inspecting labels.
    items = [
        (lang, (4 * i + 1) * total // 200)
        for lang, (*_, total) in sentences.SOURCES.items()
        for i in range(50)
    ]
    if not set(items).isdisjoint(sentences._manifest()):
        raise ValueError("Confirmation rows overlap the initial sentence sample")
    return items


def records() -> list[sentences.Record]:
    """Read verified local (WAV path, verbatim transcript, language, sample ID) rows."""
    return sentences._load(CACHE, _manifest(), CORPUS_SHA256, "confirmation")


def prepare() -> None:
    sentences._prepare(CACHE, _manifest(), CORPUS_SHA256)


if __name__ == "__main__":
    prepare()
    print(f"Verified {len(records())} confirmation clips in {CACHE} (50 Mandarin, 50 English)")
