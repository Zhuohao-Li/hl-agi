"""Prepare 100 new Mandarin and 100 new English clips with python -m experiments.asr.fresh.

AISHELL-1 test (Apache 2.0, https://www.openslr.org/33/) and LibriSpeech
test-clean (CC BY 4.0, https://www.openslr.org/12/). Dataset revisions and
attribution are shared with experiments.asr.sentences.
"""

from pathlib import Path

from experiments.asr import confirmation, holdout, sentences

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "fresh"
CORPUS_SHA256 = "06a2489a1d428a7aedc9a18df802ce3e8c8f555fe1e869e60848e68777dcb922"


def _manifest() -> sentences.Manifest:
    # At 3/4 of each 1% interval. The three earlier samples use positions
    # at 0, 1/2 and 1/4 respectively. Verify disjointness after rounding.
    items = [
        (lang, (4 * i + 3) * total // 400)
        for lang, (*_, total) in sentences.SOURCES.items()
        for i in range(100)
    ]
    earlier = sentences._manifest() + confirmation._manifest() + holdout._manifest()
    if not set(items).isdisjoint(earlier):
        raise ValueError("Fresh rows overlap an earlier ASR test split")
    return items


def records() -> list[sentences.Record]:
    """Read verified local (WAV path, verbatim transcript, language, sample ID) rows."""
    return sentences._load(CACHE, _manifest(), CORPUS_SHA256, "fresh")


def prepare() -> None:
    sentences._prepare(CACHE, _manifest(), CORPUS_SHA256, holdout._download)


def verify_disjoint() -> None:
    """Audit IDs and decoded audio when all four local caches are available."""
    rows = sentences.records() + confirmation.records() + holdout.records() + records()
    if len({key for _, _, _, key in rows}) != len(rows):
        raise ValueError("Duplicate sample ID across ASR tests")
    if len({sentences._pcm_digest(path) for path, *_ in rows}) != len(rows):
        raise ValueError("Duplicate audio across ASR tests")


if __name__ == "__main__":
    prepare()
    print(f"Verified {len(records())} fresh clips in {CACHE} (100 Mandarin, 100 English)")
