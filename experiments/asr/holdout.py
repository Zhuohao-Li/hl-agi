"""Prepare an independent AISHELL-1 and LibriSpeech test with python -m experiments.asr.holdout.

See experiments.asr.sentences for dataset revisions, attribution and licenses.
"""

import time
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

from experiments.asr import confirmation, sentences

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "holdout"
CORPUS_SHA256 = "c20509899c91803292b0cb6a16203391ffde08cc6eb4fcbdc40701d36bd21611"


def _manifest() -> sentences.Manifest:
    # One quarter into each 1% bin. Neither the pilot (multiples of 5%)
    # nor confirmation (0.5%, 2.5%, ...) uses these positions.
    items = [
        (lang, (4 * i + 1) * total // 400)
        for lang, (*_, total) in sentences.SOURCES.items()
        for i in range(100)
    ]
    earlier = sentences._manifest() + confirmation._manifest()
    if not set(items).isdisjoint(earlier):
        raise ValueError("Holdout rows overlap an earlier test split")
    return items


def records() -> list[sentences.Record]:
    """Read verified local (WAV path, verbatim transcript, language, sample ID) rows."""
    return sentences._load(CACHE, _manifest(), CORPUS_SHA256, "holdout")


def _pages(items: sentences.Manifest) -> Iterator[sentences.Manifest]:
    """Group rows by a span of at most 100, the dataset viewer's page limit."""
    batch = []
    for lang, index in items:
        if batch and (lang != batch[0][0] or index - batch[0][1] >= 100):
            yield batch
            batch = []
        batch.append((lang, index))
    if batch:
        yield batch


def _download(directory: Path, items: sentences.Manifest) -> None:
    # Sequential requests. If the server throttles us, honor its cooldown and
    # retry just the affected page once in a clean directory.
    for page in _pages(items):
        for attempt in range(2):
            try:
                with TemporaryDirectory(dir=directory) as temp:
                    work = Path(temp)
                    sentences._fetch_batch(work, page)
                    for lang, index in page:
                        wav = work / f"{lang}-{index:04d}.wav"
                        for file in (wav, wav.with_suffix(".json")):
                            file.replace(directory / file.name)
                break
            except HTTPError as exc:
                if exc.code != 429 or attempt:
                    raise
                delay = exc.headers.get("Retry-After", "")
                time.sleep(int(delay) if delay.isdigit() else 300)


def prepare() -> None:
    sentences._prepare(CACHE, _manifest(), CORPUS_SHA256, _download)


def verify_disjoint() -> None:
    """Audit IDs and decoded audio when all three local caches are available."""
    rows = sentences.records() + confirmation.records() + records()
    if len({key for _, _, _, key in rows}) != len(rows):
        raise ValueError("Duplicate sample ID across ASR tests")
    if len({sentences._pcm_digest(path) for path, *_ in rows}) != len(rows):
        raise ValueError("Duplicate audio across ASR tests")


if __name__ == "__main__":
    prepare()
    print(f"Verified {len(records())} holdout clips in {CACHE} (100 Mandarin, 100 English)")
