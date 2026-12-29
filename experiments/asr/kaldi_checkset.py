"""A fixed, independent 40+40 sentence confirmation sample for Kaldi.

AISHELL-1 (Apache 2.0) and LibriSpeech test-clean (CC BY 4.0). See
experiments.asr.sentences for attribution and pinned dataset revisions.
"""

import argparse
from pathlib import Path

from . import aishell_train, confirmation, fresh, holdout, libri_train, sentences

CACHE = Path(__file__).resolve().parents[2] / ".cache/asr/kaldi_checkset"
EARLIER = (sentences, confirmation, holdout, fresh)
CORPUS_SHA256 = "139df5c29e883d724a3eb4e3b19d0541a121bbc80ea4957fe2d38f99d2cd8f08"


def _manifest() -> sentences.Manifest:
    """Take the point 1/8 into each of 40 equal bins, advancing past older samples."""
    used = {item for subset in EARLIER for item in subset._manifest()}
    result = []
    for lang, (*_, total) in sentences.SOURCES.items():
        for i in range(40):
            index = (8 * i + 1) * total // 320
            while (lang, index) in used:
                index += 1
            if index >= (i + 1) * total // 40:
                raise ValueError("No unused row left in the confirmation bin")
            result.append((lang, index))
            used.add((lang, index))
    return result


def prepare() -> None:
    sentences._prepare(CACHE, _manifest(), CORPUS_SHA256, holdout._download)


def records() -> list[sentences.Record]:
    """Verify sample IDs, transcripts and decoded PCM against the pinned fingerprint."""
    return sentences._load(CACHE, _manifest(), CORPUS_SHA256, "kaldi_checkset")


def verify_disjoint():
    """Audit against every prior evaluation and both full training caches, including dev."""
    rows = records()
    keys = {key for _, _, _, key in rows}
    pcm = {sentences._pcm_digest(path) for path, *_ in rows}
    if len(keys) != len(rows) or len(pcm) != len(rows):
        raise ValueError("Repeated sample ID or PCM in confirmation set")
    for source in (*EARLIER, aishell_train, libri_train):
        for path, _, _, key in source.records():
            if key in keys:
                raise ValueError(f"Confirmation sample ID already used: {key}")
            if sentences._pcm_digest(path) in pcm:
                raise ValueError(f"Confirmation PCM already used: {path.name}")
    return rows


def export(base: Path):
    """Use one speaker per utterance to avoid sharing any adaptation across recordings."""
    from .kaldi_data import write_rows

    rows = verify_disjoint()
    for lang in ("zh", "en"):
        subset = (r for r in rows if r[2] == lang)
        items = [
            (path, text, f"check-{lang}-{i:03d}", key)
            for i, (path, text, _, key) in enumerate(subset)
        ]
        size, speakers = write_rows(lang, root=base / lang, split="check", records=items)
        print(f"{lang} check {size} utterances, {speakers} independent speaker IDs")


def main():
    from .kaldi_setup import BASE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE, type=Path)
    args = parser.parse_args()
    prepare()
    export(args.base)
    print("Verified corpus SHA-256", CORPUS_SHA256)


if __name__ == "__main__":
    main()
