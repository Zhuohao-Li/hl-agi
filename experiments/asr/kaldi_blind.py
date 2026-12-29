"""A locked 80+80 sample of AISHELL-1 and LibriSpeech test-clean for Kaldi.

AISHELL-1 (Apache 2.0) and LibriSpeech (CC BY 4.0). See sentences.py for
attribution, dataset revisions and split sizes. No decoding is performed.
"""

import argparse
import json
import wave
from hashlib import sha256
from pathlib import Path

from . import aishell_train, holdout, kaldi_checkset, libri_train, sentences

CACHE = Path(__file__).resolve().parents[2] / ".cache/asr/kaldi_blind"
EARLIER = (*kaldi_checkset.EARLIER, kaldi_checkset)
SOURCE_SHA256 = "c036921fb60bd94aba474274297ee207702a4b8940cd4cf567407db9879ffb9a"
CORPUS_SHA256 = "8c3e0e37a5b802920c1d81a9745b1e6e2474d15a0a305543dd56fcd44dca2f84"


def _sample(used: set[tuple[str, int]]) -> sentences.Manifest:
    """Start 3/8 into each of 80 bins, advancing only on preexisting collisions."""
    result = []
    for lang, (*_, total) in sentences.SOURCES.items():
        for i in range(80):
            index = (8 * i + 3) * total // 640
            while (lang, index) in used:
                index += 1
            if index >= (i + 1) * total // 80:
                raise ValueError(f"No unused {lang} row in bin {i}")
            result.append((lang, index))
    return result


def _provenance(manifest: sentences.Manifest) -> bytes:
    return json.dumps((sentences.SOURCES, manifest)).encode()


def _manifest() -> sentences.Manifest:
    earlier = {item for source in EARLIER for item in source._manifest()}
    selected = _sample(earlier)
    if sha256(_provenance(selected)).hexdigest() != SOURCE_SHA256:
        raise ValueError("Blind sample indices or source revisions changed")
    return selected


def _stage(manifest: sentences.Manifest) -> Path:
    """Keep completed pages across interrupted runs, using the sequential rate limiter."""
    pending = CACHE / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    lock = CACHE / "manifest.json"
    if lock.exists():
        if lock.read_bytes() != _provenance(manifest):
            raise ValueError("Cannot resume a different blind sample")
    else:
        lock.write_bytes(_provenance(manifest))
    missing = []
    for lang, index in manifest:
        wav = pending / f"{lang}-{index:04d}.wav"
        if not wav.is_file() or not wav.with_suffix(".json").is_file():
            missing.append((lang, index))
    if missing:
        holdout._download(pending, missing)
    return pending


def prepare() -> None:
    manifest = _manifest()
    try:
        sentences._verify(CACHE, manifest, CORPUS_SHA256)
        return
    except (FileNotFoundError, KeyError, TypeError, ValueError, EOFError, wave.Error):
        pass
    pending = _stage(manifest)
    for wav, *_ in sentences._verify(pending, manifest, CORPUS_SHA256):
        for path in (wav, wav.with_suffix(".json")):
            path.replace(CACHE / path.name)


def records() -> list[sentences.Record]:
    return sentences._load(CACHE, _manifest(), CORPUS_SHA256, "kaldi_blind")


def verify_disjoint(*additional):
    """Compare original IDs and decoded PCM with earlier splits and both training caches."""
    rows = records()
    ids = {key for _, _, _, key in rows}
    digests = {sentences._pcm_digest(path) for path, *_ in rows}
    if len(ids) != len(rows) or len(digests) != len(rows):
        raise ValueError("Repeated sample ID or PCM inside the blind sample")
    for source in (*EARLIER, aishell_train, libri_train, *additional):
        for path, _, _, key in source.records():
            if key in ids:
                raise ValueError(f"Blind sample ID already used: {key}")
            if sentences._pcm_digest(path) in digests:
                raise ValueError(f"Blind PCM already used: {path.name}")
    return rows


def export(base: Path):
    """Use one speaker per utterance to keep adaptation strictly recording-local."""
    from .kaldi_data import write_rows

    rows = verify_disjoint()
    for lang in ("zh", "en"):
        chosen = (r for r in rows if r[2] == lang)
        items = [
            (path, text, f"blind-{lang}-{i:03d}", key)
            for i, (path, text, _, key) in enumerate(chosen)
        ]
        count, speakers = write_rows(lang, base / lang, "blind", items)
        print(f"{lang} blind {count} utterances, {speakers} independent speaker IDs")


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
