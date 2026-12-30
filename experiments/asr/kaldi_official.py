"""Cache the full official ASR tests without training, decoding or scoring.

LibriSpeech test-clean, © 2014 Vassil Panayotov, CC BY 4.0, https://www.openslr.org/12/.
AISHELL-1 test, Beijing Shell Shell Technology, Apache 2.0, https://www.openslr.org/33/.
Parquet mirrors and immutable revisions match sentences.SOURCES. English FLAC
is decoded losslessly. All Kaldi transcripts use speech.tokens via kaldi_data.

Download once with python -m experiments.asr.kaldi_official --download.
Then run offline with PyArrow 19.0.1 and SoundFile 0.13.1 using --prepare.
Add --audit to replay both source files and six previously verified samples.
The default checks WAVs and normalized references locally without Parquet.
Use --export .cache/kaldi only for the frozen system's final evaluation.
"""

import argparse
import hashlib
import io
import json
import time
import wave
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import kaldi_audit, kaldi_blind, kaldi_data, sentences
from .speech import tokens

CACHE = sentences.CACHE.with_name("kaldi_official")
# LFS SHA-256 at the pinned revisions. Fetch exactly these four test files.
SHARDS = {
    "en": (
        (
            "clean/test/0000.parquet",
            350452636,
            "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0",
        ),
    ),
    "zh": (
        (
            "data/test-00000-of-00003.parquet",
            384478682,
            "f5165f81ce7e5808835a10ac52fe3c57b9656e6f4e7207c77f0d86753fd3f422",
        ),
        (
            "data/test-00001-of-00003.parquet",
            374496840,
            "48b49b8494ee39f51cd598f3c065e903057c7aa10e90e6af4f7796a37c657fc5",
        ),
        (
            "data/test-00002-of-00003.parquet",
            397384148,
            "e84fed1521d136c06210b6fd5f157c3ee229c15532185d41d83e99c13979b064",
        ),
    ),
}
CHUNK = 4 << 20
RATE = 5 << 20
EARLIER = (*kaldi_blind.EARLIER, kaldi_blind)
# Locked before the full download, using only the six verified sample caches.
# Each entry covers (sample name, row, true source ID, normalized tokens, PCM hash).
SAMPLE_SHA256 = {
    "zh": "a49fbcb2d3da42b2e5faba4555e200d73cef28a55cd85b492ba3d197dee6d24b",
    "en": "1296b6096e71521a42349c70ea39fe116cc7e2682b3c92ebedd6e565c2946b91",
}
# Full manifests derived independently from the four verified Parquet shards.
CORPUS_SHA256 = {
    "en": "7bb59c7313fbe3d840078fc42f61806b2868eb0d79ba0fbb063c3f3bdeef226c",
    "zh": "1052aeb977fca8861763ff63566eabd5dd381299b224a066adc1e898bd1be9a9",
}


def _download(url, path, size):
    """One request at a time. Preserve received prefixes even on interruption."""
    start = path.stat().st_size if path.exists() else 0
    if not 0 <= start <= size:
        raise ValueError(f"Oversized partial file {path.name}")
    failures = 0
    with path.open("ab") as out:
        while start < size:
            end = min(start + CHUNK, size)
            request = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
            try:
                begin = time.monotonic()
                with urlopen(request, timeout=60) as response:
                    expected = f"bytes {start}-{end - 1}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Incorrect test shard byte range")
                    length = end - start
                    while start < end:
                        data = response.read(min(128 << 10, end - start))
                        if not data:
                            raise IncompleteRead(b"")
                        out.write(data)
                        start += len(data)
                    out.flush()
                time.sleep(max(0, length / RATE - (time.monotonic() - begin)))
                failures = 0
            except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
                failures += 1
                if failures >= 5:
                    raise
                if isinstance(error, HTTPError) and error.code < 500 and error.code != 429:
                    raise
                time.sleep(
                    60 if isinstance(error, HTTPError) and error.code == 429 else 2**failures
                )


def _source(lang, shard, download=False):
    name, size, digest = shard
    dataset, _, revision, _ = sentences.SOURCES[lang]
    path = CACHE / "parquet" / name
    target = path
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        target = path.with_suffix(".part")
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{name}"
        _download(url, target, size)
    with target.open("rb") as stream:
        if (
            target.stat().st_size != size
            or hashlib.file_digest(stream, "sha256").hexdigest() != digest
        ):
            raise ValueError(f"Incorrect size or SHA-256 for {target.name}")
    if target != path:
        target.replace(path)
    return path


def download(languages=SHARDS):
    for lang in languages:
        for shard in SHARDS[lang]:
            path = _source(lang, shard, download=True)
            print(f"Verified {path.name} ({shard[1]} bytes)", flush=True)


def _digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _overlap(lang, rows=None):
    """Reproduce the pinned intersections from old samples or from a full split."""
    sample = []
    used = set()
    for source in EARLIER:
        name = source.__name__.split(".")[-1]
        manifest = source._manifest()
        if rows is None:
            pairs = zip(manifest, source.records(), strict=True)
        else:
            pairs = ((item, rows[item[1]]) for item in manifest if item[0] == lang)
        for (language, index), (path, text, actual, original) in pairs:
            if language != actual:
                raise ValueError("Unexpected language in official sample")
            if language != lang:
                continue
            if index in used:
                raise ValueError("Overlapping historical samples")
            used.add(index)
            key = kaldi_audit.identify(lang, original)[0]
            sample.append((name, index, key, tokens(text, lang), sentences._pcm_digest(path)))
    if _digest(sample) != SAMPLE_SHA256[lang]:
        raise ValueError(f"Changed {lang} sample indices, IDs, normalized references or PCM")
    return len(sample)


def _pcm(reader):
    if reader.getparams()[:3] != (1, 2, 16000):
        raise ValueError("Expected 16 kHz mono PCM16")
    pcm = reader.readframes(reader.getnframes())
    if not pcm or len(pcm) != reader.getnframes() * 2:
        raise ValueError("Empty or truncated WAV")
    return pcm


def _convert(lang, index, row):
    data = io.BytesIO(row["audio"]["bytes"])
    if lang == "zh":
        key = kaldi_audit.identify(lang, f"zh-{index:04d}")[0]
        if row["audio"]["path"] != key + ".wav":
            raise ValueError("Unexpected AISHELL-1 test row order")
        with wave.open(data) as reader:
            pcm = _pcm(reader)
        if not abs(len(pcm) / 32000 - row["duration"]) <= 0.00011:
            raise ValueError("Incorrect AISHELL-1 recording duration")
    else:
        import soundfile as sf

        key, speaker = kaldi_audit.identify(lang, row["id"])
        if str(row["speaker_id"]) != speaker:
            raise ValueError("Incorrect LibriSpeech speaker ID")
        with sf.SoundFile(data) as reader:
            if (reader.channels, reader.samplerate, reader.subtype) != (1, 16000, "PCM_16"):
                raise ValueError("Expected 16 kHz mono PCM16")
            pcm = reader.read(dtype="int16").astype("<i2", copy=False).tobytes()
            if not pcm or len(pcm) != reader.frames * 2:
                raise ValueError("Empty or truncated LibriSpeech audio")
    return key, row["text"], pcm


def _source_rows(lang):
    import pyarrow.parquet as pq

    index = 0
    fields = ["audio", "text"] + (["duration"] if lang == "zh" else ["id", "speaker_id"])
    for shard in SHARDS[lang]:
        with pq.ParquetFile(_source(lang, shard)) as table:
            for batch in table.iter_batches(batch_size=32, columns=fields, use_threads=False):
                for row in batch.to_pylist():
                    yield _convert(lang, index, row)
                    index += 1


def _manifest(lang, rows):
    """Bind source provenance, verbatim references, tokenization and each WAV."""
    if len(rows) != sentences.SOURCES[lang][-1]:
        raise ValueError("Wrong number of official test records")
    if len({r[0] for r in rows}) != len(rows) or len({r[2] for r in rows}) != len(rows):
        raise ValueError("Duplicate official test ID or PCM")
    normalized = [tokens(text, lang) for _, text, _ in rows]
    if not all(normalized):
        raise ValueError("Empty normalized official reference")
    return json.dumps(
        (sentences.SOURCES[lang], "test", SHARDS[lang], _digest(normalized), rows),
        ensure_ascii=False,
    ).encode()


def _extract(lang, folder=None):
    rows = []
    for i, (key, text, pcm) in enumerate(_source_rows(lang)):
        if folder is not None:
            with wave.open(str(folder / f"{i:04d}.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(pcm)
        rows.append((key, text, hashlib.sha256(pcm).hexdigest()))
    return _manifest(lang, rows)


def _verify(lang, folder, seen=None):
    manifest = (folder / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != CORPUS_SHA256[lang]:
        raise ValueError(f"Damaged {lang} official test manifest")
    details = json.loads(manifest)[-1]
    if manifest != _manifest(lang, details):
        raise ValueError(f"Changed {lang} source or tokenization")
    rows = []
    for i, (key, text, digest) in enumerate(details):
        if seen is not None:
            if key in seen or digest in seen:
                raise ValueError("Duplicate official test ID or PCM across languages")
            seen.update((key, digest))
        path = folder / f"{i:04d}.wav"
        with wave.open(str(path)) as wav:
            if hashlib.sha256(_pcm(wav)).hexdigest() != digest:
                raise ValueError(f"Changed PCM in {path.name}")
        rows.append((path, text, lang, key))
    _overlap(lang, rows)
    return rows


def records(lang=None):
    """Offline (WAV, transcript, language, true source ID), in Parquet order."""
    if lang is None:
        seen = set()
        return [row for language in SHARDS for row in _verify(language, CACHE / language, seen)]
    if lang not in SHARDS:
        raise ValueError("Expected en or zh")
    return _verify(lang, CACHE / lang)


def prepare(lang):
    """One-time offline extraction from SHA-verified shards. Publish only after validation."""
    if lang not in SHARDS:
        raise ValueError("Expected en or zh")
    destination = CACHE / lang
    if destination.exists():
        return records(lang)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as temp:
        folder = Path(temp)
        manifest = _extract(lang, folder)
        (folder / "manifest.json").write_bytes(manifest)
        rows = _verify(lang, folder)
        folder.rename(destination)
    return [(destination / path.name, *rest) for path, *rest in rows]


def audit(lang):
    """Rebuild the manifest independently from pinned shards and recheck old caches."""
    rows = records(lang)
    if _extract(lang) != (CACHE / lang / "manifest.json").read_bytes():
        raise ValueError("Official test cache differs from pinned source")
    return len(rows), _overlap(lang)


def _write(base, lang, rows):
    items = [
        (path, text, f"official-{lang}-{i:04d}", key) for i, (path, text, _, key) in enumerate(rows)
    ]
    return kaldi_data.write_rows(lang, base / lang, "official", items)


def export(base, lang):
    """Write only data/official. Never share an adaptation ID between utterances."""
    return _write(base, lang, records(lang))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=SHARDS, help="Limit work to one language")
    parser.add_argument("--download", action="store_true", help="Fetch pinned Parquet files only")
    parser.add_argument("--prepare", action="store_true", help="Convert cached shards to WAV")
    parser.add_argument("--audit", action="store_true", help="Replay shards and sample caches")
    parser.add_argument("--export", type=Path, help="Kaldi base directory for the frozen run")
    args = parser.parse_args()
    languages = [args.lang] if args.lang else SHARDS
    if args.download:
        download(languages)
        if not (args.prepare or args.audit or args.export):
            return
    if args.prepare:
        for lang in languages:
            prepare(lang)
    all_rows = records(args.lang)
    for lang in languages:
        rows = [r for r in all_rows if r[2] == lang]
        count = audit(lang)[1] if args.audit else _overlap(lang, rows)
        print(f"{lang} verified {len(rows)} official recordings, {count} previously sampled")
        if args.export:
            print(lang, "utterances and independent speakers", _write(args.export, lang, rows))


if __name__ == "__main__":
    main()
