"""Prepare short open-vocabulary tests with python -m experiments.asr.sentences.

AISHELL-1, Beijing Shell Shell Technology, Apache 2.0 (https://www.openslr.org/33/).
LibriSpeech, V. Panayotov et al., CC BY 4.0 (https://www.openslr.org/12/).
Sample 20 fixed rows per test split. English FLAC is decoded losslessly to WAV.
"""

import json
import shutil
import subprocess
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "sentences"
SERVER = "https://datasets-server.huggingface.co"
SOURCES = {
    "zh": (
        "knoveleng/aishell1-mandarin",
        "default",
        "c6dde006238091dc7c81cf5888208140bba33cba",
        7176,
    ),
    "en": ("openslr/librispeech_asr", "clean", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1", 2620),
}
CORPUS_SHA256 = "f4ab55dbea9590d9fa70bce94dd2d92191d321aba74a833807c1c7c0b4672887"
type Record = tuple[Path, str, str, str]
type Manifest = list[tuple[str, int]]


def _manifest() -> Manifest:
    return [(lang, i * total // 20) for lang, (*_, total) in SOURCES.items() for i in range(20)]


def _pcm_digest(path: Path) -> str:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
            raise ValueError(f"Expected mono 16 kHz 16-bit PCM in {path}")
        return sha256(wav.readframes(wav.getnframes())).hexdigest()


def _verify(directory: Path, manifest: Manifest, digest: str) -> list[Record]:
    rows = []
    fingerprint = []
    for lang, index in manifest:
        path = directory / f"{lang}-{index:04d}.wav"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        text, key = meta["text"], meta["id"]
        rows.append((path, text, lang, key))
        # Verify the actual decoded samples, independent of the platform's WAV header.
        fingerprint.append((lang, index, key, text, _pcm_digest(path)))
    if sha256(json.dumps(fingerprint).encode()).hexdigest() != digest:
        raise ValueError("Sentence audio or transcripts changed")
    return rows


def _load(cache: Path, manifest: Manifest, digest: str, module: str) -> list[Record]:
    try:
        return _verify(cache, manifest, digest)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Run python -m experiments.asr.{module}") from exc
    except (KeyError, TypeError, ValueError, EOFError, wave.Error) as exc:
        raise ValueError(f"Invalid sentence cache. Run python -m experiments.asr.{module}") from exc


def records() -> list[Record]:
    """Read verified local (WAV path, verbatim transcript, language, sample ID) rows."""
    return _load(CACHE, _manifest(), CORPUS_SHA256, "sentences")


def _get(url: str) -> tuple[bytes, str | None]:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read(1_500_001)
                if len(data) > 1_500_000:
                    raise ValueError("Unexpectedly large ASR response")
                return data, response.headers.get("X-Revision")
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code == 429):
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _decode(src: Path, dst: Path) -> None:
    if shutil.which("afconvert"):
        args = ["afconvert", "-f", "WAVE", "-d", "LEI16", src, dst]
    elif shutil.which("ffmpeg"):
        args = ["ffmpeg", "-v", "error", "-nostdin", "-i", src, "-c:a", "pcm_s16le", dst]
    else:
        raise RuntimeError("Decoding LibriSpeech requires macOS afconvert or FFmpeg")
    subprocess.run(args, check=True)


def _fetch(directory: Path, item: tuple[str, int]) -> None:
    _fetch_batch(directory, [item])


def _fetch_batch(directory: Path, items: Manifest) -> None:
    """Fetch a single metadata page and download only the selected audio rows."""
    lang, index = items[0]
    dataset, config, revision, total = SOURCES[lang]
    length = items[-1][1] - index + 1
    if length > 100 or any(key != lang or not index <= i < index + length for key, i in items):
        raise ValueError("Rows must fit in one metadata page from one dataset")
    query = urlencode(
        {"dataset": dataset, "config": config, "split": "test", "offset": index, "length": length}
    )
    data, actual = _get(f"{SERVER}/rows?{query}")
    if actual != revision:
        raise ValueError(f"Unexpected {dataset} revision: {actual}")
    page = json.loads(data)
    rows = {entry["row_idx"]: entry["row"] for entry in page["rows"]}
    if page["num_rows_total"] != total or any(i not in rows for _, i in items):
        raise ValueError(f"Unexpected test split for {dataset}")
    for _, i in items:
        _save_row(directory, lang, i, rows[i])


def _save_row(directory: Path, lang: str, index: int, row: dict) -> None:
    dataset, config, revision, _ = SOURCES[lang]
    path = directory / f"{lang}-{index:04d}.wav"
    # The rows endpoint returns short-lived signed URLs. Never persist the signature.
    url = row["audio"][0]["src"]
    prefix = f"{SERVER}/cached-assets/{dataset}/--/{revision}/--/{config}/test/{index}/"
    if not url.startswith(prefix):
        raise ValueError(f"Unexpected audio source for {path.name}")
    audio, _ = _get(url)
    if audio.startswith(b"fLaC"):
        source = path.with_suffix(".flac")
        source.write_bytes(audio)
        _decode(source, path)
    elif audio.startswith(b"RIFF"):
        path.write_bytes(audio)
    else:
        raise ValueError(f"Unexpected audio format for {path.name}")
    meta = {"text": row["text"], "id": row.get("id", path.stem)}
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def _download(directory: Path, manifest: Manifest) -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: _fetch(directory, item), manifest))


def _prepare(
    cache: Path,
    manifest: Manifest,
    digest: str,
    download: Callable[[Path, Manifest], None] = _download,
) -> None:
    try:
        _verify(cache, manifest, digest)
        return
    except (FileNotFoundError, KeyError, TypeError, ValueError, EOFError, wave.Error):
        pass
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temp:
        work = Path(temp)
        download(work, manifest)
        for wav, *_ in _verify(work, manifest, digest):
            for file in (wav, wav.with_suffix(".json")):
                file.replace(cache / file.name)


def prepare() -> None:
    _prepare(CACHE, _manifest(), CORPUS_SHA256)


if __name__ == "__main__":
    prepare()
    print(f"Verified {len(records())} ASR test clips in {CACHE} (20 Mandarin, 20 English)")
