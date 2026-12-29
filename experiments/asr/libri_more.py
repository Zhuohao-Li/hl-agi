"""Prepare additional LibriSpeech train-clean-100 speech (CC BY 4.0).

LibriSpeech © 2014 Vassil Panayotov, https://www.openslr.org/12/. Uses the
OpenSLR mirror and immutable revision from english_text. Prepare libri_train
first so its verified manifest can exclude duplicate utterances. Then run:
uv run --with pyarrow==19.0.1 --with soundfile==0.13.1 python -m experiments.asr.libri_more
"""

import csv
import hashlib
import io
import re
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from . import english_text as source
from . import libri_train
from .sentences import _pcm_digest

CACHE = libri_train.CACHE.with_name("libri_more")
# Fixed 100-utterance row groups chosen to cover new speakers. Omit shard
# 0006 entirely because it includes the held-out development speaker 460.
GROUPS = {
    0: (1, 3, 6),
    1: (1, 3, 17),
    2: (1, 3, 5),
    3: (0, 2, 12),
    4: (0, 2),
    5: (1, 7),
    7: (1, 3),
    8: (0, 12),
    9: (0, 2),
    10: (0, 2),
    11: (0, 3),
    12: (0, 2),
    13: (0, 2),
}
MANIFEST_SHA256 = "07abcbf5fe633735c1051582e9e6cbcdecc8513612ae73cc9051791b65ab9f36"
CHUNK = 1024 * 1024


def _range(shard, start, end):
    if (
        shard not in GROUPS
        or not 0 <= start < end <= source.SIZES[shard]
        or end - start > 32_000_000
    ):
        raise ValueError("Unexpected train-clean-100 range")
    size = source.SIZES[shard]
    url = f"{source.BASE}/{shard:04d}.parquet"
    return b"".join(_fetch(url, size, a, min(a + CHUNK, end)) for a in range(start, end, CHUNK))


def _fetch(url, size, start, end):
    """Retry small independent byte ranges so a stalled request loses at most 1 MiB."""
    req = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=60) as stream:
                if stream.status != 206 or stream.headers.get("Content-Range") != (
                    f"bytes {start}-{end - 1}/{size}"
                ):
                    raise ValueError("Unexpected audio byte range")
                data = stream.read(end - start + 1)
                if len(data) != end - start:
                    raise ValueError("Incomplete audio column")
                return data
        except (URLError, TimeoutError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _footer(shard):
    path = CACHE / f"{shard:04d}.meta"
    if not path.exists():
        size = source.SIZES[shard]
        trailer = _range(shard, size - 8, size)
        start = size - 8 - int.from_bytes(trailer[:4], "little")
        path.write_bytes(b"PAR1" + _range(shard, start, size - 8) + trailer)
    return path.read_bytes()


def _group(key):
    """Open a sparse Parquet file covering just the desired audio and labels."""
    import pyarrow.parquet as pq

    i, j = key
    footer = _footer(i)
    group = pq.read_metadata(io.BytesIO(footer)).row_group(j)
    columns = [group.column(k) for k in range(group.num_columns)]
    wanted = ["audio.bytes", "text", "speaker_id", "id"]
    if [columns[k].path_in_schema for k in (1, 3, 4, 6)] != wanted:
        raise ValueError("Unexpected training schema")
    with tempfile.TemporaryFile(dir=CACHE) as sparse:
        sparse.write(b"PAR1")
        sparse.seek(source.SIZES[i] - len(footer) + 4)
        sparse.write(footer[4:])
        for lo, hi, ext in ((3, 6, "txtbin"), (1, 1, "bin")):
            start = columns[lo].dictionary_page_offset
            end = columns[hi].dictionary_page_offset + columns[hi].total_compressed_size
            path = CACHE / f"g{i:02d}-{j:02d}.{ext}"
            if not path.exists() or path.stat().st_size != end - start:
                path.write_bytes(_range(i, start, end))
            sparse.seek(start)
            sparse.write(path.read_bytes())
        return (
            pq.ParquetFile(sparse).read_row_group(j, columns=wanted, use_threads=False).to_pylist()
        )


def _old():
    path = libri_train.CACHE / "manifest.csv"
    libri_train._verify_manifest(path)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {r["id"] for r in rows}, {r["pcm_sha256"] for r in rows}


def _convert(row):
    uid, speaker, text = row["id"], str(row["speaker_id"]), row["text"]
    if speaker == source.DEV_SPEAKER or not re.fullmatch(r"\d+-\d+-\d+", uid):
        raise ValueError("Invalid training ID or held-out speaker")
    if uid.split("-")[0] != speaker or not text.strip():
        raise ValueError("Invalid training transcript")
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(row["audio"]["bytes"])) as f:
        if (f.channels, f.samplerate, f.subtype) != (1, 16000, "PCM_16"):
            raise ValueError("Expected mono 16 kHz 16-bit audio")
        pcm = f.read(dtype="int16").astype("<i2", copy=False).tobytes()
        if not pcm or len(pcm) != f.frames * 2:
            raise ValueError("Incomplete FLAC")
    return uid, text, pcm


def _extract(key):
    rows = _group(key)
    result = []
    for row in rows:
        uid, text, pcm = _convert(row)
        path = CACHE / f"{uid}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(pcm)
        result.append((uid, text, len(pcm) // 2, hashlib.sha256(pcm).hexdigest()))
    return result


def _manifest(groups, ids, hashes):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["id", "text", "frames", "pcm_sha256"])
    for group in groups:
        for uid, text, frames, digest in group:
            if uid in ids or digest in hashes:
                continue
            ids.add(uid)
            hashes.add(digest)
            writer.writerow((uid, text, frames, digest))
    return output.getvalue().encode()


def _verify(data):
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected training transcripts or audio")


def records() -> list[tuple[Path, str, str, str]]:
    """Return verified (WAV path, transcript, speaker ID, utterance ID) tuples."""
    path = CACHE / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError("Run python -m experiments.asr.libri_more")
    data = path.read_bytes()
    _verify(data)
    result = []
    for row in csv.DictReader(io.StringIO(data.decode())):
        key = row["id"]
        path = CACHE / f"{key}.wav"
        if _pcm_digest(path) != row["pcm_sha256"]:
            raise ValueError(f"Changed training audio: {key}")
        result.append((path, row["text"], key.partition("-")[0], key))
    return result


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        records()
        return
    except (FileNotFoundError, ValueError, EOFError, wave.Error):
        pass
    old = _old()
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_footer, GROUPS))
        keys = [(i, j) for i, indexes in GROUPS.items() for j in indexes]
        data = _manifest(pool.map(_extract, keys), *old)
    _verify(data)
    (CACHE / "manifest.csv").write_bytes(data)


if __name__ == "__main__":
    prepare()
    print(f"Verified {len(records())} new train-clean-100 recordings")
