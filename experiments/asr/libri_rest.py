"""Finish the training-only LibriSpeech clean 100-hour set for Kaldi.

LibriSpeech © 2014 Vassil Panayotov, https://www.openslr.org/12/, CC BY 4.0.
Uses the fixed OpenSLR revision that supplied english_text and libri_more.
Prepare libri_train, english_text and libri_more first, then run
uv run --with pyarrow==19.0.1 --with soundfile==0.13.1 python -m experiments.asr.libri_rest
"""

import csv
import hashlib
import io
import json
import tempfile
import time
import wave
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import english_text as source
from . import libri_more as more
from .sentences import _pcm_digest

CACHE = more.CACHE.with_name("libri_rest")
SERVER = "https://datasets-server.huggingface.co"
DATASET = "openslr/librispeech_asr"
LIMIT = 8_000_000_000
# These 126 consecutive source rows were excluded from the pinned transcript TSV.
HELD_START = 12_302
HELD_COUNT = 126
MANIFEST_SHA256 = "690d28272b6b9cebb9c9e50d69ec27078d0369f37fdf1e54615ae8a1438dde54"


def _known():
    ids, hashes = more._old()
    data = (more.CACHE / "manifest.csv").read_bytes()
    more._verify(data)
    for row in csv.DictReader(io.StringIO(data.decode())):
        ids.add(row["id"])
        hashes.add(row["pcm_sha256"])
    return ids, hashes


def _groups(known):
    """Restore source positions without consulting the held-out audio."""
    data = (source.CACHE / "train.100.tsv").read_bytes()
    source._decode(data)
    rows = list(csv.reader(io.StringIO(data.decode()), delimiter="\t"))
    if len(rows) + HELD_COUNT != source.SOURCE_ROWS:
        raise ValueError("Unexpected train-clean-100 size")
    groups = defaultdict(list)
    shard_len, extra = divmod(source.SOURCE_ROWS, len(source.SIZES))
    # Hugging Face spreads the remainder over the first shards.
    starts = [i * shard_len + min(i, extra) for i in range(len(source.SIZES))]
    for pos, (key, text) in enumerate(rows):
        if pos >= HELD_START:
            pos += HELD_COUNT
        if key in known:
            continue
        if key.partition("-")[0] == source.DEV_SPEAKER:
            raise ValueError("Unexpected development speaker")
        shard = bisect_right(starts, pos) - 1
        groups[shard, (pos - starts[shard]) // 100].append((pos, key, text))
    return groups


class _Download:
    """Count requested ranges, including retries, across resumable runs."""

    def __init__(self):
        self.log = CACHE / "network.csv"
        self.lock = Lock()
        self.used = 0
        if self.log.exists():
            self.used = sum(int(row[0]) for row in csv.reader(self.log.read_text().splitlines()))

    def _read(self, reply, count, name):
        payload = None
        with self.lock:
            if self.used + (count or 2_000_000) > LIMIT:
                raise ValueError("LibriSpeech download budget exhausted")
            # Streaming responses may omit Content-Length.
            if not count:
                payload = reply.read(2_000_000)
                count = len(payload)
            self.used += count
            with self.log.open("a") as stream:
                stream.write(f"{count},{name}\n")
        if payload is None:
            payload = reply.read(count)
            if len(payload) != count:
                raise IncompleteRead(payload)
        return payload

    def get(self, url, name, *, bounds=None):
        req = Request(url)
        if bounds:
            start, end, size = bounds
            if not 0 <= start < end <= size or end - start > 2_000_000:
                raise ValueError("Invalid Parquet range")
            req.add_header("Range", f"bytes={start}-{end - 1}")
        for attempt in range(5):
            try:
                with urlopen(req, timeout=60) as reply:
                    if bounds and (
                        reply.status != 206
                        or reply.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{size}"
                    ):
                        raise ValueError("Unexpected Parquet byte range")
                    length = end - start if bounds else int(reply.headers.get("Content-Length", 0))
                    if not 0 <= length <= 2_000_000:
                        raise ValueError("Unexpected training response size")
                    return self._read(reply, length, name)
            except (OSError, IncompleteRead) as exc:
                if attempt == 4:
                    raise
                if isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                    raise
                wait = 2**attempt
                if isinstance(exc, HTTPError):
                    delay = exc.headers.get("Retry-After", "")
                    if exc.code == 429:
                        wait *= 60
                    if delay.isdecimal():
                        wait = max(wait, int(delay))
                time.sleep(wait)


def _asset_urls(rows, network):
    """Only ask for contiguous runs of *new* training IDs in mixed groups."""
    start = 0
    while start < len(rows):
        end = start + 1
        while end < len(rows) and rows[end][0] == rows[end - 1][0] + 1:
            end += 1
        offset = rows[start][0]
        url = (
            f"{SERVER}/rows?dataset=openslr%2Flibrispeech_asr&config=clean&split=train.100"
            f"&offset={offset}&length={end - start}"
        )
        result = json.loads(network.get(url, f"labels-{offset}"))
        for expected, item in zip(rows[start:end], result["rows"], strict=True):
            pos, key, text = expected
            actual = item["row"]
            if item["row_idx"] != pos or actual["id"] != key or actual["text"] != text:
                raise ValueError(f"Unexpected source row for {key}")
            target = (
                f"{SERVER}/cached-assets/{DATASET}/--/{source.REVISION}/--/clean/"
                f"train.100/{pos}/audio/audio.flac"
            )
            url = actual["audio"][0]["src"]
            if url.partition("?")[0] != target:
                raise ValueError("Unexpected LibriSpeech training asset")
            yield key, url
        start = end


def _assets(rows, network, pool):
    missing = [r for r in rows if not (CACHE / f"{r[1]}.flac").exists()]

    def fetch(pair):
        key, url = pair
        data = network.get(url, key)
        if not data.startswith(b"fLaC"):
            raise ValueError(f"Expected lossless audio for {key}")
        (CACHE / f"{key}.flac").write_bytes(data)

    list(pool.map(fetch, _asset_urls(missing, network)))


def _footer(i, network):
    # Most Parquet footers were already cached while preparing libri_more.
    cached = more.CACHE / f"{i:04d}.meta"
    if cached.exists():
        return cached.read_bytes()
    path = CACHE / cached.name
    if not path.exists():
        size = source.SIZES[i]
        url = f"{source.BASE}/{i:04d}.parquet"
        tail = network.get(url, f"trailer-{i}", bounds=(size - 8, size, size))
        start = size - 8 - int.from_bytes(tail[:4], "little")
        footer = network.get(url, f"footer-{i}", bounds=(start, size - 8, size))
        path.write_bytes(b"PAR1" + footer + tail)
    return path.read_bytes()


def _column(i, path, column, network, pool):
    start = column.dictionary_page_offset
    end = start + column.total_compressed_size
    if path.exists() and path.stat().st_size == end - start:
        return
    size = source.SIZES[i]
    url = f"{source.BASE}/{i:04d}.parquet"

    def chunk(a):
        file = path.with_suffix(f".{a}.part")
        b = min(a + more.CHUNK, end)
        if not file.exists() or file.stat().st_size != b - a:
            file.write_bytes(network.get(url, f"{i}-{a}", bounds=(a, b, size)))
        return file

    parts = list(pool.map(chunk, range(start, end, more.CHUNK)))
    with path.with_suffix(".pending").open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    path.with_suffix(".pending").replace(path)
    for part in parts:
        part.unlink()


def _audio(key, rows, network, pool):
    """Read complete new groups in bulk and only the needed IDs in mixed groups."""
    import pyarrow.parquet as pq

    i, j = key
    footer = _footer(i, network)
    group = pq.read_metadata(io.BytesIO(footer)).row_group(j)
    if len(rows) < group.num_rows:
        _assets(rows, network, pool)
        for _, uid, _ in rows:
            yield (CACHE / f"{uid}.flac").read_bytes()
        return

    ids = {uid for _, uid, _ in rows}
    stats = group.column(6).statistics
    if len(ids) != group.num_rows or (min(ids), max(ids)) != (stats.min, stats.max):
        raise ValueError("Source IDs disagree with train-clean-100 row group")
    col = group.column(1)
    if col.path_in_schema != "audio.bytes":
        raise ValueError("Unexpected audio schema")
    path = CACHE / f"g{i:02d}-{j:02d}.bin"
    _column(i, path, col, network, pool)
    with tempfile.TemporaryFile(dir=CACHE) as sparse:
        sparse.write(b"PAR1")
        sparse.seek(source.SIZES[i] - len(footer) + 4)
        sparse.write(footer[4:])
        sparse.seek(col.dictionary_page_offset)
        sparse.write(path.read_bytes())
        table = pq.ParquetFile(sparse).read_row_group(j, columns=["audio.bytes"], use_threads=False)
        for audio in table["audio"]:
            yield audio["bytes"].as_py()


def _extract(key, rows, network, pool):
    i, j = key
    path = CACHE / f"g{i:02d}-{j:02d}.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            cached = list(csv.reader(stream))
        if [r[:2] for r in cached] == [[k, t] for _, k, t in rows]:
            try:
                if all(len(r) == 4 and _pcm_digest(CACHE / f"{r[0]}.wav") == r[3] for r in cached):
                    return cached
            except (FileNotFoundError, ValueError, EOFError, wave.Error):
                pass

    result = []
    for (_, uid, text), data in zip(rows, _audio(key, rows, network, pool), strict=True):
        _, _, pcm = more._convert(
            {"id": uid, "text": text, "speaker_id": uid.partition("-")[0], "audio": {"bytes": data}}
        )
        with wave.open(str(CACHE / f"{uid}.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(pcm)
        result.append((uid, text, len(pcm) // 2, hashlib.sha256(pcm).hexdigest()))
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(result)
    return result


def _verify(data):
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected train-clean-100 manifest")


def records() -> list[tuple[Path, str, str, str]]:
    """Verified new (WAV, transcript, speaker, utterance ID) in source order."""
    manifest = CACHE / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError("Run python -m experiments.asr.libri_rest")
    data = manifest.read_bytes()
    _verify(data)
    result = []
    for row in csv.DictReader(io.StringIO(data.decode())):
        uid = row["id"]
        path = CACHE / f"{uid}.wav"
        if _pcm_digest(path) != row["pcm_sha256"]:
            raise ValueError(f"Training audio changed: {uid}")
        result.append((path, row["text"], uid.partition("-")[0], uid))
    return result


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        return records()
    except (FileNotFoundError, ValueError, EOFError, wave.Error):
        pass
    known = _known()
    groups = _groups(known[0])
    network = _Download()
    with ThreadPoolExecutor(max_workers=12) as pool:

        def batches():
            for n, (key, rows) in enumerate(groups.items(), 1):
                yield _extract(key, rows, network, pool)
                print(
                    f"Decoded {n}/{len(groups)} groups, {network.used} requested bytes", flush=True
                )

        data = more._manifest(batches(), *known)
    _verify(data)
    (CACHE / "manifest.csv").write_bytes(data)
    return records()


if __name__ == "__main__":
    print(f"Verified {len(prepare())} more train-clean-100 recordings")
