"""Larger AISHELL-1 training subset from the same pinned 35 training shards.

Beijing Shell Shell Technology, Apache 2.0. See https://www.openslr.org/33/.
Read the cached WAV files offline with records(). Preparation also requires
curl, PyArrow and the original experiments.asr.aishell_train training cache.
uv run --no-project --python 3.12 --with pyarrow==21.0.0 python -m experiments.asr.aishell_more
"""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from . import aishell_train as source
from .sentences import _pcm_digest

CACHE = source.ROOT / ".cache/asr/aishell_more"
HELD = "S0723"
EXTRA = 6_000_000
MANIFEST_SHA256 = "711aa858140f476a9feada5716a89bf2ffd87f228de65e8475b9b38d2c1dcc8e"


def _manifest(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def _match(directory, shard, offset, clips, labels, original):
    """Pair complete WAVs with trailing labels and validate the old anchor rows."""
    if len(clips) > len(labels):
        raise ValueError("Too many WAVs for this row group")
    first = len(labels) - len(clips)
    overlap = 0
    for i, clip in enumerate(clips, start=first):
        label = labels[i]
        old = original.get((shard, offset + i))
        if old is not None:
            if (
                old["sha256"] != sha256(clip).hexdigest()
                or old["text"] != label["text"]
                or old["id"] + ".wav" != label["audio"]["path"]
            ):
                raise ValueError("Original tail does not match the expanded row")
            overlap += 1
            continue
        if f"BAC009{HELD}W" in label["audio"]["path"]:
            continue
        row = source._save(directory, shard, offset + i, label, clip)
        path = CACHE / (row["id"] + ".wav")
        row["path"] = str(path.relative_to(source.ROOT))
        row["pcm_sha256"] = _pcm_digest(directory / path.name)
        yield row
    expected = sum((shard, offset + i) in original for i in range(len(labels)))
    if not expected or overlap != expected:
        raise ValueError("Failed to verify the overlap with the pinned training subset")


def _blocks(url, start, end):
    """Retry individual bounded ranges on slow mirrors, never an entire row group."""
    step = 1 << 20
    return b"".join(source._range(url, i, min(end, i + step)) for i in range(start, end, step))


def _clips(url, start, boundary, previous):
    """Read through the first known WAV. Later original WAVs are already verified locally."""
    if not previous:
        raise ValueError("Missing original WAVs at the end of this group")
    known = [(source.CACHE / (row["id"] + ".wav")).read_bytes() for row in previous]
    # Every following WAV has at least its four-byte Parquet length and its payload.
    # Page headers can only push the first known WAV earlier than this upper bound.
    stop = boundary - sum(4 + len(clip) for clip in known[1:])
    data = _blocks(url, start, stop)
    marker = len(known[0]).to_bytes(4, "little") + known[0]
    position = data.rfind(marker)
    if position < 0:
        raise ValueError("Did not find the expected first original WAV in the new range")
    return [*source._clips(data[:position]), *known]


def _fetch(directory, shard, original):
    """Expand each 2.95 MB tail, verifying its overlap against the original selection."""
    import pyarrow.parquet as pq

    url = source.BASE + f"train-{shard:05}-of-00035.parquet"
    size = source.SIZES[shard]
    tail = source._range(url, size - 131072, size)
    metadata = pq.read_metadata(io.BytesIO(tail))
    if metadata.num_row_groups != 5:
        raise ValueError(f"Unexpected row groups in shard {shard}")
    offset = 0
    rows = []
    with TemporaryFile(dir=directory) as stream:
        stream.write(b"PAR1")
        stream.seek(size - len(tail))
        stream.write(tail)
        for g in range(metadata.num_row_groups):
            group = metadata.row_group(g)
            audio, text = group.column(0), group.column(3)
            if audio.path_in_schema != "audio.bytes" or audio.compression != "UNCOMPRESSED":
                raise ValueError("Unexpected audio encoding")
            boundary = audio.data_page_offset + audio.total_compressed_size
            end = (
                text.dictionary_page_offset or text.data_page_offset
            ) + text.total_compressed_size
            start = end - 2_950_000 - EXTRA
            if not audio.data_page_offset < start < boundary < end:
                raise ValueError("Unexpected audio or metadata offset")
            stream.seek(boundary)
            stream.write(source._range(url, boundary, end))
            stream.flush()
            stream.seek(0)
            labels = (
                pq.ParquetFile(stream)
                .read_row_group(g, columns=["audio.path", "duration", "text"], use_threads=False)
                .to_pylist()
            )
            previous = [
                original[shard, offset + i]
                for i in range(len(labels))
                if (shard, offset + i) in original
            ]
            clips = _clips(url, start, boundary, previous)
            rows.extend(_match(directory, shard, offset, clips, labels, original))
            offset += len(labels)
    return rows


def _collect(shards=None, jobs=6):
    if shards is None:
        shards = range(len(source.SIZES))
    old = source.records()
    if old[-1][2] != HELD:
        raise ValueError("Development speaker changed")
    original = {
        (row["shard"], row["row"]): row
        for row in map(json.loads, (source.CACHE / "manifest.jsonl").read_bytes().splitlines())
    }
    pending = CACHE / ".pending"
    pending.mkdir(parents=True, exist_ok=True)

    def fetch(shard):
        folder = pending / f"shard-{shard:02d}"
        if not (folder / "manifest.jsonl").exists():
            with TemporaryDirectory(dir=pending) as tmp:
                work = Path(tmp)
                rows = _fetch(work, shard, original)
                (work / "manifest.jsonl").write_bytes(_manifest(rows))
                work.rename(folder)
                print(f"Shard {shard:02d} complete, {len(rows)} new clips", flush=True)
        return [json.loads(line) for line in (folder / "manifest.jsonl").read_bytes().splitlines()]

    with ThreadPoolExecutor(max_workers=jobs) as workers:
        # Preserve completed shards even if an earlier request exhausts its retries.
        requests = [workers.submit(fetch, shard) for shard in shards]
        batches = [request.result() for request in requests]
    return old, batches


def _select(old, batches):
    """Choose in shard/row order so duplicate removal is independent of download speed."""
    ids = {key for _, _, _, key in old}
    audio = {_pcm_digest(path) for path, *_ in old}
    for batch in batches:
        for row in batch:
            if row["speaker"] == HELD or row["id"] in ids or row["pcm_sha256"] in audio:
                continue
            ids.add(row["id"])
            audio.add(row["pcm_sha256"])
            yield row


def _verify(directory: Path) -> list[source.Record]:
    data = (directory / "manifest.jsonl").read_bytes()
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected AISHELL-1 extension manifest")
    result = []
    for line in data.splitlines():
        row = json.loads(line)
        if row["revision"] != source.REVISION or row["split"] != "train" or row["speaker"] == HELD:
            raise ValueError("Expected a non-development speaker in the pinned train split")
        path = directory / f"{row['id']}.wav"
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed supplemental training audio: {path}")
        result.append((path, row["text"], row["speaker"], row["id"]))
    return result


def records() -> list[source.Record]:
    """Load verified (WAV path, transcript, speaker, ID) rows. Excludes the original cache."""
    try:
        return _verify(CACHE)
    except FileNotFoundError as exc:
        raise FileNotFoundError("Prepare experiments.asr.aishell_more first") from exc


def prepare() -> None:
    try:
        records()
        return
    except (FileNotFoundError, ValueError):
        pass

    old, batches = _collect()
    rows = list(_select(old, batches))
    manifest = _manifest(rows)
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Expanded rows differ from the pinned training subset")
    pending = CACHE / ".pending"
    # Verify before publishing, keeping complete shards reusable across interrupted runs.
    with TemporaryDirectory(dir=CACHE) as tmp:
        work = Path(tmp)
        for row in rows:
            name = f"{row['id']}.wav"
            (work / name).hardlink_to(pending / f"shard-{row['shard']:02d}" / name)
        index = work / "manifest.jsonl"
        index.write_bytes(manifest)
        for path, *_ in _verify(work):
            path.replace(CACHE / path.name)
        index.replace(CACHE / index.name)
        pending.rename(work / "completed")


if __name__ == "__main__":
    prepare()
    data = records()
    print(f"{len(data)} additional training utterances, {len({r[2] for r in data})} speakers")
