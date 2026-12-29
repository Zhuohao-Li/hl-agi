"""Load training-only LibriSpeech transcripts without downloading audio.

LibriSpeech © 2014 Vassil Panayotov, CC BY 4.0 (https://www.openslr.org/12/).
Original uppercase transcripts from the OpenSLR mirror on Hugging Face.
Prepare with uv run --with pyarrow==19.0.1 python -m experiments.asr.english_text.
"""

import csv
import hashlib
import io
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
BASE = f"https://huggingface.co/datasets/openslr/librispeech_asr/resolve/{REVISION}/clean/train.100"
SIZES = (
    469629285,
    481204796,
    462830007,
    464400585,
    486747029,
    453059318,
    460852251,
    451701540,
    464545879,
    445148714,
    454357890,
    432464858,
    456996471,
    449987968,
)
CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "english_text"
SHA256 = "cd0c6fbe1021413d088e3177d0359f476f997886c2edf71061eee511178cde66"
DEV_SPEAKER = "460"
SOURCE_ROWS = 28_539


def _fetch(url: str, size: int, start: int, end: int) -> bytes:
    """Request an exact half-open byte interval and reject full-file responses."""
    if not (0 <= start < end <= size and end - start <= 100_000):
        raise ValueError("Invalid Parquet byte range")
    request = Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=25) as r:
                expected = f"bytes {start}-{end - 1}/{size}"
                if r.status != 206 or r.headers.get("Content-Range") != expected:
                    raise ValueError("Unexpected Parquet byte range response")
                data = r.read(end - start + 1)
                if len(data) != end - start:
                    raise ValueError("Incomplete Parquet range")
                return data
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _shard(index: int) -> list[dict]:
    import pyarrow.parquet as pq

    size = SIZES[index]
    url = f"{BASE}/{index:04d}.parquet"
    trailer = _fetch(url, size, size - 8, size)
    if trailer[4:] != b"PAR1":
        raise ValueError("Missing Parquet trailer")
    offset = size - 8 - int.from_bytes(trailer[:4], "little")
    metadata = _fetch(url, size, offset, size - 8)
    schema = pq.read_metadata(io.BytesIO(b"PAR1" + metadata + trailer))
    # Keep the original offsets for PyArrow while leaving every audio chunk empty.
    with tempfile.TemporaryFile(dir=CACHE) as sparse:
        sparse.write(b"PAR1")
        sparse.seek(offset)
        sparse.write(metadata + trailer)
        for i in range(schema.num_row_groups):
            group = schema.row_group(i)
            cols = [group.column(j) for j in range(group.num_columns)]
            if [col.path_in_schema for col in cols[3:]] != [
                "text",
                "speaker_id",
                "chapter_id",
                "id",
            ]:
                raise ValueError("Unexpected train.100 column order")
            first, last = cols[3], cols[-1]
            start = first.dictionary_page_offset or first.data_page_offset
            end = (
                last.dictionary_page_offset or last.data_page_offset
            ) + last.total_compressed_size
            sparse.seek(start)
            sparse.write(_fetch(url, size, start, end))
        sparse.seek(0)
        table = pq.ParquetFile(sparse).read(columns=["id", "speaker_id", "text"], use_threads=False)
        return table.to_pylist()


def _filtered(rows):
    seen = set()
    for row in rows:
        uid, text, speaker = row["id"], row["text"], str(row["speaker_id"])
        if (
            not re.fullmatch(r"\d+-\d+-\d+", uid)
            or uid.split("-")[0] != speaker
            or not text.strip()
            or any(char in text for char in "\r\n\t")
            or uid in seen
        ):
            raise ValueError(f"Invalid training record {uid}")
        seen.add(uid)
        if speaker != DEV_SPEAKER:
            yield uid, text


def _decode(data: bytes) -> list[str]:
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected LibriSpeech training texts or utterance IDs")
    return [text for uid, text in csv.reader(io.StringIO(data.decode()), delimiter="\t")]


def sentences() -> list[str]:
    """Read train-clean-100 transcripts in source order with speaker 460 held out."""
    try:
        return _decode((CACHE / "train.100.tsv").read_bytes())
    except FileNotFoundError as exc:
        raise FileNotFoundError("Run python -m experiments.asr.english_text first") from exc


def prepare() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "train.100.tsv"
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        return
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for shard in pool.map(_shard, range(len(SIZES))) for row in shard]
    if len(rows) != SOURCE_ROWS:
        raise ValueError("Incomplete train.100")
    stream = io.StringIO()
    csv.writer(stream, delimiter="\t", lineterminator="\n").writerows(_filtered(rows))
    data = stream.getvalue().encode()
    _decode(data)
    path.write_bytes(data)


if __name__ == "__main__":
    prepare()
    print(f"{len(sentences())} train-clean-100 transcripts, excluding {DEV_SPEAKER}")
