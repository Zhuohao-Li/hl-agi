"""A fixed Mandarin training subset, sampled from all 35 AISHELL-1 train shards.

Beijing Shell Shell Technology, Apache 2.0, https://www.openslr.org/33/
Mirror: https://huggingface.co/datasets/knoveleng/aishell1-mandarin
Only preparation needs curl and PyArrow. For example, from the project root:
uv run --no-project --python 3.12 --with pyarrow==27.0.0 python -m experiments.asr.aishell_train
"""

import io
import json
import re
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/asr/aishell_train"
REVISION = "c6dde006238091dc7c81cf5888208140bba33cba"
BASE = f"https://huggingface.co/datasets/knoveleng/aishell1-mandarin/resolve/{REVISION}/data/"
MANIFEST_SHA256 = "4f983af0fd29aa180fc080810255119ffc9e2101687ccfff39b70e72eb1a12b8"
# Byte lengths from the pinned HF tree. Fetch just the footer and the last
# 2.95 MB of each row group: the tail of the audio column plus labels and IDs.
SIZES = (
    493978936,
    541482135,
    485235217,
    472554231,
    483887033,
    469086755,
    494780889,
    489906694,
    472704689,
    481347827,
    498342930,
    511336835,
    478662331,
    483385500,
    484181111,
    491636427,
    494480749,
    508514296,
    513655486,
    493880744,
    481302030,
    492043443,
    481830490,
    519336304,
    497526193,
    504134381,
    512742192,
    502297394,
    526630323,
    494522015,
    520148576,
    507206048,
    509443144,
    500586496,
    499830952,
)
type Record = tuple[Path, str, str, str]


def _verify(directory: Path) -> list[Record]:
    manifest = (directory / "manifest.jsonl").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected AISHELL-1 training manifest")
    rows = []
    for line in manifest.splitlines():
        row = json.loads(line)
        if row["split"] != "train" or row["revision"] != REVISION:
            raise ValueError("Expected the pinned train split")
        path = directory / f"{row['id']}.wav"
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed training audio: {path}")
        rows.append((path, row["text"], row["speaker"], row["id"]))
    return rows


def records() -> list[Record]:
    """Return verified (WAV path, transcript, speaker ID, utterance ID) rows offline."""
    try:
        return _verify(CACHE)
    except FileNotFoundError as exc:
        raise FileNotFoundError("Prepare experiments.asr.aishell_train first") from exc


def _range(url: str, start: int, end: int) -> bytes:
    # The bounds are half-open. Refuse full-shard responses.
    args = [
        "curl",
        "-fsSL",
        "--retry",
        "2",
        "--max-time",
        "60",
        "--range",
        f"{start}-{end - 1}",
        "--max-filesize",
        str(end - start),
        url,
    ]
    data = subprocess.check_output(args)
    if len(data) != end - start:
        raise ValueError(f"Wrong range length for {url}")
    return data


def _clips(data: bytes):
    """Find complete WAVs in a tail of the uncompressed BYTE_ARRAY column."""
    for match in re.finditer(b"RIFF....WAVEfmt ", data, re.DOTALL):
        i = match.start()
        length = int.from_bytes(data[i + 4 : i + 8], "little") + 8
        # Both the Parquet length prefix and RIFF header must agree.
        if i >= 4 and int.from_bytes(data[i - 4 : i], "little") == length:
            if i + length > len(data):
                raise ValueError("Truncated training WAV")
            yield data[i : i + length]


def _save(directory: Path, shard: int, index: int, label: dict, data: bytes) -> dict:
    name = label["audio"]["path"]
    speaker = re.fullmatch(r"BAC009(S\d{4})W\d{4}\.wav", name)
    if not speaker or not label["text"].strip():
        raise ValueError(f"Invalid AISHELL-1 training row {index}")
    with wave.open(io.BytesIO(data)) as wav:
        seconds = wav.getnframes() / 16_000
        if wav.getparams()[:3] != (1, 2, 16_000) or abs(seconds - label["duration"]) > 0.00011:
            raise ValueError(f"Audio/label alignment failed for {name}")
    (directory / name).write_bytes(data)
    return {
        "id": Path(name).stem,
        "path": str((CACHE / name).relative_to(ROOT)),
        "speaker": speaker[1],
        "text": label["text"],
        "seconds": seconds,
        "sha256": sha256(data).hexdigest(),
        "shard": shard,
        "row": index,
        "split": "train",
        "revision": REVISION,
    }


def _fetch(directory: Path, shard: int) -> list[dict]:
    import pyarrow.parquet as pq

    url = BASE + f"train-{shard:05}-of-00035.parquet"
    size = SIZES[shard]
    tail = _range(url, size - 131072, size)
    metadata = pq.read_metadata(io.BytesIO(tail))
    if metadata.num_row_groups != 5:
        raise ValueError(f"Unexpected row groups in shard {shard}")
    offset = 0
    rows = []
    # Sparse file containing the original column offsets. Arrow reads only
    # the three small metadata columns, never the omitted audio bytes.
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
            start = end - 2_950_000
            data = _range(url, start, end)
            stream.seek(boundary)
            stream.write(data[boundary - start :])
            stream.flush()
            stream.seek(0)
            labels = (
                pq.ParquetFile(stream)
                .read_row_group(g, columns=["audio.path", "duration", "text"], use_threads=False)
                .to_pylist()
            )
            # Pair from the end: the range can start in the middle of a clip.
            clips = list(_clips(data[: boundary - start]))[-20:]
            for j, clip in enumerate(clips, start=len(labels) - len(clips)):
                rows.append(_save(directory, shard, offset + j, labels[j], clip))
            offset += len(labels)
    return rows


def prepare() -> None:
    try:
        records()
        return
    except (FileNotFoundError, ValueError):
        pass
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as temp:
        work = Path(temp)
        with ThreadPoolExecutor(max_workers=6) as pool:
            batches = pool.map(lambda shard: _fetch(work, shard), range(len(SIZES)))
            lines = (
                json.dumps(row, ensure_ascii=False) + "\n" for batch in batches for row in batch
            )
            manifest = work / "manifest.jsonl"
            manifest.write_bytes("".join(lines).encode())
        for path, *_ in _verify(work):
            path.replace(CACHE / path.name)
        manifest.replace(CACHE / manifest.name)


if __name__ == "__main__":
    prepare()
    rows = records()
    print(f"{len(rows)} AISHELL-1 train clips, {len({r[2] for r in rows})} speakers in {CACHE}")
