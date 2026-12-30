"""Extract AISHELL-1 training text, excluding the entire development speaker.

Beijing Shell Shell Technology, Apache 2.0, https://www.openslr.org/33/
Uses the same pinned Hugging Face revision as aishell_train. Only preparation
needs PyArrow and curl. No waveform columns are downloaded.
"""

import io
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile

CACHE = Path(__file__).resolve().parents[2] / ".cache/asr/mandarin_text"
HELD = "S0723"
SHA256 = "f89e26bba9ad516e06c9f910d8bde0d48e3a48b32d7aef671e7a114ca84d0a2d"


def _keep(name: str, text: str) -> bool:
    match = re.fullmatch(r"BAC009(S\d{4})W\d{4}\.wav", name)
    if not match or not text.strip() or any(c in text for c in "\t\r\n"):
        raise ValueError("Malformed training ID or transcript")
    return match[1] != HELD


def _fetch(shard):
    import pyarrow.parquet as pq

    from .aishell_train import BASE, SIZES, _range

    size = SIZES[shard]
    url = BASE + f"train-{shard:05}-of-00035.parquet"
    tail = _range(url, size - 2048, size)
    length = int.from_bytes(tail[-8:-4], "little") + 8
    if not 2048 <= length <= 65536 or tail[-4:] != b"PAR1":
        raise ValueError("Unexpected Parquet footer")
    footer = _range(url, size - length, size)
    metadata = pq.read_metadata(io.BytesIO(footer))
    with TemporaryFile(dir=CACHE) as file:
        file.write(b"PAR1")
        file.seek(size - length)
        file.write(footer)
        for g in range(metadata.num_row_groups):
            group = metadata.row_group(g)
            # audio.path, duration and text follow the separate audio.bytes chunk.
            names, text = group.column(1), group.column(3)
            if names.path_in_schema != "audio.path" or text.path_in_schema != "text":
                raise ValueError("Unexpected AISHELL-1 schema")
            start = names.dictionary_page_offset or names.data_page_offset
            end = (
                text.dictionary_page_offset or text.data_page_offset
            ) + text.total_compressed_size
            if not 0 < end - start < 100_000:
                raise ValueError("Unexpected training metadata size")
            file.seek(start)
            file.write(_range(url, start, end))
        file.seek(0)
        table = pq.ParquetFile(file).read(columns=["audio.path", "text"], use_threads=False)
    result = []
    for row in table.to_pylist():
        name, text = row["audio"]["path"], row["text"]
        if _keep(name, text):
            result.append(f"{name}\t{text}\n")
    return "".join(result).encode()


def _decode(data: bytes) -> list[str]:
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected AISHELL-1 text or sample IDs")
    return [line.split("\t", 1)[1] for line in data.decode().splitlines()]


def sentences() -> list[str]:
    """Read the original training transcripts in source order, preserving repetitions."""
    try:
        return _decode((CACHE / "train.tsv").read_bytes())
    except FileNotFoundError as exc:
        raise FileNotFoundError("Run python -m experiments.asr.mandarin_text first") from exc


def prepare():
    from .aishell_train import SIZES

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "train.tsv"
    if path.exists() and sha256(path.read_bytes()).hexdigest() == SHA256:
        return
    with ThreadPoolExecutor(max_workers=8) as pool:
        data = b"".join(pool.map(_fetch, range(len(SIZES))))
    _decode(data)
    path.write_bytes(data)


if __name__ == "__main__":
    prepare()
    print(f"{len(sentences())} AISHELL-1 train transcripts, excluding {HELD}")
