"""Anonymous AISHELL-1 speaker groups for sequential holdout replay only.

Source: Beijing Shell Shell Technology, Apache 2.0, https://www.openslr.org/33/
The path column in https://huggingface.co/datasets/knoveleng/aishell1-mandarin
encodes the speaker as BAC009SxxxxWyyyy.wav. Use the revision in sentences.SOURCES.
Run this module with PyArrow and curl to verify the mapping. Never use it to fit
or tune a recognizer.
"""

import io
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from tempfile import TemporaryFile

from . import holdout, sentences
from .aishell_train import _range

_SIZES = (384478682, 374496840, 397384148)
_ROWS_SHA256 = "3742a17fc78170e2a4288b4fb7879711fb1b19e5c2880d1b4e1157348a0eaf56"
# Run-length encoding in fixed holdout order, audited against audio.path below.
_GROUPS = (
    (764, 5),
    (765, 5),
    (766, 5),
    (767, 5),
    (768, 5),
    (769, 5),
    (770, 5),
    (901, 5),
    (902, 5),
    (903, 6),
    (904, 5),
    (905, 5),
    (906, 5),
    (907, 4),
    (908, 5),
    (912, 5),
    (913, 5),
    (914, 5),
    (915, 5),
    (916, 5),
)


def _shard(item):
    import pyarrow.parquet as pq

    shard, size = item
    dataset, _, revision, _ = sentences.SOURCES["zh"]
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/data/test-{shard:05}-of-00003.parquet"
    tail = _range(url, size - 2048, size)
    length = int.from_bytes(tail[-8:-4], "little") + 8
    if not 2048 <= length <= 65_536 or tail[-4:] != b"PAR1":
        raise ValueError("Unexpected Parquet footer")
    footer = _range(url, size - length, size)
    metadata = pq.read_metadata(io.BytesIO(footer))
    with TemporaryFile() as file:
        file.write(b"PAR1")
        file.seek(size - length)
        file.write(footer)
        for i in range(metadata.num_row_groups):
            group = metadata.row_group(i)
            names, text = group.column(1), group.column(3)
            if names.path_in_schema != "audio.path" or text.path_in_schema != "text":
                raise ValueError("Unexpected AISHELL-1 schema")
            start = names.dictionary_page_offset or names.data_page_offset
            end = (
                text.dictionary_page_offset or text.data_page_offset
            ) + text.total_compressed_size
            if not 0 < end - start < 100_000:
                raise ValueError("Unexpected metadata size")
            file.seek(start)
            file.write(_range(url, start, end))
        file.seek(0)
        return pq.ParquetFile(file).read(columns=["audio.path", "text"], use_threads=False)


def _indices():
    ids = [i for lang, i in holdout._manifest() if lang == "zh"]
    if sha256(",".join(map(str, ids)).encode()).hexdigest() != _ROWS_SHA256:
        raise ValueError("Holdout rows changed. Re-audit the speaker map.")
    return ids


SPEAKERS = dict(
    zip(
        _indices(),
        (f"S{number:04d}" for number, count in _GROUPS for _ in range(count)),
        strict=True,
    )
)


def mapping() -> dict[str, str]:
    """Return a fresh offline mapping from zh-xxxx holdout keys to speaker IDs."""
    return {f"zh-{index:04d}": group for index, group in SPEAKERS.items()}


def speaker(key: str | int) -> str:
    """Find the public speaker code of a fixed test row such as 17 or 'zh-0017'."""
    if isinstance(key, str):
        if not re.fullmatch(r"zh-[0-9]{4}", key):
            raise KeyError(key)
        key = int(key[3:])
    return SPEAKERS[key]


def _audit():
    import pyarrow as pa

    local = {key: text for _, text, lang, key in holdout.records() if lang == "zh"}
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = pa.concat_tables(list(pool.map(_shard, enumerate(_SIZES))))
    if len(data) != sentences.SOURCES["zh"][-1]:
        raise ValueError("Unexpected AISHELL-1 test split")
    ids = _indices()
    groups = {}
    for idx, row in zip(ids, data.take(ids).to_pylist(), strict=True):
        match = re.fullmatch(r"BAC009(S\d{4})W\d{4}\.wav", row["audio"]["path"])
        if not match or row["text"] != local[f"zh-{idx:04d}"]:
            raise ValueError(f"Holdout metadata mismatch for row {idx}")
        groups[idx] = match[1]
    return groups


if __name__ == "__main__":
    if _audit() != SPEAKERS:
        raise ValueError("Unexpected speaker grouping")
    print(f"Verified {len(SPEAKERS)} utterances from {len(set(SPEAKERS.values()))} speakers")
