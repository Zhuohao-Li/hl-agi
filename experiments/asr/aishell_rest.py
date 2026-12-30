"""Complete the pinned AISHELL-1 train split, reusing both existing tail samples.

Beijing Shell Shell Technology, Apache 2.0. See https://www.openslr.org/33/.
First prepare experiments.asr.aishell_train and experiments.asr.aishell_more.
uv run --no-project --python 3.12 --with pyarrow==21.0.0 python -m experiments.asr.aishell_rest
Use --shards N and records(shards=N) to reproduce the first N shards.
Only the training rows missing from both earlier caches are returned.
"""

import argparse
import io
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from mmap import mmap
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from . import aishell_more as more
from . import aishell_train as source
from .sentences import _pcm_digest

CACHE = source.ROOT / ".cache/asr/aishell_rest"
CHUNK = 1 << 20
SHARDS = len(source.SIZES)
# One SHA-256 per shard, in original order. Each prefix is independent of later downloads.
HASHES = (
    "dfc275be1b6eb33feb9cf5e757c1ddd435a06e5b3fe68e7634c341117d29163c",
    "ba3bd6e5048143d4df3909bfa0a786a068206399d7ae1e08dc82fe5e146a090c",
    "71621aac399098629f5e6e3272bd74d875f752e969df71512dcf607bee373651",
    "ab6c4b26bacb2795b4287df703b4d8fe24610abbfabd3ebf16b98ce9ad3b15d8",
    "fe87f3aef84a7ba2ada20e94cc3ebaa4ea6f69af8de4933ece89621317b6b937",
    "7aa2af201a87f57703c31c0054694552f0a52ad30470d0bc9dbb45db6ccf53fc",
    "6a356d9bd4d2bdc6e85d0d0ab6fdce366f382b360e6d484f71051a45941a7af3",
    "58ea96ee01a2a6eb8cfc9be48d1a1d9ff38971f09178e615674e480e38188f1c",
    "96f296cbbdb22397dc45d1a8d0ead3d4865f81fb704d1df8c3b11e994ffd0f2e",
    "4f29aa54f8a6dedae63eca6bf9f1c108f6eb33b91466207568f3d86230454518",
    "eabaf1fa64039a742b4f6e4d5b047947ef6ae3ffc41ac3def194f2bab311cce8",
    "4fd759fae9263b99a7c00c4a2cae00cab95899758deaea70106d24fae1140318",
    "3db439fa116a17a917015580428b925b607ce1d84bd78128931c5a3296a264db",
    "654926e105e86e6e199ac1c47a5b61354134b22e0f196db9fb51060a7b3ee571",
    "4c2c3dbca7fdef06bd247f0ac5fa194b424bb0ebcd3fe725ae3ee5e1d7e086a1",
    "d5b1a78d37556d01926ac1d54f62efa18357457440248908684af46ccd24131c",
    "6c52536858f4a6561262bc53cb52744178379e5802ee2feedbff244c14ae1b08",
    "8de09c4cc4cf0a1a159467e08fe5634cc9689d7f6429aaec715628bad21d4279",
    "9bea689d21f252178926269452e37814e200ae462efdbd5714e0140a3cf7bc56",
    "ebaa52c325b5524cfb5806941b0428680ac9f1b80f5d6b78d1dfd05b276a32a3",
    "2d1517237fd9560e71cab90ebc947b6444621dbffbee0803d74150bb969a0314",
    "a7873234e107a2ab6cf469ebc91d0a83d3726b6216e82fdbc3438c2a32c8566b",
    "f18088b4b8dc2c2756bdb8a4b635a5959d8a2fd56bd5fe7c9d64e7d4ff3fc25f",
    "b3ba609891da9e836b03594f5672897398ece92bca0cd6bcd736e50f8cda8464",
    "c81226c7b50e9e71a02dba53c502e80ede50d49c125ecb7d940ee7b1ac9a232f",
    "538ee2b512338379d96b52575da4eee34f9346930c83ace9219341a40b62aafd",
    "56914ecefabf46da226ff2197534dd004356721610d0464e85f5ef1a717966fe",
    "78820f586103f132aeae36a34fc81222b2531b2c9774342a5a9705e0524fca0a",
    "f2842fc500ec42eeae71142fc2ba5e30f5a1b48d571a0f9e0fa0719f60e6cc8b",
    "971e8e58ac3e71bdc6b1a810dff0718a0139d2ae846a7cffb7912efa7e3716c4",
    "db411dedb8ffac1a2ec87a553aaaa127d5022eaac1be909054ced50c508c21d3",
    "4731a3da640f2f13dd7f3e5924ab48a27f94919473a594810be8b3487ee7a6b6",
    "bcd83d0bd7bf230ff8eb9c3a5fcbb452b467ab165c0c7b69c990d55e29ae4ada",
    "87e8af5be642e59b8106be18cb5c25583124af200d817f8bd452f12def654c00",
    "b13a6029beb95d2e819846e3d747ecd669d135f1f6187dc74a5c820984e6411f",
)


def _previous():
    """Index the pinned tail selections by their original Parquet coordinates."""
    known = {}
    for subset in (source, more):
        subset.records()
        for line in (subset.CACHE / "manifest.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            known[row["shard"], row["row"]] = row
    return known


def _range(url, start, end):
    """Allow a brief DNS or connection outage when resuming a laptop."""
    for delay in (5, 15, 30, 60):
        try:
            return source._range(url, start, end)
        except subprocess.CalledProcessError as exc:
            if exc.returncode not in (6, 7, 18, 28, 35, 56, 92):
                raise
        except ValueError:
            # A timed-out curl attempt can prepend partial bytes to its retry on stdout.
            # Repeat the entire request, preserving the strict length check.
            pass
        time.sleep(delay)
    return source._range(url, start, end)


def _download(pool, url, start, target):
    """Fill one disk-backed byte range. Bound in-flight data by the worker count."""

    def write(i):
        end = min(i + CHUNK, len(target))
        target[i:end] = _range(url, start + i, start + end)

    for _ in pool.map(write, range(0, len(target), CHUNK)):
        pass


def _extract(work, shard, group, offset, labels, data, first, anchor):
    """Stop on the first cached WAV, checking its absolute row, label and bytes."""
    for i, clip in enumerate(source._clips(data)):
        label = labels[i]
        if i == first:
            if (
                sha256(clip).hexdigest() != anchor["sha256"]
                or label["text"] != anchor["text"]
                or label["audio"]["path"] != anchor["id"] + ".wav"
            ):
                raise ValueError("Cached training anchor does not match")
            return
        if label["audio"]["path"].startswith(f"BAC009{more.HELD}W"):
            continue
        row = source._save(work, shard, offset + i, label, clip)
        name = row["id"] + ".wav"
        row["path"] = str((_folder(shard) / str(group) / name).relative_to(source.ROOT))
        row["pcm_sha256"] = _pcm_digest(work / name)
        yield row
    raise ValueError("Missing first cached WAV at the end of the prefix")


def _folder(shard):
    return CACHE / f"shard-{shard:02d}"


def _fetch(shard, known, pool):
    import pyarrow.parquet as pq

    url = source.BASE + f"train-{shard:05}-of-00035.parquet"
    size = source.SIZES[shard]
    tail = _range(url, size - 131072, size)
    metadata = pq.read_metadata(io.BytesIO(tail))
    if metadata.num_row_groups != 5:
        raise ValueError(f"Unexpected row groups in shard {shard}")
    folder = _folder(shard)
    folder.mkdir(parents=True, exist_ok=True)
    offset = 0
    with TemporaryFile(dir=folder) as stream:
        stream.write(b"PAR1")
        stream.seek(size - len(tail))
        stream.write(tail)
        for g in range(metadata.num_row_groups):
            group = metadata.row_group(g)
            dest = folder / str(g)
            if (dest / "manifest.jsonl").exists():
                offset += group.num_rows
                continue
            audio, text = group.column(0), group.column(3)
            if audio.path_in_schema != "audio.bytes" or audio.compression != "UNCOMPRESSED":
                raise ValueError("Unexpected audio encoding")
            start = audio.data_page_offset
            boundary = start + audio.total_compressed_size
            end = (
                text.dictionary_page_offset or text.data_page_offset
            ) + text.total_compressed_size
            stream.seek(boundary)
            stream.write(_range(url, boundary, end))
            stream.flush()
            stream.seek(0)
            labels = (
                pq.ParquetFile(stream)
                .read_row_group(g, columns=["audio.path", "duration", "text"], use_threads=False)
                .to_pylist()
            )
            previous = [
                known[shard, offset + i] for i in range(len(labels)) if (shard, offset + i) in known
            ]
            first = previous[0]["row"] - offset
            # Each subsequent known WAV occupies at least its payload and 4-byte length.
            stop = boundary - sum(
                (source.ROOT / r["path"]).stat().st_size + 4 for r in previous[1:]
            )
            with TemporaryDirectory(dir=folder) as tmp:
                work = Path(tmp)
                with TemporaryFile(dir=work) as raw:
                    raw.truncate(stop - start)
                    with mmap(raw.fileno(), stop - start) as data:
                        _download(pool, url, start, data)
                        rows = list(
                            _extract(work, shard, g, offset, labels, data, first, previous[0])
                        )
                (work / "manifest.jsonl").write_bytes(more._manifest(rows))
                work.rename(dest)
                print(f"Shard {shard:02d} group {g}, {len(rows)} clips", flush=True)
            offset += len(labels)


def _rows(shard):
    for group in range(5):
        path = _folder(shard) / str(group) / "manifest.jsonl"
        for line in path.read_bytes().splitlines():
            yield json.loads(line)


def _verify(shard):
    manifest = _folder(shard) / "manifest.jsonl"
    data = manifest.read_bytes()
    if sha256(data).hexdigest() != HASHES[shard]:
        raise ValueError(f"Unexpected AISHELL-1 manifest in shard {shard}")
    for line in data.splitlines():
        r = json.loads(line)
        if (
            r["revision"] != source.REVISION
            or r["shard"] != shard
            or r["split"] != "train"
            or r["speaker"] == more.HELD
        ):
            raise ValueError("Expected a non-development speaker in the pinned train split")
        path = source.ROOT / r["path"]
        if sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Changed training audio: {path}")
        yield path, r["text"], r["speaker"], r["id"]


def records(shards: int | None = None) -> list[source.Record]:
    """Read only additional training rows from the first `shards` pinned shards, offline."""
    if shards is None:
        shards = len(HASHES)
    if not 1 <= shards <= len(HASHES):
        raise ValueError(f"Requested shards must be between 1 and {len(HASHES)}")
    try:
        return [record for shard in range(shards) for record in _verify(shard)]
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Prepare experiments.asr.aishell_rest --shards {shards} first"
        ) from exc


def prepare(shards=None, jobs=6):
    if shards is None:
        shards = len(HASHES)
    if not 1 <= shards <= SHARDS:
        raise ValueError(f"Requested shards must be between 1 and {SHARDS}")
    known = _previous()
    ids = {r["id"] for r in known.values()}
    audio = {_pcm_digest(source.ROOT / r["path"]) for r in known.values()}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for shard in range(shards):
            folder = _folder(shard)
            manifest = folder / "manifest.jsonl"
            if not manifest.exists():
                _fetch(shard, known, pool)
            rows = []
            for r in _rows(shard):
                if r["speaker"] == more.HELD or r["id"] in ids or r["pcm_sha256"] in audio:
                    continue
                ids.add(r["id"])
                audio.add(r["pcm_sha256"])
                rows.append(r)
            data = more._manifest(rows)
            digest = sha256(data).hexdigest()
            if shard < len(HASHES) and digest != HASHES[shard]:
                raise ValueError(f"Unexpected training manifest in shard {shard}")
            tmp = folder / ".manifest.tmp"
            tmp.write_bytes(data)
            tmp.replace(manifest)
            hours = sum(r["seconds"] for r in rows) / 3600
            print(f"Shard {shard:02d}: {len(rows)} utterances, {hours:.3f} h, {digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=len(HASHES))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    prepare(args.shards, args.jobs)
