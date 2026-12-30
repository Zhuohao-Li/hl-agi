"""Verify and convert only the train-clean-360 shards of LibriSpeech, CC BY 4.0.

LibriSpeech © 2014 Vassil Panayotov, https://www.openslr.org/12/.
The SHA-256 list contains the LFS object IDs at english_text.REVISION in
openslr/librispeech_asr/clean/train.360. Audio decoding needs soundfile and pyarrow.
"""

import argparse
import hashlib
import io
import re
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from . import english_text
from .sentences import _pcm_digest
from .speech import tokens

SOURCE = (
    "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/"
    f"{english_text.REVISION}/clean/train.360"
)
SHARDS = 48
INDEX = Path(__file__).with_name("libri-360.sha256")
INDEX_SHA256 = "2b4d13478c43dd71cac5eef80829158f8db0e868ff998b659b7e9170f760cb1d"


def checksums():
    data = INDEX.read_bytes()
    if hashlib.sha256(data).hexdigest() != INDEX_SHA256:
        raise ValueError("Unexpected train-clean-360 shard index")
    sums = {name: digest for digest, name in (row.split() for row in data.decode().splitlines())}
    if sums.keys() != {f"{i:04}.parquet" for i in range(SHARDS)}:
        raise ValueError("Incomplete train-clean-360 shard index")
    return sums


def _check_row(key, speaker, chapter, text):
    if (
        not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]{4}", key)
        or key.split("-")[:2] != [str(speaker), str(chapter)]
        or str(speaker) == "460"
    ):
        raise ValueError(f"Unexpected training ID or speaker: {key}")
    normalized = " ".join(tokens(text, "en"))
    if not normalized:
        raise ValueError(f"Empty transcript for {key}")
    return normalized


def _convert(source, dest):
    import pyarrow.parquet as pq
    import soundfile as sf

    archive = pq.ParquetFile(source)
    columns = ["id", "speaker_id", "chapter_id", "text", "audio"]
    seen = set()
    with (dest / "manifest.tsv").open("w") as manifest:
        for batch in archive.iter_batches(batch_size=32, columns=columns, use_threads=False):
            for row in batch.to_pylist():
                key = row["id"]
                text = _check_row(key, row["speaker_id"], row["chapter_id"], row["text"])
                if key in seen:
                    raise ValueError(f"Duplicate train-clean-360 recording {key}")
                seen.add(key)
                with sf.SoundFile(io.BytesIO(row["audio"]["bytes"])) as f:
                    if (f.channels, f.samplerate, f.subtype) != (1, 16000, "PCM_16") or not len(f):
                        raise ValueError(f"Unexpected audio format for {key}")
                    samples = f.read(dtype="int16").astype("<i2", copy=False)
                    if len(samples) != len(f):
                        raise ValueError(f"Truncated audio for {key}")
                with wave.open(str(dest / f"{key}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", ""))
                    wav.writeframes(samples.tobytes())
                digest = hashlib.sha256(samples).hexdigest()
                manifest.write(f"{key}\t{digest}\t{len(samples)}\t{text}\n")
    if not seen or len(seen) != archive.metadata.num_rows:
        raise ValueError("Incomplete LibriSpeech shard")
    return len(seen)


def convert(source, output, index):
    name = f"{index:04}.parquet"
    digest = checksums()[name]
    dest = output / f"{index:04}"
    if dest.exists():
        raise FileExistsError(f"Already converted: {dest}")
    with (source / name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Wrong training shard: {name}")
        f.seek(0)
        output.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=output) as path:
            count = _convert(f, Path(path))
            Path(path).rename(dest)
    return count


def records(folder):
    """Read all verified shards in source order, independently checking the WAV payloads."""
    keys, audio = set(), set()
    for i in range(SHARDS):
        shard = folder / f"{i:04}"
        for row in (shard / "manifest.tsv").read_text().splitlines():
            key, digest, size, text = row.split("\t")
            speaker, chapter, _ = key.split("-")
            if _check_row(key, speaker, chapter, text) != text or int(size) <= 0:
                raise ValueError(f"Invalid train-clean-360 manifest for {key}")
            if key in keys or digest in audio:
                raise ValueError(f"Duplicate train-clean-360 audio or ID: {key}")
            keys.add(key)
            audio.add(digest)
            path = shard / f"{key}.wav"
            if path.stat().st_size != 44 + 2 * int(size) or _pcm_digest(path) != digest:
                raise ValueError(f"Mismatched training audio for {key}")
            yield path, text, speaker, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=SHARDS)
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= SHARDS:
        parser.error("Invalid half-open shard range")
    for i in range(args.first, args.stop):
        print(i, convert(args.source, args.output, i), flush=True)


if __name__ == "__main__":
    main()
