"""Keep reranker exploration separate from selection and final dev-clean checks.

Pass the pinned clean/validation/0000.parquet from the same LibriSpeech revision
as english_text. The three new subsets contain new recordings of the same
40 dev readers. Each recording gets private normalization and adaptation.
"""

import argparse
import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path

from . import kaldi_data, kaldi_recipe, kaldi_setup
from .speech import tokens

SOURCE_SHA256 = "c816e936fed8b83d5e3de28795bff1bcd3b46b3f1a5815bad4395d20186a9770"
SPLITS = {
    "practice": (636, 13271, "905ab2365ee295e34de1b01292f5f9a7b7643232ec2ef857f3e5cbf6c29b1831"),
    "probe": (413, 8089, "cbca2491fd23c0203a1cc1245d8f305ea9f608021aabc6d7ad1467b57aa79245"),
    "select": (612, 12313, "bc757d8e32369f6fe3babfd2af361d7884cc1c0d1c4e2b25615cec883dbb28d9"),
    "reserve": (1042, 20729, "62fcc3ef2ac6af5f54b209f944b75e94cd37106daaff9e336c77b8d4de647d30"),
}
# From SOURCE_SHA256 after English tokenization. Never needed by the decoder.
LABELS = {
    "practice": "c461499f834f763acb4015b304c92567531f62867fa6c1719e028fa1cea18e84",
    "probe": "e3e2ce0422dd3f9b5055fe0e92cf54ffb1f583aadb7a4b58a1703a23d7e520b6",
    "select": "9364f5a727e9921a5046c2cb6eea4f55902143e37568be7c8c64c96bea519812",
    "reserve": "e468b7e03b0a4abc31c3da890f43cee9fd113bacbc50ebf6a6b3868fc7c90896",
}


def practice_groups():
    """Original export order within each calibration partition."""
    result = defaultdict(list)
    for report in ("context-confirm-en", "mmi-validation-en", "context-development-en"):
        with Path(__file__).with_name(f"{report}.csv").open() as f:
            for row in csv.DictReader(f):
                split = row.get("sample", row.get("split", "validation"))
                result[split].append(row["id"])
    return dict(result)


def _used():
    return {key for ids in practice_groups().values() for key in ids}


def partition(keys, used):
    """Assign clips using only IDs, independent of row order, audio or transcript."""
    available = set(keys)
    if len(available) != len(keys) or not used <= available:
        raise ValueError("Duplicate dev-clean recording or missing previous IDs")
    groups = defaultdict(list)
    for key in available - used:
        groups[key.split("-")[0]].append(key)
    parts = {name: [] for name in SPLITS}
    parts["practice"] = sorted(used)
    for speaker in sorted(groups):
        rows = sorted(
            groups[speaker], key=lambda k: hashlib.sha256(("rerank/" + k).encode()).digest()
        )
        a, b = round(len(rows) / 5), len(rows) // 2
        parts["probe"].extend(rows[:a])
        parts["select"].extend(rows[a:b])
        parts["reserve"].extend(rows[b:])
    return parts


def check_ids(split, ids):
    n, _, expected = SPLITS[split]
    manifest = "".join(f"{key}\n" for key in ids)
    if len(ids) != n or hashlib.sha256(manifest.encode()).hexdigest() != expected:
        raise ValueError(f"Changed {split} development sample")
    return manifest


def check_labels(split, labels):
    """Bind normalized words to original recording IDs, independent of export order."""
    rows = "".join(f"{key}\t{' '.join(words)}\n" for key, words in sorted(labels.items()))
    if hashlib.sha256(rows.encode()).hexdigest() != LABELS[split]:
        raise ValueError(f"Changed {split} recording IDs or reference text")


def prepare(source, folder, split, jobs):
    import pyarrow.parquet as pq
    import soundfile as sf

    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Expected the pinned LibriSpeech dev-clean shard")
    archive = pq.ParquetFile(source)
    parts = partition(archive.read(columns=["id"])["id"].to_pylist(), _used())
    ids = parts[split]
    manifest = check_ids(split, ids)
    root = folder.resolve() / split
    wav = root / "audio"
    wav.mkdir(parents=True)
    (root / "ids.txt").write_text(manifest)
    position = {key: i for i, key in enumerate(ids)}
    rows, hashes = {}, set()
    for batch in archive.iter_batches(batch_size=32, columns=["id", "audio", "text"]):
        for row in batch.to_pylist():
            key = row["id"]
            if key not in position:
                continue
            path = wav / f"{position[key]:04}.wav"
            pcm, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
            digest = hashlib.sha256(pcm.astype("<i2", copy=False)).digest()
            if pcm.ndim != 1 or not len(pcm) or rate != 16000 or digest in hashes:
                raise ValueError(f"Invalid or repeated audio for {key}")
            hashes.add(digest)
            sf.write(path, pcm, rate, subtype="PCM_16")
            rows[key] = path, row["text"], f"clip{position[key]:04}", key
    labels = {k: tokens(r[1], "en") for k, r in rows.items()}
    if rows.keys() != position.keys() or sum(map(len, labels.values())) != SPLITS[split][1]:
        raise ValueError("Incomplete dev-clean sample")
    check_labels(split, labels)
    base = kaldi_setup.BASE
    kaldi_setup.configure(root, "en", base / "source", base / "env/bin")
    counts = kaldi_data.write_rows("en", root, split, [rows[key] for key in ids])
    if counts != (len(ids), len(ids)):
        raise ValueError("Every recording must have independent speaker statistics")
    kaldi_recipe.features(root, "en", split, jobs)
    return root / "data" / split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    print(prepare(args.source, args.output, args.split, args.jobs))


if __name__ == "__main__":
    main()
