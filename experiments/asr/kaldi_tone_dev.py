"""Lock 2,400 additional AISHELL-1 validation recordings without reading transcripts.

Beijing Shell Shell Technology, Apache 2.0 (https://www.openslr.org/33/).
Use the five validation Parquets from the pinned knoveleng/aishell1-mandarin
release, saved as dev-0.parquet through dev-4.parquet. No network requests.

python -m experiments.asr.kaldi_tone_dev runs/hl12-zh-reserve --audit
"""

import argparse
import csv
import json
import os
import re
import wave
from collections import defaultdict
from collections.abc import Mapping
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.asr import kaldi_confirm, kaldi_validation, sentences

REVISION = "c6dde006238091dc7c81cf5888208140bba33cba"
# SHA-256 of the five LFS objects in validation shard order.
SHARDS = (
    "79b0bafb41bd4433e5d07448a0bc67b9c20a448a5841f101567ece6fa182869c",
    "1149200ea2ebacbc184d9a165bd536b6cc6474c21112a18d7e8b16e2de643e05",
    "84c3b5c376673812d8aa754c7010678d3920592e83dee9ae7bd998276e9bad2b",
    "51b719fd1bb68fb2ddbc440749da2d54cf299969d3d18efa9119685182474680",
    "d538a8250c99014de9d668bab8462cf621740337d94f39116483e951684baa68",
)
METADATA = "7643841807c841ee74906eb222e7c5c0c36897d9a1e3671fc461e63ad039e68c"
FILES = {
    "ids.txt": "b47777363b5c4bc8113f8f9b56bb7f4951c54e10d34dda6ce0963e42e28a4888",
    "selection.tsv": "1b55cbc14edb9564c532f9f30be03e5834b3787f7de730c9a0ce0df37792638e",
    "manifest.tsv": "cd265a7ed99d85650e1297eb644c4d5982eabcf550128cb047a2c0b996dc64b0",
}
PREVIOUS = "230b0bba07517e1e33d1f2c63141b782b5c0e09b08be802e44a586a0439a32f1"
TRAIN = "586cbc3c429d664f558d0c84a8956a352d5dd21fff014da1158dc5a12908e04c"


def _sources(root):
    if sentences.SOURCES["zh"][:3] != ("knoveleng/aishell1-mandarin", "default", REVISION):
        raise ValueError("Unexpected AISHELL revision")
    paths = []
    for j, (size, digest) in enumerate(zip(kaldi_confirm.SIZES["zh"], SHARDS, strict=True)):
        path = root / f"dev-{j}.parquet"
        with path.open("rb") as f:
            if path.stat().st_size != size or file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed AISHELL validation shard {j}")
        paths.append(path)
    return paths


def _earlier():
    for i, key in kaldi_validation._ZH_IDS.items():
        yield i, key, kaldi_validation.CACHE
    for lang, i, key in kaldi_confirm._lock():
        if lang == "zh":
            yield i, key, kaldi_confirm.CACHE


def _select(rows, excluded):
    """Use duration tertiles after removing prior recordings. Break duration ties by ID."""
    if any(i < 0 or i >= len(rows) for i in excluded):
        raise ValueError("Invalid prior development row")
    groups = defaultdict(list)
    seen = set()
    for i, (key, n, shard, row) in enumerate(rows):
        match = re.fullmatch(r"BAC009(S[0-9]{4})W[0-9]{4}", key)
        if not match or key in seen or n < 1:
            raise ValueError("Invalid recording metadata")
        seen.add(key)
        if i in excluded:
            if excluded[i] != key:
                raise ValueError("Prior development ID changed")
            continue
        groups[match[1]].append((n, key, shard, row, i))
    selected = []
    for speaker, group in groups.items():
        group.sort()
        n = len(group)
        if n < 60:
            raise ValueError(f"Too few recordings for {speaker}")
        for j in range(3):
            block = group[j * n // 3 : (j + 1) * n // 3]
            block.sort(key=lambda x: sha256(f"tone-v1/{x[1]}".encode()).digest())
            for length, key, shard, row, i in block[:20]:
                selected.append((i, key, speaker, shard, row, length, j + 1))
    return sorted(selected)


def _index(j, source):
    """Use the pinned confirmation metadata or reconstruct the same bytes offline."""
    saved = kaldi_confirm.CACHE / f"index-zh-{j}.json"
    if saved.exists():
        return saved.read_bytes()
    import pyarrow.parquet as pq

    table = pq.ParquetFile(source).read(columns=["audio.path", "duration"], use_threads=False)
    rows = [
        (Path(r["audio"]["path"]).stem, round(r["duration"] * 16000)) for r in table.to_pylist()
    ]
    return json.dumps(rows).encode()


def _freeze(folder, sources):
    indexes = [_index(j, source) for j, source in enumerate(sources)]
    if sha256(b"".join(indexes)).hexdigest() != METADATA:
        raise ValueError("Changed duration or ID metadata")
    rows = [
        (k, n, j, i) for j, data in enumerate(indexes) for i, (k, n) in enumerate(json.loads(data))
    ]
    # Rebuild the same confirmation IDs without depending on its English manifest.
    earlier = kaldi_confirm._select("zh", [(k, n) for k, n, _, _ in rows])
    old = dict(kaldi_validation._ZH_IDS)
    old.update((i, k) for _, i, k in earlier)
    if len(old) != 156 or len(rows) != 14326:
        raise ValueError("Unexpected development inventory")
    chosen = _select(rows, old)
    ids = "".join(f"{r[1]}\n" for r in chosen)
    selection = "".join("\t".join(map(str, r)) + "\n" for r in chosen)
    for name, text in (("ids.txt", ids), ("selection.tsv", selection)):
        if sha256(text.encode()).hexdigest() != FILES[name]:
            raise ValueError(f"Changed tone selection in {name}")
        (folder / name).write_bytes(text.encode())
    return chosen


def _pcm(path):
    with wave.open(str(path), "rb") as wav:
        n = wav.getnframes()
        data = wav.readframes(n)
        if wav.getparams()[:3] != (1, 2, 16000) or not n or len(data) != 2 * n:
            raise ValueError(f"Expected complete mono PCM16 at 16 kHz in {path}")
    return n, sha256(data).hexdigest()


def _manifest(folder):
    for name, digest in FILES.items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed {name}")
    with (folder / "manifest.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def verify(root):
    """Verify the frozen IDs and PCM. Does not require PyArrow or any transcripts."""
    folder = Path(root) / "tone"
    paths = {}
    for row in _manifest(folder):
        key = row["id"]
        wav = folder / "audio" / f"{key}.wav"
        if wav.is_symlink() or _pcm(wav) != (int(row["frames"]), row["pcm_sha256"]):
            raise ValueError(f"Changed WAV for {key}")
        paths[key] = wav
    if set((folder / "audio").iterdir()) != set(paths.values()):
        raise ValueError("Unexpected files in the tone audio directory")
    return paths


def prepare(root):
    """Create only audio and public ID metadata. Publish a complete verified folder."""
    root = Path(root)
    if (root / "tone").exists():
        return verify(root)
    import pyarrow.parquet as pq

    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "tone"
        (folder / "audio").mkdir(parents=True)
        sources = _sources(root)
        chosen = {(r[3], r[4]): r for r in _freeze(folder, sources)}
        lines = ["id\tspeaker\tshard\trow\tframes\tstratum\tpcm_sha256\n"]
        for j, source in enumerate(sources):
            rows = pq.ParquetFile(source).iter_batches(
                batch_size=50, columns=["audio.path", "audio.bytes", "duration"], use_threads=False
            )
            for i, item in enumerate(row for batch in rows for row in batch.to_pylist()):
                if (j, i) not in chosen:
                    continue
                _, key, speaker, _, _, expected, group = chosen[j, i]
                if (
                    Path(item["audio"]["path"]).stem != key
                    or round(item["duration"] * 16000) != expected
                ):
                    raise ValueError("Mismatched development row")
                path = folder / "audio" / f"{key}.wav"
                path.write_bytes(item["audio"]["bytes"])
                n, pcm = _pcm(path)
                # Rounded source durations differ from WAV lengths by at most one sample.
                if abs(n - expected) > 1:
                    raise ValueError(f"Unexpected duration for {key}")
                lines.append(f"{key}\t{speaker}\t{j}\t{i}\t{n}\t{group}\t{pcm}\n")
        (folder / "manifest.tsv").write_text("".join(lines))
        verify(Path(tmp))
        folder.rename(root / "tone")
    return verify(root)


def _inventory(paths, digest):
    result = {}
    for key, path in paths:
        if key in result:
            raise ValueError(f"Repeated prior recording {key}")
        result[key] = sentences._pcm_digest(path)
    data = "".join(f"{k}\t{v}\n" for k, v in sorted(result.items()))
    if sha256(data.encode()).hexdigest() != digest:
        raise ValueError("Changed prior ID or PCM inventory")
    return result


def audit(root):
    """Recheck the prior DEV audio and every local AISHELL training clip, including held readers."""
    verify(root)
    _sources(Path(root))
    tone = {r["id"]: r["pcm_sha256"] for r in _manifest(Path(root) / "tone")}
    if len(set(tone.values())) != len(tone):
        raise ValueError("Duplicate tone PCM")
    prior = _inventory(((k, p / f"zh-{i:04d}.wav") for i, k, p in _earlier()), PREVIOUS)
    files = (
        Path(folder) / name
        for part in ("aishell_train", "aishell_more", "aishell_rest")
        for folder, _, names in os.walk(sentences.CACHE.parent / part)
        for name in names
        if name.startswith("BAC009") and name.endswith(".wav")
    )
    train = _inventory(((p.stem, p) for p in files), TRAIN)
    for earlier in (prior, train):
        if tone.keys() & earlier.keys() or set(tone.values()).intersection(earlier.values()):
            raise ValueError("Tone recording overlaps prior audio")
    if {k[6:11] for k in tone} & {k[6:11] for k in train}:
        raise ValueError("Training reader in tone")
    return {"tone": len(tone), "earlier_dev": len(prior), "training": len(train)}


def references(root, predictions):
    """Open the pinned text column only for a completed mapping from original IDs to predictions."""
    root = Path(root)
    paths = verify(root)
    if not isinstance(predictions, Mapping) or predictions.keys() != paths.keys():
        raise ValueError("Expected complete tone predictions keyed by original ID")
    for hyp in predictions.values():
        if not isinstance(hyp, str) and not (
            isinstance(hyp, (list, tuple)) and all(isinstance(t, str) for t in hyp)
        ):
            raise ValueError("Expected text or a token sequence for each prediction")
    import pyarrow.parquet as pq

    from experiments.asr.speech import tokens

    refs = {}
    rows = _manifest(root / "tone")
    for j, source in enumerate(_sources(root)):
        selected = [r for r in rows if int(r["shard"]) == j]
        table = pq.ParquetFile(source).read(columns=["audio.path", "text"], use_threads=False)
        items = table.take([int(r["row"]) for r in selected]).to_pylist()
        for row, item in zip(selected, items, strict=True):
            key = row["id"]
            if Path(item["audio"]["path"]).stem != key:
                raise ValueError("Changed reference ID")
            refs[key] = tokens(item["text"], "zh")
    if refs.keys() != paths.keys() or not all(refs.values()):
        raise ValueError("Incomplete tone references")
    return refs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--audit", action="store_true", help="Check PCM against prior local archives")
    cli.add_argument("--list", action="store_true", help="Print each ID and its PCM digest")
    args = cli.parse_args()
    paths = prepare(args.root)
    if args.audit:
        print(audit(args.root))
    print(len(paths), "WAVs, 40 speakers, 20 per duration tertile per speaker")
    print(json.dumps(FILES, indent=2))
    if args.list:
        for row in _manifest(args.root / "tone"):
            print(row["id"], row["pcm_sha256"], sep="\t")
