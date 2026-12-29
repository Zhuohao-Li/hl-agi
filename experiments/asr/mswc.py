"""Prepare a 10-word subset of MLCommons Multilingual Spoken Words Corpus v1.0.

https://mlcommons.org/datasets/multilingual-spoken-words/
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Common Voice recordings
were segmented by MSWC. Here we select zh-CN clips and convert Opus to 16 kHz PCM.
Use anonymous speaker IDs only for splitting. Do not try to identify speakers.
"""

import csv
import io
import shutil
import subprocess
import tarfile
import wave
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parents[2] / ".cache" / "asr" / "zh"
URL = "https://mswc.mlcommons-storage.org/{}/zh-CN.tar.gz"
SHA256 = {
    "audio": "4b6e18ca59ca536e5954053b5245ee111f7638ed940a35c77a14a9ff898d352b",
    "splits": "fd1ccbce81fff21b8ccc559ea43b7a6e6ab0442f0ca89097d4e52b739696503b",
}
SELECTION = "a45e90f13f4bff4b1c37f459b86c84fde62c0c327d0e7bb1579b0ed6b57b9294"
SPLITS = (("TEST", "test", 10), ("DEV", "dev", 5), ("TRAIN", "enroll", 10))
type Record = tuple[Path, str, str, str]


def _archive(name, *, download=False):
    path = CACHE / f"{name}.tar.gz"
    if not path.exists() and download:
        with urlopen(URL.format(name), timeout=90) as response:
            data = response.read(70_000_000)
        if sha256(data).hexdigest() != SHA256[name]:
            raise ValueError(f"Unexpected MSWC {name} download")
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"MSWC archive SHA-256 mismatch: {path}")
    return path


def _select(rows):
    """Take the ten most frequent TRAIN words, with one clip per speaker globally."""
    counts = Counter(r["WORD"] for r in rows if r["SET"] == "TRAIN")
    speakers, recordings = set(), set()
    selected = {}
    # Prioritize smaller partitions and less frequent words. Never rank by audio.
    for source, split, limit in SPLITS:
        for word, _ in reversed(counts.most_common(10)):
            choices = (r for r in rows if r["WORD"] == word and r["SET"] == source)
            taken = 0
            for row in sorted(choices, key=lambda r: sha256(r["LINK"].encode()).digest()):
                speaker, link = row["SPEAKER"][:16], row["LINK"]
                path = CACHE / Path(link).with_suffix(".wav").name
                if (
                    row["VALID"] != "True"
                    or not speaker
                    or speaker in speakers
                    or path in recordings
                ):
                    continue
                speakers.add(speaker)
                recordings.add(path)
                selected[link] = (path, word, speaker, split)
                taken += 1
                if taken == limit:
                    break
            if taken != limit:
                raise ValueError(f"Insufficient unique speakers for {word} in {split}")
    return selected


def _manifest(*, download=False):
    with (
        tarfile.open(_archive("splits", download=download)) as bundle,
        io.TextIOWrapper(bundle.extractfile("zh-CN_splits.csv"), encoding="utf-8") as stream,
    ):
        selected = _select(list(csv.DictReader(stream)))
    if sha256("\n".join(selected).encode()).hexdigest() != SELECTION:
        raise ValueError("MSWC subset changed")
    return selected


def _decode(opus, wav):
    if shutil.which("afconvert"):
        cmd = ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", opus, wav]
    elif shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", opus, "-ac", "1", "-ar", "16000", wav]
    else:
        raise RuntimeError("MSWC decoding requires afconvert with Ogg Opus support or ffmpeg")
    subprocess.run(cmd, check=True)


def _digest(rows):
    # Different Opus decoders may round differently. Pin the source, then check
    # the decoded PCM against its own local preparation on subsequent reads.
    digest = sha256()
    for path, *_ in rows:
        with wave.open(str(path)) as stream:
            pcm = stream.readframes(16_000)
            if stream.getparams()[:4] != (1, 2, 16_000, 16_000) or len(pcm) != 32_000:
                raise ValueError(f"Expected one second of mono 16 kHz PCM: {path}")
        digest.update(path.name.encode() + b"\0" + sha256(pcm).digest())
    return digest.hexdigest()


def records() -> list[Record]:
    """Return verified (WAV path, word, anonymous speaker, enroll/dev/test)."""
    try:
        rows = list(_manifest().values())
        if _digest(rows) != (CACHE / "pcm.sha256").read_text().strip():
            raise ValueError("MSWC PCM changed. Run python -m experiments.asr.mswc")
    except FileNotFoundError as exc:
        raise FileNotFoundError("Run python -m experiments.asr.mswc first") from exc
    return rows


def prepare():
    try:
        records()
        return
    except (FileNotFoundError, ValueError, EOFError, wave.Error):
        pass
    CACHE.mkdir(parents=True, exist_ok=True)
    selected = _manifest(download=True)
    wanted = {f"zh-CN/clips/{link}": row[0] for link, row in selected.items()}
    with (
        TemporaryDirectory(dir=CACHE) as tmp,
        tarfile.open(_archive("audio", download=True)) as bundle,
    ):
        source = Path(tmp) / "clip.opus"
        wav = Path(tmp) / "clip.wav"
        for member in bundle:
            if member.name in wanted and member.isfile():
                source.write_bytes(bundle.extractfile(member).read())
                _decode(source, wav)
                wav.replace(wanted.pop(member.name))
    if wanted:
        raise ValueError(f"Missing {len(wanted)} MSWC recordings")
    (CACHE / "pcm.sha256").write_text(_digest(selected.values()) + "\n")


if __name__ == "__main__":
    prepare()
    print(f"Verified {len(records())} zh-CN clips in {CACHE} (100 enroll, 50 dev, 100 test)")
