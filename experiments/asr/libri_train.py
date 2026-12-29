"""Prepare English training speech with python -m experiments.asr.libri_train.

LibriSpeech © 2014 Vassil Panayotov, CC BY 4.0, https://www.openslr.org/31/.
Use only the first 938 complete utterances in a fixed 200 MiB train-clean-5
prefix. Preserve the transcripts and losslessly decode FLAC to mono 16 kHz WAV.
"""

import csv
import hashlib
import itertools
import tarfile
import tempfile
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from .sentences import _decode, _pcm_digest

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/asr/libri_train"
URL = "https://openslr.elda.org/resources/31/train-clean-5.tar.gz"
SIZE = 200 * 1024**2
COUNT = 938
SOURCE_SHA256 = "d26d4ce203f4832ffaf8ee76e94f41bb5642e708e59d21cf812a7126d1ae7759"
MANIFEST_SHA256 = "7189fce9036bcdb41467a55ac21f956fb24e96c7ffe74d2a11afd6d08aea5ccd"


def _download() -> Path:
    archive = CACHE / "head.part"
    if archive.exists():
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == SOURCE_SHA256:
                return archive
    request = Request(URL, headers={"Range": f"bytes=0-{SIZE - 1}"})
    with urlopen(request, timeout=180) as response:
        data = response.read(SIZE)
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected train-clean-5 prefix SHA-256")
    archive.write_bytes(data)
    return archive


def _extract(source: Path, directory: Path) -> list[tuple[Path, str]]:
    labels, splits, audio = {}, {}, {}
    speakers = defaultdict(list)
    count = 0
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name == "LibriSpeech/SPEAKERS.TXT":
                for line in archive.extractfile(member).read().decode().splitlines():
                    if line and not line.startswith(";"):
                        speaker, _, split, *_ = line.split("|")
                        splits[speaker.strip()] = split.strip()
            if not member.name.startswith("LibriSpeech/train-clean-5/"):
                continue
            path = Path(member.name)
            chapter = path.parent.name
            speaker = path.parent.parent.name
            if splits.get(speaker) != "train-clean-100":
                raise ValueError(f"Non-training speaker {speaker}")
            if path.name == f"{speaker}-{chapter}.trans.txt":
                for line in archive.extractfile(member).read().decode().splitlines():
                    uid, text = line.split(" ", 1)
                    if uid in labels or not text.strip():
                        raise ValueError(f"Invalid transcript {uid}")
                    labels[uid] = text.strip()
            elif path.suffix == ".flac":
                uid = path.stem
                if not uid.startswith(f"{speaker}-{chapter}-") or uid in audio:
                    raise ValueError(f"Duplicate or misplaced recording {uid}")
                flac = directory / path.name
                flac.write_bytes(archive.extractfile(member).read())
                audio[uid] = flac
                count += 1
                # The following FLAC is incomplete. Never treat arbitrary EOF as success.
                if count == COUNT:
                    break
    if count != COUNT:
        raise ValueError(f"Expected {COUNT} training utterances, found {count}")
    # Some chapters place transcripts after the audio entries.
    for uid, flac in sorted(audio.items()):
        if uid not in labels:
            raise ValueError(f"Missing transcript {uid}")
        speakers[uid.split("-")[0]].append((flac, labels[uid]))
    groups = [speakers[key] for key in sorted(speakers)]
    return [item for batch in itertools.zip_longest(*groups) for item in batch if item]


def _convert(pair):
    flac, text = pair
    wav = flac.with_suffix(".wav")
    _decode(flac, wav)
    with wave.open(str(wav), "rb") as audio:
        seconds = audio.getnframes() / audio.getframerate()
    return (
        (CACHE / wav.name).relative_to(ROOT).as_posix(),
        text,
        wav.stem.split("-")[0],
        wav.stem,
        seconds,
        _pcm_digest(wav),
    )


def _verify_manifest(path: Path) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected LibriSpeech training metadata or decoded audio")


def records(limit: int = 2000) -> list[tuple[Path, str, str, str]]:
    """Read (WAV path, transcript, speaker ID, utterance ID) in speaker round-robin order."""
    manifest = CACHE / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError("Run python -m experiments.asr.libri_train")
    _verify_manifest(manifest)
    result = []
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in itertools.islice(csv.DictReader(stream), limit):
            path = ROOT / row["path"]
            if _pcm_digest(path) != row["pcm_sha256"]:
                raise ValueError(f"Training audio changed: {path}")
            result.append((path, row["text"], row["speaker"], row["id"]))
    return result


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        records()
        return
    except (FileNotFoundError, ValueError, EOFError, wave.Error):
        pass
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        directory = Path(tmp)
        pairs = _extract(_download(), directory)
        pending = directory / "manifest.csv"
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["path", "text", "speaker", "id", "seconds", "pcm_sha256"])
            with ThreadPoolExecutor(max_workers=5) as pool:
                writer.writerows(pool.map(_convert, pairs))
        _verify_manifest(pending)
        for flac, _ in pairs:
            wav = flac.with_suffix(".wav")
            wav.replace(CACHE / wav.name)
        pending.replace(CACHE / pending.name)


if __name__ == "__main__":
    prepare()
    print(f"Verified {COUNT} LibriSpeech training utterances in {CACHE}")
