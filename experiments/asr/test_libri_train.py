import csv
import hashlib
import tarfile
import wave
from io import BytesIO

import pytest

from experiments.asr import libri_train as corpus


def _archive(path, split="train-clean-100"):
    entries = {
        "LibriSpeech/SPEAKERS.TXT": f"10 | F | {split} | 1 | X\n20 | M | train-clean-100 | 2 | Y",
        "10/1/10-1-0000.flac": "first",
        "10/1/10-1-0001.flac": "second",
        "10/1/10-1.trans.txt": "10-1-0000 ONE\n10-1-0001 TWO\n",
        "20/2/20-2.trans.txt": "20-2-0000 THREE",
        "20/2/20-2-0000.flac": "third",
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, text in entries.items():
            if not name.startswith("LibriSpeech/"):
                name = "LibriSpeech/train-clean-5/" + name
            entry = tarfile.TarInfo(name)
            entry.size = len(text.encode())
            archive.addfile(entry, BytesIO(text.encode()))


def test_train_only_interleaves_speakers_with_matching_transcripts(tmp_path, monkeypatch):
    path = tmp_path / "data.tgz"
    _archive(path)
    monkeypatch.setattr(corpus, "COUNT", 3)
    pairs = corpus._extract(path, tmp_path)
    assert [(file.read_text(), label) for file, label in pairs] == [
        ("first", "ONE"),
        ("third", "THREE"),
        ("second", "TWO"),
    ]
    _archive(path, "test-clean")
    with pytest.raises(ValueError, match="Non-training speaker"):
        corpus._extract(path, tmp_path)


def test_unverified_prefix_is_never_used(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "CACHE", tmp_path)
    monkeypatch.setattr(corpus, "urlopen", lambda *a, **kw: BytesIO(b"incomplete"))
    with pytest.raises(ValueError, match="prefix SHA-256"):
        corpus._download()
    assert not (tmp_path / "head.part").exists()


def test_records_verify_labels_and_pcm_before_use(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    monkeypatch.setattr(corpus, "CACHE", tmp_path)
    path = tmp_path / "10-1-0000.wav"
    pcm = b"\x01\x00" * 160
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(pcm)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "text", "speaker", "id", "pcm_sha256"])
        writer.writerow([path.name, "ONE", "10", path.stem, hashlib.sha256(pcm).hexdigest()])
    monkeypatch.setattr(
        corpus, "MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    assert corpus.records() == [(path, "ONE", "10", path.stem)]
    assert corpus.records(0) == []
    path.write_bytes(path.read_bytes()[:-1] + b"\x02")
    with pytest.raises(ValueError, match="Training audio changed"):
        corpus.records()
    manifest.write_text(manifest.read_text().replace("ONE", "TWO"))
    with pytest.raises(ValueError, match="metadata"):
        corpus.records()
